"""Command-line entry point.

    python ibm-qaoa/run_experiment.py simulate                    local, noiseless
    python ibm-qaoa/run_experiment.py plan                        compile only, no jobs
    python ibm-qaoa/run_experiment.py hardware --confirm-jobs N   submits N IBM jobs
    python ibm-qaoa/run_experiment.py compare                     all results together
"""

import argparse
import time
from dataclasses import fields
from datetime import datetime

import numpy as np
import pandas as pd

import config as cfg
import ibm_execution as ibm
from final_measurement import counts_table, summarize_counts
from portfolio_problem import all_objectives, exact_reference, load_problem
from qaoa_circuit import (build_qaoa, exact_p1_objective, exact_probabilities,
                          noiseless_warm_start)
from qaoa_optimizer import optimize
from results_analysis import add_reference, comparison_table

SIMULATOR, HARDWARE = "local_simulator_noiseless", "ibm_hardware"

# Planning guess for QPU time per job beyond the shots themselves.
JOB_OVERHEAD_SECONDS = 3.0
REP_DELAY_SECONDS = 250e-6


class RunFiles:
    """Result files named after the run, so no run overwrites another."""

    def __init__(self, kind):
        cfg.RESULTS_DIR.mkdir(exist_ok=True)
        self.run_id = f"{kind}_{datetime.now():%Y%m%d_%H%M%S}"

    def save(self, name, rows):
        path = cfg.RESULTS_DIR / f"qaoa_{self.run_id}_{name}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        return path


def starting_point(problem, settings):
    if settings.initial_gamma is not None:
        if settings.depth != 1:
            raise ValueError("initial_gamma and initial_beta are supported for depth 1 only")
        return np.array([settings.initial_gamma, settings.initial_beta]), "user"
    return noiseless_warm_start(problem, settings.depth), "noiseless_local_warm_start"


def common_summary(files, execution_type, problem, settings, start_source, best, stats):
    return {
        "run_id": files.run_id, "algorithm": "QAOA", "execution_type": execution_type,
        "num_stocks": problem.n, "num_selected": problem.k, "depth": settings.depth,
        "shots_per_evaluation": settings.shots if execution_type != SIMULATOR else None,
        "final_shots": settings.final_shots, "initial_parameters": start_source,
        **{k: v for k, v in best.items() if k.startswith(("gamma", "beta"))},
        "best_expected_objective": best["expected_objective"], **stats,
    }


def report(summary):
    print(f"\nRESULT ({summary['execution_type']})")
    print(f"  Feasible shots:         {summary['feasible_probability']:.2%}"
          f"  (random guessing: {summary['random_feasible_probability']:.2%})")
    print(f"  Mean measured objective: {summary['mean_measured_objective']:.2f}"
          f"  (random guessing: {summary['random_mean_objective']:.2f})")
    if summary["feasible_found"]:
        print(f"  Best feasible objective: {summary['best_feasible_objective']:.4f}"
              f"  (optimum: {summary['optimal_objective']:.4f}; random guessing, same shots:"
              f" {summary['random_median_best_objective']:.4f})")
        print(f"  Stocks: {summary['best_feasible_stocks']}")
    else:
        print("  NO FEASIBLE PORTFOLIO WAS MEASURED")
    print(f"  Most frequent bitstring: objective {summary['most_frequent_objective']:.4f}, "
          f"feasible: {summary['most_frequent_feasible']}, "
          f"seen {summary['most_frequent_count']} time(s), "
          f"tied with {summary['most_frequent_ties']} other(s)")


def simulate(settings):
    problem = load_problem(settings.num_stocks)
    files = RunFiles("simulator")
    start = time.perf_counter()
    theta0, source = starting_point(problem, settings)
    objectives = all_objectives(problem)
    qaoa = build_qaoa(problem, settings.depth, settings.compilation)

    def evaluate(theta, _):
        if settings.depth == 1:
            return {"expected_objective": exact_p1_objective(problem, theta)}
        probabilities = exact_probabilities(problem, theta, objectives)
        return {"expected_objective": float(probabilities.astype(float) @ objectives)}

    print("Optimizing on a noiseless local simulator")
    theta, best, stats = optimize(evaluate, theta0, settings, qaoa.scale, SIMULATOR,
                                  lambda rows: files.save("evaluations", rows))
    probabilities = exact_probabilities(problem, theta, objectives)
    cumulative = np.cumsum(probabilities, dtype=float)
    rng = np.random.default_rng(settings.seed)
    draws = np.searchsorted(cumulative, rng.random(settings.final_shots) * cumulative[-1],
                            side="right")
    states, counts = np.unique(draws, return_counts=True)
    runtime = time.perf_counter() - start

    table = counts_table({format(s, f"0{problem.n}b"): int(c) for s, c in zip(states, counts)},
                         problem, SIMULATOR)
    files.save("counts", table)
    summary = common_summary(files, SIMULATOR, problem, settings, source, best, stats)
    summary |= summarize_counts(table, problem) | {"runtime_seconds": runtime}
    reference = exact_reference(problem, objectives)
    add_reference(summary, reference)
    summary["exact_optimum_probability"] = float(
        probabilities[int(reference.best_x @ (1 << np.arange(problem.n)))])
    path = files.save("summary", [summary])
    report(summary)
    print("Saved:", path)
    return summary


def prepare(settings, backend, problem):
    """Compile the estimator circuit and the measured circuit for a backend."""
    qaoa = build_qaoa(problem, settings.depth, settings.compilation)
    isa, info = ibm.compile_circuit(qaoa.circuit, backend, settings.transpiler_seeds,
                                    settings.seed)
    measured, measured_info = ibm.compile_circuit(
        qaoa.with_measurements(), backend, settings.transpiler_seeds, settings.seed)
    return {"qaoa": qaoa, "isa": isa, "info": info, "measured": measured,
            "measured_info": measured_info,
            "observable": qaoa.observable.apply_layout(isa.layout)}


def show_plan(settings, backend, service, problem, prepared):
    jobs = settings.max_evaluations + 1
    shots = settings.max_evaluations * settings.shots + settings.final_shots
    seconds = shots * REP_DELAY_SECONDS + jobs * JOB_OVERHEAD_SECONDS
    remaining = service.usage().get("usage_remaining_seconds")
    info, terms = prepared["info"], len(prepared["qaoa"].observable)
    print(f"\nPLAN: {problem.n} stocks, select {problem.k}, depth {settings.depth}, "
          f"{backend.name} ({backend.status().pending_jobs} jobs pending)")
    print(f"  Pauli terms: {terms} (all diagonal, so one measurement setting is enough)")
    for key, value in info.items():
        print(f"  {key}: {value:.4g}" if isinstance(value, float) else f"  {key}: {value}")
    if info["estimated_fidelity"] < 0.1:
        print("  WARNING: under 10% of shots are expected to be error-free, so results"
              " will be close to random sampling")
    print(f"  Maximum jobs: {jobs} ({settings.max_evaluations} COBYLA evaluations"
          " + 1 final measurement)")
    print(f"  Maximum shots: {shots:,}")
    print(f"  QPU time: roughly {seconds:.0f} s (estimate); quota remaining: {remaining} s")
    return jobs, seconds, remaining


def execute(settings, backend, problem, prepared, execution_type, files):
    """Run COBYLA and the final measurement through the IBM Runtime primitives."""
    qaoa = prepared["qaoa"]
    theta0, source = starting_point(problem, settings)
    runner = ibm.PrimitiveRunner(backend, settings, execution_type,
                                 lambda jobs: files.save("jobs", jobs),
                                 max_jobs=settings.max_evaluations + 1)

    def evaluate(theta, number):
        value, error, record = runner.estimate(qaoa.bind(theta, prepared["isa"]),
                                               prepared["observable"], f"evaluation {number}")
        return {"expected_objective": value + qaoa.constant, "standard_error": error,
                "job_id": record["job_id"], "qpu_seconds": record.get("qpu_seconds")}

    start = time.perf_counter()
    theta, best, stats = optimize(evaluate, theta0, settings, qaoa.scale, execution_type,
                                  lambda rows: files.save("evaluations", rows))
    counts, _ = runner.sample(qaoa.bind(theta, prepared["measured"]), "final measurement")
    wall = time.perf_counter() - start
    runner.refresh_metadata()

    table = counts_table(counts, problem, execution_type)
    files.save("counts", table)
    compile_seconds = (prepared["info"]["compile_seconds"]
                       + prepared["measured_info"]["compile_seconds"])
    summary = common_summary(files, execution_type, problem, settings, source, best, stats)
    summary |= summarize_counts(table, problem)

    def total(key):
        values = [job.get(key) for job in runner.jobs]
        return None if any(v is None for v in values) else sum(values)

    summary |= {
        "backend": backend.name, "num_jobs": len(runner.jobs),
        "compilation": settings.compilation, "resilience_level": settings.resilience_level,
        **{k: v for k, v in prepared["measured_info"].items() if k != "compile_seconds"},
        "compile_seconds": compile_seconds,
        "runtime_seconds": wall + compile_seconds,   # wall clock, includes queueing
        "queue_seconds": total("queue_seconds"),
        "qpu_seconds": total("qpu_seconds"),         # as reported by IBM
    }
    add_reference(summary, exact_reference(problem))
    path = files.save("summary", [summary])
    report(summary)
    print("Saved:", path)
    return summary


def hardware(settings, confirmed_jobs, submit):
    problem = load_problem(settings.num_stocks)
    service = ibm.connect()
    backend = ibm.get_backend(service, settings.backend)
    prepared = prepare(settings, backend, problem)
    jobs, seconds, remaining = show_plan(settings, backend, service, problem, prepared)
    if not submit:
        print("\nNo jobs were submitted. To run this plan, use the same options with:"
              f"\n  hardware --confirm-jobs {jobs}")
        return
    if confirmed_jobs != jobs:
        raise SystemExit(f"\nNothing submitted: this plan needs --confirm-jobs {jobs}")
    if remaining is not None and seconds > remaining:
        raise SystemExit("\nNothing submitted: the estimate exceeds your remaining quota")
    print("\nSubmitting to REAL IBM HARDWARE:", backend.name)
    execute(settings, backend, problem, prepared, HARDWARE, RunFiles("hardware"))


def compare():
    problem = load_problem()
    table = comparison_table(problem, exact_reference(problem))
    path = cfg.RESULTS_DIR / "benchmark_comparison.csv"
    table.to_csv(path, index=False)
    print(table[["algorithm", "execution_type", "best_objective", "absolute_gap",
                 "normalized_gap", "runtime_seconds"]].to_string(index=False))
    print("Saved:", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["simulate", "plan", "hardware", "compare"])
    parser.add_argument("--confirm-jobs", type=int, default=0,
                        help="number of jobs you approve; must match the plan")
    for field in fields(cfg.Config):
        kind = float if field.default is None else type(field.default)
        parser.add_argument("--" + field.name.replace("_", "-"), type=kind,
                            default=field.default)
    args = vars(parser.parse_args())
    mode, confirmed = args.pop("mode"), args.pop("confirm_jobs")
    settings = cfg.Config(**args).validate()
    if mode == "simulate":
        simulate(settings)
    elif mode == "compare":
        compare()
    else:
        hardware(settings, confirmed, submit=mode == "hardware")


if __name__ == "__main__":
    main()
