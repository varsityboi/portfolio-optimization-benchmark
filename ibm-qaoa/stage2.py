"""Stage 2: the 25-stock QAOA circuit on IBM hardware, one step at a time.

    python ibm-qaoa/stage2.py prepare    build, compile and check   (no job)
    python ibm-qaoa/stage2.py submit     SENDS ONE JOB TO IBM       (asks first)
    python ibm-qaoa/stage2.py status     has it finished?           (no job)
    python ibm-qaoa/stage2.py results    download, analyse, save    (no job)

Everything is kept in results/stage2_25_stocks/. Nothing from Stage 1 is touched.
"""

import argparse
import json
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, qpy
from qiskit_ibm_runtime import SamplerV2
from scipy.optimize import minimize

import config as cfg
import ibm_execution as ibm
from final_measurement import counts_table, summarize_counts
from portfolio_problem import all_objectives, exact_reference, load_problem
from qaoa_circuit import (build_qaoa, exact_p1_objective, exact_probabilities,
                          noiseless_warm_start)
from qubo_to_ising import max_conversion_error
from results_analysis import add_reference

SETTINGS = cfg.Config(backend="ibm_kingston", num_stocks=25, depth=1, final_shots=4096)
FOLDER = cfg.RESULTS_DIR / "stage2_25_stocks"


def read_json(name):
    path = FOLDER / name
    return json.loads(path.read_text()) if path.exists() else None


def write_json(name, data):
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / name).write_text(json.dumps(data, indent=2))


# ---------------------------------------------------------------- 1. prepare

def verify_compiled_circuit(isa, problem, theta):
    """Simulate the COMPILED circuit exactly and compare it with the QAOA theory.

    Returns the total variation distance (0 = identical distributions), or None
    without qiskit-aer. This catches wrong gates, qubit layout and bit order.
    """
    try:
        from qiskit_aer import AerSimulator
    except ImportError:
        return None
    n = problem.n
    index = {q: isa.find_bit(q).index for q in isa.qubits}
    used = sorted({index[q] for item in isa.data for q in item.qubits
                   if item.operation.name != "barrier"})
    compact, stock_of = QuantumCircuit(len(used)), {}
    for item in isa.data:
        if item.operation.name == "barrier":
            continue
        wires = [used.index(index[q]) for q in item.qubits]
        if item.operation.name == "measure":
            stock_of[wires[0]] = isa.find_bit(item.clbits[0]).index
        else:
            compact.append(item.operation, wires)
    if len(used) != n or sorted(stock_of.values()) != list(range(n)):
        raise RuntimeError("The compiled circuit does not measure every stock exactly once")
    compact.save_statevector()
    simulator = AerSimulator(method="statevector", precision="single")
    state = np.asarray(simulator.run(compact).result().get_statevector())
    actual = (state.real ** 2 + state.imag ** 2).astype(np.float32)
    del state
    # Array axis a is wire n-1-a; reorder the axes so that bit i is stock i.
    wire_of = {stock: wire for wire, stock in stock_of.items()}
    axes = [n - 1 - wire_of[n - 1 - a] for a in range(n)]
    actual = actual.reshape([2] * n).transpose(axes).ravel()
    expected = exact_probabilities(problem, theta, all_objectives(problem))
    return float(np.abs(actual - expected).sum(dtype=float) / 2)


def prepare():
    if read_json("job.json"):
        raise SystemExit("A job was already submitted for this folder, so it is locked.")
    problem = load_problem(SETTINGS.num_stocks)
    error = max_conversion_error(problem.Q)
    print(f"[1/5] Q.npy loaded: {problem.n} stocks, select {problem.k}. "
          f"Largest QUBO/Ising difference: {error:.1e}")
    if error > 1e-8:
        raise SystemExit("The Ising conversion is wrong")

    start = noiseless_warm_start(problem)
    theta = minimize(lambda t: exact_p1_objective(problem, t), start, method="COBYLA",
                     tol=1e-5, options={"rhobeg": 0.01, "maxiter": 100}).x
    expected = exact_p1_objective(problem, theta)
    print(f"[2/5] Angles from a LOCAL noiseless optimization: gamma_scaled={theta[0]:.5f}, "
          f"beta={theta[1]:.5f}, expected objective {expected:.2f}")

    qaoa = build_qaoa(problem, SETTINGS.depth, SETTINGS.compilation)
    logical = qaoa.with_measurements()
    logical_info = {
        "logical_depth": logical.depth(),
        "logical_gates": {k: int(v) for k, v in logical.count_ops().items()},
        "logical_two_qubit_gates": logical.num_nonlocal_gates(),
    }
    print("[3/5] Logical circuit:", logical_info)

    backend = ibm.get_backend(ibm.connect(), SETTINGS.backend)   # read-only
    isa, info = ibm.compile_circuit(logical, backend, SETTINGS.transpiler_seeds, SETTINGS.seed)
    isa = qaoa.bind(theta, isa)
    info |= {"gates": {k: int(v) for k, v in isa.count_ops().items()},
             "qubits_in_stock_order": sorted_qubits(isa)}
    print(f"[4/5] Compiled for {backend.name}:")
    for key, value in info.items():
        print(f"      {key}: {value}")

    distance = verify_compiled_circuit(isa, problem, theta)
    if distance is None:
        print("[5/5] Exact check of the compiled circuit SKIPPED (qiskit-aer not installed)")
    else:
        print(f"[5/5] Compiled circuit against theory: distance {distance:.1e} (0 = identical)")
        if distance > 1e-2:
            raise SystemExit("The compiled circuit is wrong; nothing was saved")

    FOLDER.mkdir(parents=True, exist_ok=True)
    with open(FOLDER / "circuit.qpy", "wb") as file:
        qpy.dump(isa, file)
    write_json("prepared.json", {
        "prepared_at": datetime.now().isoformat(timespec="seconds"),
        "backend": backend.name, "num_stocks": problem.n, "num_selected": problem.k,
        "depth": SETTINGS.depth, "shots": SETTINGS.final_shots,
        "gamma": theta[0] / qaoa.scale, "gamma_scaled": theta[0], "beta": theta[1],
        "parameter_source": "noiseless_local_optimization",
        "noiseless_expected_objective": expected,
        "verification_distance": distance, **logical_info, **info,
    })
    print("\nSaved in", FOLDER, "\nNo job was submitted. Next: python ibm-qaoa/stage2.py submit")


def sorted_qubits(isa):
    """Physical qubit measured for each stock, in stock order."""
    measured = {isa.find_bit(i.clbits[0]).index: isa.find_bit(i.qubits[0]).index
                for i in isa.data if i.operation.name == "measure"}
    return [measured[stock] for stock in sorted(measured)]


# ----------------------------------------------------------------- 2. submit

def submit():
    plan = read_json("prepared.json")
    if not plan:
        raise SystemExit("Run 'prepare' first")
    if read_json("job.json"):
        raise SystemExit("Already submitted. Use 'status' or 'results'.")

    # Load the exact circuit that was checked in step 1.
    with open(FOLDER / "circuit.qpy", "rb") as file:
        circuit = qpy.load(file)[0]

    service = ibm.connect()
    backend = ibm.get_backend(service, plan["backend"])
    print(f"Backend:  {backend.name}, {backend.status().pending_jobs} jobs pending")
    print(f"Circuit:  {plan['num_stocks']} stocks, {plan['two_qubit_gates']} two-qubit gates")
    print(f"Sending:  1 job, {plan['shots']} shots, limited to {SETTINGS.max_job_seconds} s of QPU time")
    print(f"Quota:    {service.usage().get('usage_remaining_seconds')} s remaining")
    age = datetime.now() - datetime.fromisoformat(plan["prepared_at"])
    if age > timedelta(hours=24):
        print("WARNING: compiled over 24 hours ago. Consider running 'prepare' again,"
              " because IBM recalibrates its devices.")
    if input("\nType SUBMIT to send this job to real hardware: ").strip() != "SUBMIT":
        raise SystemExit("Cancelled. Nothing was sent.")

    # The Sampler runs the circuit and returns the measured bitstrings.
    sampler = SamplerV2(mode=backend, options={
        "max_execution_time": SETTINGS.max_job_seconds,
        "environment": {"job_tags": ["portfolio-qaoa", "stage2"]}})
    job = sampler.run([circuit], shots=plan["shots"])      # <-- the job is sent here

    job_id = job.job_id()
    print("\nSubmitted. Job ID:", job_id)
    write_json("job.json", {"job_id": job_id, "backend": plan["backend"],
                            "submitted_at": datetime.now().isoformat(timespec="seconds")})
    print("You can close this window. Next: python ibm-qaoa/stage2.py status")


# ----------------------------------------------------------------- 3. status

def saved_job():
    saved = read_json("job.json")
    if not saved:
        raise SystemExit("No job has been submitted yet")
    return ibm.connect().job(saved["job_id"]), saved


def status():
    job, saved = saved_job()
    state = str(job.status())
    print(f"Job {saved['job_id']} on {saved['backend']}: {state}")
    for key, value in ibm.job_metadata(job).items():
        print(f"  {key}: {value}")
    if state == "DONE":
        print("Finished. Next: python ibm-qaoa/stage2.py results")
    elif state == "ERROR":
        print("IBM reported:", job.error_message())
    elif state != "CANCELLED":
        print("Not finished yet. Run 'status' again later.")


# ---------------------------------------------------------------- 4. results

def results():
    plan = read_json("prepared.json")
    job, saved = saved_job()
    state = str(job.status())
    if state != "DONE":
        raise SystemExit(f"The job is {state}, so there are no results to download")
    counts = job.result()[0].data.c.get_counts()
    problem = load_problem(plan["num_stocks"])
    table = counts_table(counts, problem, "ibm_hardware")
    table.to_csv(FOLDER / "counts.csv", index=False)       # saved before any analysis

    timing = ibm.job_metadata(job)
    for _ in range(6):                                     # QPU time can arrive late
        if timing.get("qpu_seconds") is not None:
            break
        time.sleep(10)
        timing = ibm.job_metadata(job)
    run_id = f"hardware_stage2_{saved['job_id']}"
    summary = {
        "run_id": run_id, "algorithm": "QAOA", "execution_type": "ibm_hardware",
        "job_id": saved["job_id"], "num_jobs": 1, "objective_evaluations": 0,
        "final_shots": plan["shots"],
        **{k: plan[k] for k in (
            "backend", "num_stocks", "num_selected", "depth", "gamma", "gamma_scaled", "beta",
            "parameter_source", "noiseless_expected_objective", "logical_depth",
            "circuit_depth", "two_qubit_gates", "estimated_fidelity", "compile_seconds")},
        **summarize_counts(table, problem), "qpu_seconds": None, **timing,
        # Submission to completion on IBM's clock: includes the queue, not only the QPU.
        "runtime_seconds": ibm._seconds_between(timing["created"], timing["finished"]),
    }
    add_reference(summary, exact_reference(problem))
    pd.DataFrame([summary]).to_csv(FOLDER / "summary.csv", index=False)
    # A copy where 'run_experiment.py compare' looks for finished runs.
    pd.DataFrame([summary]).to_csv(cfg.RESULTS_DIR / f"qaoa_{run_id}_summary.csv", index=False)

    print(f"\nREAL HARDWARE RESULT ({saved['backend']}, job {saved['job_id']})")
    if summary["feasible_found"]:
        print("  Best portfolio:       ", summary["best_feasible_stocks"])
        print(f"  Objective value:       {summary['best_feasible_objective']:.4f}"
              f"  (optimum {summary['optimal_objective']:.4f}, random guessing about "
              f"{summary['random_median_best_objective']:.4f})")
    else:
        print("  Best portfolio:        NONE with the required number of stocks")
    print(f"  Valid portfolios:      {summary['feasible_probability']:.2%}"
          f"  (random guessing {summary['random_feasible_probability']:.2%})")
    print(f"  Average objective:     {summary['mean_measured_objective']:.2f}"
          f"  (random guessing {summary['random_mean_objective']:.2f}, noiseless "
          f"{plan['noiseless_expected_objective']:.2f})")
    print(f"  QPU execution time:    {summary['qpu_seconds']} s")
    print(f"  Queue time:            {summary['queue_seconds']} s")
    print(f"  Submission to finish:  {summary['runtime_seconds']} s")
    print("Saved in", FOLDER)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"prepare": prepare, "submit": submit, "status": status, "results": results}
    parser.add_argument("step", choices=steps)
    steps[parser.parse_args().step]()
