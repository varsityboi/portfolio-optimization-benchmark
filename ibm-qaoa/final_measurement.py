"""Turn measured bitstrings into portfolios, energies and feasibility."""

import numpy as np
import pandas as pd


def counts_table(counts, problem, execution_type):
    """One row per distinct bitstring, most frequent first. Nothing is dropped.

    Qiskit prints classical bit 0 (stock 0) on the right, so strings are reversed.
    The `portfolio` column therefore reads left to right in ticker order.
    """
    portfolios = [bits.replace(" ", "")[::-1] for bits in counts]
    x = np.array([[int(bit) for bit in p] for p in portfolios])
    shots = sum(counts.values())
    table = pd.DataFrame({
        "execution_type": execution_type,
        "portfolio": ["x" + p for p in portfolios],   # prefix keeps leading zeros
        "count": list(counts.values()),
        "probability": np.array(list(counts.values())) / shots,
        "num_selected": x.sum(axis=1),
        "feasible": x.sum(axis=1) == problem.k,
        "qubo_energy": problem.qubo_energy(x),
        "objective": problem.objective(x),
    })
    # Ties are ordered by bitstring, not energy, so rank 1 is not biased to good ones.
    table = table.sort_values(["count", "portfolio"], ascending=[False, True],
                              ignore_index=True)
    table.insert(1, "frequency_rank", table.index + 1)
    return table


def summarize_counts(table, problem):
    """Statistics over ALL shots, plus the best feasible portfolio, if any."""
    shots = int(table["count"].sum())
    feasible = table[table["feasible"]]
    top = table.iloc[0]
    summary = {
        "shots_measured": shots,
        "distinct_bitstrings": len(table),
        "mean_measured_objective": float((table["objective"] * table["count"]).sum() / shots),
        "feasible_probability": float(feasible["count"].sum() / shots),
        "most_frequent_portfolio": top["portfolio"],
        "most_frequent_count": int(top["count"]),
        "most_frequent_ties": int((table["count"] == top["count"]).sum()) - 1,
        "most_frequent_objective": float(top["objective"]),
        "most_frequent_feasible": bool(top["feasible"]),
        "feasible_found": not feasible.empty,
    }
    if not feasible.empty:
        best = feasible.loc[feasible["objective"].idxmin()]
        summary |= {
            "best_feasible_portfolio": best["portfolio"],
            "best_feasible_count": int(best["count"]),
            "best_feasible_energy": float(best["qubo_energy"]),
            "best_feasible_objective": float(best["objective"]),
            "best_feasible_stocks": " ".join(
                t for t, bit in zip(problem.tickers, best["portfolio"][1:]) if bit == "1"),
        }
    return summary
