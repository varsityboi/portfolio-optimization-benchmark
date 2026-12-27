
import numpy as np
import pandas as pd
import time
from pathlib import Path

# ==========================================
# 1. LOAD QUBO MATRIX
# ==========================================

Q_path = Path(__file__).resolve().parent.parent / "shared" / "Q.npy"
Q = np.load(Q_path)

# ==========================================
# 2. PROBLEM PARAMETERS
# ==========================================

num_stocks = 25
stocks_to_select = 15

# ==========================================
# 3. SIMULATED ANNEALING PARAMETERS
# ==========================================

initial_temperature = 10
final_temperature = 0.01
iterations = 100_000

number_of_runs = 10

# Store results from every run
all_results = []

# ==========================================
# 4. PERFORM 10 INDEPENDENT RUNS
# ==========================================

for run in range(number_of_runs):

    print(f"\nStarting Run {run + 1}...")

    # Different random seed for every run
    rng = np.random.default_rng(run + 1)

    # Generate initial random portfolio
    current_x = np.zeros(num_stocks)

    selected = rng.choice(
        num_stocks,
        size=stocks_to_select,
        replace=False
    )

    current_x[selected] = 1

    # Calculate initial energy
    current_energy = current_x.T @ Q @ current_x

    # Store best solution
    best_x = current_x.copy()
    best_energy = current_energy

    # START TIMER
    start_time = time.perf_counter()

    # ======================================
    # SIMULATED ANNEALING LOOP
    # ======================================

    for i in range(iterations):

        # Cooling schedule
        temperature = initial_temperature * (
            final_temperature / initial_temperature
        ) ** (i / iterations)

        # Find selected and unselected stocks
        selected_indices = np.where(current_x == 1)[0]
        unselected_indices = np.where(current_x == 0)[0]

        # Select one stock to remove and one to add
        remove_index = rng.choice(selected_indices)
        add_index = rng.choice(unselected_indices)

        # Generate neighbouring portfolio
        new_x = current_x.copy()

        new_x[remove_index] = 0
        new_x[add_index] = 1

        # Calculate new energy
        new_energy = new_x.T @ Q @ new_x

        # Energy difference
        delta = new_energy - current_energy

        # Accept or reject
        if delta < 0 or rng.random() < np.exp(-delta / temperature):

            current_x = new_x
            current_energy = new_energy

        # Update best solution
        if current_energy < best_energy:

            best_energy = current_energy
            best_x = current_x.copy()

    # STOP TIMER
    end_time = time.perf_counter()

    execution_time = end_time - start_time

    # Store this run's results
    all_results.append({
        "run": run + 1,
        "seed": run + 1,
        "best_energy": best_energy,
        "execution_time_seconds": execution_time,
        "selected_stocks": tuple(np.where(best_x == 1)[0])
    })

    print("Best energy:", best_energy)
    print("Execution time:", execution_time, "seconds")

# ==========================================
# 5. CREATE RESULTS TABLE
# ==========================================

results_df = pd.DataFrame(all_results)

print("\nALL RUNS")
print("--------------------------------")
print(results_df.to_string(index=False))

# ==========================================
# 6. CALCULATE STATISTICS
# ==========================================

print("\nSUMMARY STATISTICS")
print("--------------------------------")

print("Average execution time:",
      results_df["execution_time_seconds"].mean())

print("Fastest execution time:",
      results_df["execution_time_seconds"].min())

print("Slowest execution time:",
      results_df["execution_time_seconds"].max())

print("Best energy across all runs:",
      results_df["best_energy"].min())

print("Worst energy across all runs:",
      results_df["best_energy"].max())

# ==========================================
# 7. CHECK OPTIMALITY
# ==========================================

brute_force_optimum = -11164.457504984948

successful_runs = np.sum(
    np.isclose(
        results_df["best_energy"],
        brute_force_optimum,
        rtol=0,
        atol=1e-8
    )
)

print("\nOPTIMALITY CHECK")
print("--------------------------------")

print("Runs finding global optimum:",
      successful_runs, "/", number_of_runs)

# ==========================================
# 8. SAVE RESULTS
# ==========================================

output_path = Path(__file__).resolve().parent / "sa_multiple_runs_results.csv"

results_df.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
