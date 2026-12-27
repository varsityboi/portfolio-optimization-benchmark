import numpy as np
import pandas as pd
import time
from itertools import combinations
from pathlib import Path

# Load the QUBO matrix
Q = np.load(Path(__file__).resolve().parent.parent / "shared" / "Q.npy")

num_stocks = 25
stocks_to_select = 15

best_energy = float("inf")
best_portfolio = None

# START TIMER
start_time = time.perf_counter()

# Generate every possible combination
for combination in combinations(range(num_stocks), stocks_to_select):

    x = np.zeros(num_stocks)

    for index in combination:
        x[index] = 1

    energy = x.T @ Q @ x

    if energy < best_energy:
        best_energy = energy
        best_portfolio = combination

# STOP TIMER
end_time = time.perf_counter()

# Calculate elapsed time
execution_time = end_time - start_time

print("Best energy:", best_energy)
print("Selected stock indices:", best_portfolio)
print("Execution time:", execution_time, "seconds")

# Save the results
results = pd.DataFrame([{
    "algorithm": "Brute Force",
    "num_stocks": num_stocks,
    "stocks_to_select": stocks_to_select,
    "best_energy": best_energy,
    "execution_time_seconds": execution_time
}])

output_path = Path(__file__).resolve().parent.parent / "results" / "brute_force_results.csv"
results.to_csv(output_path, index=False)
print("Saved to:", output_path)
