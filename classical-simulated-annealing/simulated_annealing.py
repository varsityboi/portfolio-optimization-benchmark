
import numpy as np
import time
import pandas as pd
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

# Random number generator
rng = np.random.default_rng(42)

# ==========================================
# 4. INITIALIZE RANDOM PORTFOLIO
# ==========================================

current_x = np.zeros(num_stocks)

selected = rng.choice(
    num_stocks,
    size=stocks_to_select,
    replace=False
)

current_x[selected] = 1

# Calculate initial energy
current_energy = current_x.T @ Q @ current_x

# Store the best solution found so far
best_x = current_x.copy()
best_energy = current_energy

# ==========================================
# 5. START TIMER
# ==========================================

start_time = time.perf_counter()

# ==========================================
# 6. SIMULATED ANNEALING LOOP
# ==========================================

for i in range(iterations):

    # Reduce temperature gradually
    temperature = initial_temperature * (
        final_temperature / initial_temperature
    ) ** (i / iterations)

    # Find selected and unselected stocks
    selected_indices = np.where(current_x == 1)[0]
    unselected_indices = np.where(current_x == 0)[0]

    # Randomly choose one stock to remove and one to add
    remove_index = rng.choice(selected_indices)
    add_index = rng.choice(unselected_indices)

    # Create a new portfolio
    new_x = current_x.copy()

    new_x[remove_index] = 0
    new_x[add_index] = 1

    # Calculate energy of new portfolio
    new_energy = new_x.T @ Q @ new_x

    # Calculate energy difference
    delta = new_energy - current_energy

    # Accept or reject the new portfolio
    if delta < 0 or rng.random() < np.exp(-delta / temperature):

        current_x = new_x
        current_energy = new_energy

    # Update the best solution
    if current_energy < best_energy:

        best_energy = current_energy
        best_x = current_x.copy()

# ==========================================
# 7. STOP TIMER
# ==========================================

end_time = time.perf_counter()

execution_time = end_time - start_time

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\nSIMULATED ANNEALING RESULTS")
print("--------------------------------")

print("Best energy:", best_energy)

print(
    "Selected stock indices:",
    tuple(np.where(best_x == 1)[0])
)

print("Number of selected stocks:", int(np.sum(best_x)))

print("Execution time:", execution_time, "seconds")

print("Total iterations:", iterations)

# ==========================================
# 9. SAVE RESULTS
# ==========================================

results = pd.DataFrame([{
    "algorithm": "Simulated Annealing",
    "num_stocks": num_stocks,
    "stocks_to_select": stocks_to_select,
    "best_energy": best_energy,
    "execution_time_seconds": execution_time,
    "iterations": iterations
}])

output_path = Path(__file__).resolve().parent / "simulated_annealing_results.csv"

results.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
