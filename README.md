# Quantum Optimization Benchmarking

Comparing classical and quantum methods on one real portfolio optimization problem: classical brute force, simulated annealing (SA), and QAOA on IBM quantum hardware. D-Wave quantum annealing is planned.

The aim is to measure solution quality, runtime, scaling and hardware behaviour. **This project does not claim quantum advantage.** Brute force solves the full problem exactly in under a minute.

## Problem

Choose exactly `k = 15` of `n = 25` stocks, using adjusted daily prices from 2021-01-01 to 2026-01-01. Minimize

```text
E(x) = λ xᵀΣx − μᵀx + P (Σxᵢ − k)²,    xᵢ ∈ {0, 1}
```

- `Σ`, `μ`: annualized covariance matrix and expected returns (daily values × 252)
- `λ = 1`: weight on risk
- `P ≈ 49.63`: penalty for not choosing exactly 15 stocks

As a QUBO, `E(x) = xᵀQx + P k²`. `shared/Q.npy` stores `Q` without the constant `P k²`.

| | Meaning | Best portfolio |
|---|---|---|
| **QUBO energy** | `xᵀQx` | -11164.4575 |
| **Objective** | `xᵀQx + P k²` | 2.6028 |

Stock order in `Q` is the alphabetical column order of `stock_prices.csv`, not the `TICKERS` order in `data_loader.py`.

## QUBO to Ising

Substituting `xᵢ = (1 − Zᵢ)/2` gives `H = C + Σ hᵢZᵢ + Σ_{i<j} JᵢⱼZᵢZⱼ`, where

```text
Jᵢⱼ = (Qᵢⱼ + Qⱼᵢ) / 4
hᵢ  = −Qᵢᵢ/2 − Σ_{j≠i} (Qᵢⱼ + Qⱼᵢ)/4
C   = Σ Qᵢᵢ/2 + Σ_{i<j} (Qᵢⱼ + Qⱼᵢ)/4
```

For 25 stocks this has 25 `Z` terms and 300 `ZZ` terms. The tests compare QUBO and Ising energies on 1,000 random portfolios.

## QAOA circuit

At depth `p`, the circuit starts in an equal superposition of all portfolios and applies `p` layers of `exp(−iγH)` followed by the X mixer `exp(−iβΣXᵢ)`.

- Every pair of stocks interacts, but IBM qubits only connect to their neighbours. By default the circuit uses a **swap network** on a line of qubits, in which each pair meets exactly once per layer. Tests confirm it is equivalent to Qiskit's `qaoa_ansatz`, which `--compilation standard` uses directly.
- The circuit uses `H / scale`. Result files give both `gamma` (original units) and `gamma_scaled` (the value optimized).
- The X mixer does not preserve the number of selected stocks, so some measurements are infeasible. They are counted and kept in all statistics.

## COBYLA

`scipy.optimize.minimize(method="COBYLA")` adjusts γ and β to lower the expected objective. It needs no gradients, and each evaluation is one circuit execution. In hardware mode, every evaluation is a real IBM Estimator job.

The default starting angles come from a **local noiseless calculation**, recorded as `noiseless_local_warm_start`. Set `--initial-gamma` (scaled) and `--initial-beta` to use your own.

## Setup

Requires Python 3.13 with `qiskit`, `qiskit-ibm-runtime`, `scipy`, `numpy`, `pandas`, `python-dotenv` and `yfinance`. `qiskit-aer` is optional and enables one extra test.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install qiskit qiskit-ibm-runtime scipy numpy pandas python-dotenv yfinance
```

Put your credentials in `.env`, which is gitignored:

```text
IBM_QUANTUM_API_KEY=...
IBM_QUANTUM_INSTANCE=...
```

## Running

```powershell
python -m unittest discover -s ibm-qaoa -v           # local tests
python ibm-qaoa/check_environment.py                 # check IBM access
python ibm-qaoa/run_experiment.py simulate           # noiseless local simulation
python ibm-qaoa/run_experiment.py plan               # compile and estimate cost, no jobs
python ibm-qaoa/run_experiment.py hardware --confirm-jobs 11   # REAL IBM JOBS
python ibm-qaoa/run_experiment.py compare            # table of all 25-stock results
python ibm-qaoa/compare_run.py <run_id>              # one run against classical and simulated results
```

Useful options: `--backend ibm_fez`, `--num-stocks 10`, `--depth 1`, `--shots 4096`, `--final-shots 4096`, `--max-evaluations 10`, `--seed 42`. All settings are in `ibm-qaoa/config.py`.

Hardware mode submits nothing unless `--confirm-jobs` equals the planned number of jobs. It never submits more than that, and it saves each job ID as soon as the job is submitted.

> `shared/data_loader.py` downloads prices again and overwrites `Q.npy`. The classical scripts overwrite their own result files. Rerunning `data_loader.py` makes existing results incomparable with new ones.

### Submitting the 25-stock circuit step by step

```powershell
python ibm-qaoa/stage2.py prepare    # build, compile and check, no job
python ibm-qaoa/stage2.py submit     # one REAL IBM job, after you type SUBMIT
python ibm-qaoa/stage2.py status     # check progress
python ibm-qaoa/stage2.py results    # download, analyse and save
```

This runs a single measurement at angles optimized locally without noise. COBYLA does not run on hardware in this experiment. Files are saved in `results/stage2_25_stocks/`.

## Results

QAOA files are named `results/qaoa_<run>_<type>.csv`, so runs never overwrite each other:

| Type | Contents |
|---|---|
| `evaluations` | Every COBYLA evaluation: angles, expected objective, standard error |
| `counts` | Every measured bitstring, with energy and feasibility |
| `summary` | One row for the whole run |
| `jobs` | IBM job IDs, status, queue time and QPU time |

Every row has an `execution_type`: `ibm_hardware` or `local_simulator_noiseless`. `results/` is gitignored, so use `git add -f` to commit a result.

## Methodology

- **Optimality gap:** calculated on the objective, not the QUBO energy. The large constant in the QUBO energy would make any portfolio look nearly optimal.
  - `absolute_gap = E − E_best`
  - `relative_gap = (E − E_best) / |E_best|`
  - `normalized_gap = (E − E_best) / (E_worst_feasible − E_best)`: 0 is the best 15-stock portfolio, 1 is the worst
- **Random baseline:** each run is compared with uniformly random bitstrings using the same number of shots. QAOA has shown something useful only if it beats this baseline. For 25 stocks, 9.74% of random bitstrings are feasible.
- **Timing:** `runtime_seconds` is wall-clock time and includes queueing. `queue_seconds` and `qpu_seconds` are reported by IBM and left empty when unavailable. `compile_seconds` and `classical_optimizer_seconds` are local.
- **Smaller problems:** `--num-stocks m` uses the first `m` stocks of the real data, selects 60% of them, and applies the same penalty formula. These are different problems, so compare their energies only with their own optimum.

## Limitations

- **Noise:** the 25-stock circuit at `p = 1` needs about 890 two-qubit gates. From reported calibration data, only about 0.5–2% of shots are expected to be error-free.
- **Shot noise:** for random 25-stock bitstrings, the standard error of the expected objective at 4,096 shots is about 12. COBYLA may be unable to tell nearby angles apart.
- **Selection bias:** the best measured evaluation is partly the luckiest one, so its value is biased low.
- **Search space:** SA only visits 15-stock portfolios. X-mixer QAOA searches all 2²⁵ bitstrings, which is a harder task.
- **Penalty size:** the penalty dominates the differences between good portfolios, so shallow QAOA mostly learns to select the right number of stocks.
- **Small problems:** with 10 stocks there are only 1,024 bitstrings, so thousands of shots will find the optimum even by chance. Compare feasibility and mean objective instead.
- **Error mitigation:** off by default (`resilience_level 0`).
- **Finance:** historical returns do not predict future returns. This is not investment advice.
