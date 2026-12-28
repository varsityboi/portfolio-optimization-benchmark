"""All tunable settings for the QAOA experiments. Command-line flags override these."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
Q_PATH = PROJECT_ROOT / "shared" / "Q.npy"
PRICES_PATH = PROJECT_ROOT / "shared" / "stock_prices.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
SA_DIR = PROJECT_ROOT / "classical-simulated-annealing"
ENV_PATH = PROJECT_ROOT / ".env"

ALLOWED_BACKENDS = ("ibm_fez", "ibm_kingston")

FULL_NUM_STOCKS = 25
FULL_STOCKS_TO_SELECT = 15
RISK_LAMBDA = 1.0


@dataclass
class Config:
    backend: str = "ibm_kingston"
    num_stocks: int = FULL_NUM_STOCKS      # fewer = a sub-portfolio of the same stocks
    depth: int = 1                         # QAOA depth p
    shots: int = 4096                      # per objective evaluation
    final_shots: int = 4096                # for the final measurement
    max_evaluations: int = 10              # COBYLA maxiter; one hardware job each
    initial_gamma: float | None = None     # None = noiseless local optimum (warm start)
    initial_beta: float | None = None
    rhobeg: float = 0.1                    # COBYLA initial step size
    tol: float = 1e-3                      # COBYLA final step size
    seed: int = 42
    compilation: str = "swap_network"      # or "standard"
    transpiler_seeds: int = 10             # layouts tried; the best estimate is kept
    resilience_level: int = 0              # 0 = raw hardware values, no error mitigation
    max_job_seconds: int = 60              # IBM stops any single job that exceeds this

    def validate(self):
        if self.backend not in ALLOWED_BACKENDS:
            raise ValueError(f"backend must be one of {ALLOWED_BACKENDS}")
        if not 3 <= self.num_stocks <= FULL_NUM_STOCKS:
            raise ValueError("num_stocks must be between 3 and 25")
        if self.depth < 1 or self.shots < 1 or self.final_shots < 1:
            raise ValueError("depth and shots must be positive")
        if self.max_evaluations < 2 * self.depth + 2:
            raise ValueError("COBYLA needs max_evaluations >= 2 * depth + 2")
        if self.compilation not in ("swap_network", "standard"):
            raise ValueError("compilation must be swap_network or standard")
        if (self.initial_gamma is None) != (self.initial_beta is None):
            raise ValueError("Set both initial_gamma and initial_beta, or neither")
        return self
