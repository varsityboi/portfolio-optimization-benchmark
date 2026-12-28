"""Local checks. Run: python -m unittest discover -s ibm-qaoa -v   (no IBM jobs)"""

import importlib.util
import unittest

import numpy as np
from qiskit.quantum_info import Statevector

import config as cfg
from final_measurement import counts_table, summarize_counts
from portfolio_problem import all_objectives, exact_reference, index_to_x, load_problem
from qaoa_circuit import build_qaoa, exact_p1_objective, exact_probabilities
from qubo_to_ising import max_conversion_error, qubo_to_ising

HAS_AER = importlib.util.find_spec("qiskit_aer") is not None


def stock_probabilities(qaoa, theta):
    """Circuit output probabilities, reordered so that bit i is stock i."""
    state = Statevector(qaoa.bind(theta))
    return state.probabilities(qargs=qaoa.wire_of)


class IsingTests(unittest.TestCase):
    def test_full_problem_conversion(self):
        self.assertLess(max_conversion_error(load_problem().Q), 1e-8)

    def test_asymmetric_q(self):
        Q = np.random.default_rng(1).normal(size=(7, 7))
        self.assertLess(max_conversion_error(Q), 1e-10)

    def test_operator_uses_correct_qubit_order(self):
        problem = load_problem(5)
        constant, _, _ = qubo_to_ising(problem.Q)
        for compilation in ("standard", "swap_network"):
            qaoa = build_qaoa(problem, 1, compilation)
            diagonal = qaoa.observable.to_matrix().diagonal().real + qaoa.constant
            for index in range(32):
                x = index_to_x(index, 5)
                wires = sum(int(x[i]) << qaoa.wire_of[i] for i in range(5))
                self.assertAlmostEqual(diagonal[wires], problem.objective(x), places=8)


class ProblemTests(unittest.TestCase):
    def test_enumeration_matches_direct_energy(self):
        problem = load_problem(9)
        objectives = all_objectives(problem)
        for index in (0, 1, 77, 300, 511):
            self.assertAlmostEqual(objectives[index],
                                   problem.objective(index_to_x(index, 9)), places=2)

    def test_reference_matches_recorded_brute_force(self):
        problem = load_problem()
        reference = exact_reference(problem)
        self.assertAlmostEqual(problem.qubo_energy(reference.best_x),
                               -11164.457504984948, places=8)


class CircuitTests(unittest.TestCase):
    def test_all_implementations_agree(self):
        """Qiskit's ansatz, the swap network and the fast simulator are identical."""
        for n in (5, 6):
            problem = load_problem(n)
            objectives = all_objectives(problem)
            for depth in (1, 2, 3):
                theta = np.random.default_rng(n + depth).uniform(-1, 1, 2 * depth)
                fast = exact_probabilities(problem, theta, objectives)
                for compilation in ("standard", "swap_network"):
                    qaoa = build_qaoa(problem, depth, compilation)
                    np.testing.assert_allclose(stock_probabilities(qaoa, theta), fast, atol=2e-5)

    def test_closed_form_p1(self):
        problem = load_problem(7)
        qaoa = build_qaoa(problem)
        for seed in range(5):
            theta = np.random.default_rng(seed).uniform(-1, 1, 2)
            exact = Statevector(qaoa.bind(theta)).expectation_value(qaoa.observable).real
            self.assertAlmostEqual(exact_p1_objective(problem, theta),
                                   exact + qaoa.constant, places=7)


class MeasurementTests(unittest.TestCase):
    def test_bit_order_and_feasibility(self):
        problem = load_problem(5)   # selects 3
        table = counts_table({"00111": 1, "10000": 9}, problem, "test")
        self.assertEqual(table["portfolio"].tolist(), ["x00001", "x11100"])
        summary = summarize_counts(table, problem)
        self.assertEqual(summary["feasible_probability"], 0.1)
        self.assertFalse(summary["most_frequent_feasible"])
        self.assertEqual(summary["best_feasible_portfolio"], "x11100")

    def test_frequency_ties_do_not_favour_low_energy(self):
        problem = load_problem(5)
        table = counts_table({"00111": 1, "00000": 1}, problem, "test")
        self.assertEqual(table["portfolio"][0], "x00000")
        self.assertEqual(summarize_counts(table, problem)["most_frequent_ties"], 1)

    def test_qpu_time_is_recorded_only_when_final(self):
        from ibm_execution import PrimitiveRunner

        class Job:
            usage = {"status": "pending", "qpu_charge_time_seconds": 1}

            def metrics(self):
                return {"timestamps": {"created": "2026-01-01T00:00:00Z",
                                       "running": "2026-01-01T00:00:05.5Z"},
                        "usage": self.usage}

        runner = PrimitiveRunner(None, None, "ibm_hardware", lambda jobs: None, 1)
        job, record = Job(), {}
        runner._add_ibm_metadata(job, record)
        self.assertEqual(record["queue_seconds"], 5.5)
        self.assertNotIn("qpu_seconds", record)
        job.usage = {"status": "done", "qpu_charge_time_seconds": 3}
        runner._add_ibm_metadata(job, record)
        self.assertEqual(record["qpu_seconds"], 3)

    def test_no_feasible_result_is_reported(self):
        problem = load_problem(5)
        summary = summarize_counts(counts_table({"00000": 4}, problem, "test"), problem)
        self.assertFalse(summary["feasible_found"])


@unittest.skipUnless(HAS_AER, "qiskit-aer is not installed")
class PrimitiveTests(unittest.TestCase):
    """The real Estimator and Sampler code path, on a simulated IBM device."""

    def test_layout_and_measurement_mapping(self):
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2
        import ibm_execution as ibm
        from run_experiment import prepare

        ideal = AerSimulator.from_backend(FakeGuadalupeV2(), noise_model=None)
        problem = load_problem(6)
        theta = np.array([0.3, 0.4])
        exact = exact_probabilities(problem, theta, all_objectives(problem))
        for compilation in ("standard", "swap_network"):
            settings = cfg.Config(num_stocks=6, shots=20000, final_shots=20000,
                                  transpiler_seeds=1, compilation=compilation)
            prepared = prepare(settings, ideal, problem)
            self.assertNotIn("depth", prepared["info"])   # would overwrite QAOA depth
            runner = ibm.PrimitiveRunner(ideal, settings, "test", lambda jobs: None, 2)
            qaoa = prepared["qaoa"]
            value, error, _ = runner.estimate(qaoa.bind(theta, prepared["isa"]),
                                              prepared["observable"], "test")
            self.assertLess(abs(value + qaoa.constant - exact_p1_objective(problem, theta)),
                            6 * error + 1e-6)
            counts, record = runner.sample(qaoa.bind(theta, prepared["measured"]), "test")
            self.assertEqual(record["reported_shots"], 20000)
            measured = np.zeros(64)
            for bits, count in counts.items():
                measured[int(bits, 2)] = count / 20000
            self.assertLess(np.abs(measured - exact).sum() / 2, 0.05)
            with self.assertRaises(RuntimeError):   # the job budget is enforced
                runner.sample(prepared["measured"], "test")


if __name__ == "__main__":
    unittest.main()
