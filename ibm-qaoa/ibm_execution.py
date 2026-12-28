"""IBM Quantum access: connection, compilation, job submission and job records."""

import os
import time
from datetime import datetime

import numpy as np
from dotenv import load_dotenv
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService, SamplerV2

import config as cfg


def connect():
    """Connect with the credentials in .env. They are never printed or saved."""
    load_dotenv(cfg.ENV_PATH)
    token, instance = os.getenv("IBM_QUANTUM_API_KEY"), os.getenv("IBM_QUANTUM_INSTANCE")
    if not token or not instance:
        raise RuntimeError("IBM_QUANTUM_API_KEY or IBM_QUANTUM_INSTANCE is missing from .env")
    return QiskitRuntimeService(channel="ibm_quantum_platform", token=token, instance=instance)


def get_backend(service, name):
    backend = service.backend(name)
    status = backend.status()
    if not status.operational or status.status_msg != "active":
        raise RuntimeError(f"{name} is not available: {status.status_msg}")
    return backend


def estimate_fidelity(isa, target):
    """Rough chance that a shot has no error: gates, readout and decoherence.

    Uses the backend's reported calibration. Real devices are usually worse.
    """
    log_f, measured, used = 0.0, set(), set()
    for item in isa.data:
        name = item.operation.name
        qubits = tuple(isa.find_bit(q).index for q in item.qubits)
        if name == "barrier":
            continue
        used.update(qubits)
        if name == "measure":
            measured.add(qubits[0])
        error = getattr(target[name].get(qubits), "error", None) if name in target else None
        if error:
            log_f += np.log(max(1 - error, 1e-6))
    duration = isa.estimate_duration(target, unit="s")
    for q in used:
        if q not in measured:
            error = getattr(target["measure"].get((q,)), "error", None) or 0
            log_f += np.log(max(1 - error, 1e-6))
        t2 = target.qubit_properties[q].t2 if target.qubit_properties else None
        if t2:
            log_f -= duration / t2
    return float(np.exp(log_f)), duration


def compile_circuit(circuit, backend, seeds, base_seed=0):
    """Transpile with several seeds and keep the best estimated fidelity."""
    start = time.perf_counter()
    best = None
    for seed in range(base_seed, base_seed + seeds):
        isa = generate_preset_pass_manager(
            optimization_level=3, backend=backend, seed_transpiler=seed).run(circuit)
        fidelity, duration = estimate_fidelity(isa, backend.target)
        if best is None or fidelity > best[1]["estimated_fidelity"]:
            best = (isa, {
                "transpiler_seed": seed,
                "circuit_depth": isa.depth(),
                "two_qubit_depth": isa.depth(lambda i: len(i.qubits) == 2),
                "two_qubit_gates": isa.num_nonlocal_gates(),
                "circuit_duration_us": duration * 1e6,
                "estimated_fidelity": fidelity,
            })
    best[1]["compile_seconds"] = time.perf_counter() - start
    return best


def _seconds_between(start, end):
    if not start or not end:
        return None
    parse = lambda t: datetime.fromisoformat(str(t).replace("Z", "+00:00"))
    return (parse(end) - parse(start)).total_seconds()


def job_metadata(job):
    """Queue and QPU time as IBM reports them. qpu_seconds is absent until final."""
    metrics = job.metrics()
    times = metrics.get("timestamps") or {}
    usage = metrics.get("usage") or {}
    record = {
        "created": times.get("created"),
        "started": times.get("running"),
        "finished": times.get("finished"),
        "queue_seconds": _seconds_between(times.get("created"), times.get("running")),
    }
    if usage.get("status", "pending") != "pending":
        record["qpu_seconds"] = usage.get("qpu_charge_time_seconds")
    return record


class PrimitiveRunner:
    """Runs one job at a time, recording every job as soon as it is submitted."""

    def __init__(self, backend, settings, execution_type, save_jobs, max_jobs):
        self.backend = backend
        self.settings = settings
        self.execution_type = execution_type
        self.save_jobs = save_jobs
        self.max_jobs = max_jobs
        self.jobs = []
        self._handles = {}

    def _options(self):
        return {"max_execution_time": self.settings.max_job_seconds,
                "environment": {"job_tags": ["portfolio-qaoa"]}}

    def _run(self, submit, purpose, shots):
        if len(self.jobs) >= self.max_jobs:
            raise RuntimeError(f"Job budget of {self.max_jobs} reached; nothing was submitted")
        wall = time.perf_counter()
        job = submit()
        record = {
            "execution_type": self.execution_type,
            "backend": self.backend.name,
            "job_id": job.job_id(),
            "purpose": purpose,
            "requested_shots": shots,
            "status": "SUBMITTED",
        }
        self.jobs.append(record)
        self._handles[record["job_id"]] = job
        self.save_jobs(self.jobs)   # saved first, so a crash cannot lose the job ID
        print(f"  job {record['job_id']} ({purpose})", flush=True)
        try:
            result = job.result()
            record["status"] = str(job.status())
        except BaseException as error:
            record["status"] = f"FAILED: {type(error).__name__}"
            if isinstance(error, KeyboardInterrupt):
                try:
                    job.cancel()
                    record["status"] = "CANCEL REQUESTED"
                except Exception:
                    record["status"] = "INTERRUPTED: check this job on IBM Quantum"
            raise
        finally:
            record["wall_seconds"] = time.perf_counter() - wall
            self._add_ibm_metadata(job, record)
            self.save_jobs(self.jobs)
        return result, record

    def _add_ibm_metadata(self, job, record):
        if self.execution_type != "ibm_hardware":
            return
        try:
            record |= job_metadata(job)
        except Exception as error:
            print(f"  warning: no metadata for this job ({type(error).__name__})")

    def refresh_metadata(self, attempts=6, wait_seconds=10):
        """IBM may finalize QPU usage after a job ends, so ask again for a while."""
        if self.execution_type != "ibm_hardware":
            return
        for attempt in range(attempts):
            missing = [r for r in self.jobs if r.get("qpu_seconds") is None]
            if not missing:
                break
            if attempt:
                time.sleep(wait_seconds)
            for record in missing:
                self._add_ibm_metadata(self._handles[record["job_id"]], record)
        self.save_jobs(self.jobs)

    def estimate(self, isa, observable, purpose):
        """Expected value and standard error of an observable."""
        shots = self.settings.shots
        options = self._options() | {"default_shots": shots,
                                     "resilience_level": self.settings.resilience_level}
        estimator = EstimatorV2(mode=self.backend, options=options)
        result, record = self._run(lambda: estimator.run([(isa, observable)]), purpose, shots)
        data = result[0].data
        record["reported_shots"] = result[0].metadata.get("shots")
        self.save_jobs(self.jobs)
        return float(data.evs), float(data.stds), record

    def sample(self, isa, purpose):
        """Measurement counts, keyed by Qiskit bitstrings."""
        shots = self.settings.final_shots
        sampler = SamplerV2(mode=self.backend, options=self._options())
        result, record = self._run(lambda: sampler.run([isa], shots=shots), purpose, shots)
        counts = result[0].data.c.get_counts()
        record["reported_shots"] = sum(counts.values())
        self.save_jobs(self.jobs)
        return counts, record
