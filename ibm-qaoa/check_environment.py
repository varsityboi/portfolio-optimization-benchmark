import os
import qiskit
import qiskit_ibm_runtime
import scipy

from dotenv import load_dotenv
from qiskit_ibm_runtime import QiskitRuntimeService

# Load credentials from the project's .env file
load_dotenv()

api_key = os.getenv("IBM_QUANTUM_API_KEY")
instance = os.getenv("IBM_QUANTUM_INSTANCE")

if not api_key or not instance:
    raise ValueError("IBM API key or instance CRN missing from .env")

print("Qiskit version:", qiskit.__version__)
print("IBM Runtime version:", qiskit_ibm_runtime.__version__)
print("SciPy version:", scipy.__version__)

# Connect using credentials from .env
service = QiskitRuntimeService(
    channel="ibm_quantum_platform",
    token=api_key,
    instance=instance
)

print("\nSuccessfully connected to IBM Quantum!")

print("\nAvailable operational backends:")

for backend in service.backends():
    if backend.status().operational:
        print(
            backend.name,
            "| Qubits:", backend.num_qubits
        )
