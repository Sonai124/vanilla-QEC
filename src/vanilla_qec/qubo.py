from __future__ import annotations

import numpy as np
from qiskit_optimization import QuadraticProgram


def build_repetition_decode_qubo(syndrome: np.ndarray, p: float = 0.05, lam: float = 5.0) -> QuadraticProgram:
    """Create a QUBO for repetition-code decoding under bit-flip noise.

    Variables: e_i in {0,1} represent inferred bit-flip errors on physical qubits.

    Checks: syndrome[k] = e_k XOR e_{k+1}

    Objective (minimize):
      - a weight term that prefers small-weight error patterns (approx ML)
      - penalty terms that enforce syndrome consistency

    Uses XOR identity for binary variables:
        XOR(e_i,e_j) = e_i + e_j - 2 e_i e_j

    Enforcing XOR == s can be done via a squared penalty; constants are dropped.
    """
    s = np.asarray(syndrome, dtype=int)
    n = int(s.size) + 1

    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(name=f"e{i}")

    # Approx ML weight (negative log-likelihood up to constants)
    if p <= 0.0 or p >= 0.5:
        weight = 1.0
    else:
        weight = float(np.log((1.0 - p) / p))

    linear = {f"e{i}": weight for i in range(n)}
    quadratic: dict[tuple[str, str], float] = {}

    for k, sk in enumerate(s.tolist()):
        coeff = lam * (1 - 2 * int(sk))

        linear[f"e{k}"] += coeff
        linear[f"e{k+1}"] += coeff

        key = (f"e{k}", f"e{k+1}")
        quadratic[key] = quadratic.get(key, 0.0) - 2.0 * coeff

    qp.minimize(linear=linear, quadratic=quadratic)
    return qp
