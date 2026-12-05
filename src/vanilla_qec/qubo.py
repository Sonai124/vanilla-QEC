from __future__ import annotations

import math

import numpy as np
from qiskit_optimization import QuadraticProgram


def build_repetition_decode_qubo(syndrome: np.ndarray, p: float = 0.05, lam: float = 5.0) -> QuadraticProgram:
    """Create a QUBO for repetition-code decoding under bit-flip noise.

    Variables: e_i in {0,1} represent inferred bit-flip errors on physical qubits.

    Checks: syndrome[k] = e_k XOR e_{k+1}

    Objective (minimize):
      - a negative log-likelihood term for the error pattern
      - penalty terms for syndrome mismatches

    The bit-flip probability p is in [0, 1]. At either endpoint, the noise
    produces a zero syndrome and a single possible error pattern. A finite
    signed weight favors that pattern in the QUBO.

    Uses XOR identity for binary variables:
        XOR(e_i,e_j) = e_i + e_j - 2 e_i e_j

    Enforcing XOR == s can be done via a squared penalty; constants are dropped.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0,1]")

    s = np.asarray(syndrome, dtype=int)
    n = int(s.size) + 1

    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(name=f"e{i}")

    if p == 0.0:
        weight = 1.0
    elif p == 1.0:
        weight = -1.0
    else:
        weight = math.log1p(-p) - math.log(p)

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
