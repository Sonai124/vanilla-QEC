from __future__ import annotations

import time
from typing import Iterable, List, Dict, Any

import numpy as np

from .repetition import sample_bitflip_errors, syndrome_from_error, majority_vote
from .qubo import build_repetition_decode_qubo
from .solvers import make_qaoa_solver, make_exact_solver, decode_with_solver


def run_experiment(
    n: int = 5,
    p_values: Iterable[float] = (0.01, 0.03, 0.05, 0.07, 0.10),
    shots: int = 200,
    lam: float = 5.0,
    reps: int = 1,
    maxiter: int = 30,
    seed: int = 42,
    use_exact: bool = True,
) -> List[Dict[str, Any]]:
    """Monte-Carlo logical error rate (LER) for repetition code.

    Encodes logical-0 as all zeros.
    """
    if n < 3 or n % 2 == 0:
        raise ValueError("n must be an odd integer >= 3 for a repetition code")

    rng = np.random.default_rng(seed)

    qaoa_solver = make_qaoa_solver(maxiter=maxiter, reps=reps, seed=seed)
    exact_solver = make_exact_solver() if use_exact else None

    results: List[Dict[str, Any]] = []

    for p in p_values:
        qaoa_fail = 0
        exact_fail = 0
        total_qaoa_time = 0.0

        for _ in range(shots):
            # logical 0 -> all zeros
            codeword = np.zeros(n, dtype=int)

            # physical errors
            e_true = sample_bitflip_errors(rng, n=n, p=float(p))
            received = codeword ^ e_true

            syndrome = syndrome_from_error(e_true)

            qp = build_repetition_decode_qubo(syndrome, p=float(p), lam=lam)

            t0 = time.time()
            e_hat = decode_with_solver(qaoa_solver, qp)
            total_qaoa_time += time.time() - t0

            corrected = received ^ e_hat
            if majority_vote(corrected) != 0:
                qaoa_fail += 1

            if use_exact and exact_solver is not None:
                e_hat_ex = decode_with_solver(exact_solver, qp)
                corrected_ex = received ^ e_hat_ex
                if majority_vote(corrected_ex) != 0:
                    exact_fail += 1

        results.append(
            {
                "n": n,
                "p": float(p),
                "shots": shots,
                "lam": lam,
                "reps": reps,
                "maxiter": maxiter,
                "qaoa_LER": qaoa_fail / shots,
                "exact_LER": (exact_fail / shots) if use_exact else None,
                "avg_qaoa_time_s": total_qaoa_time / shots,
            }
        )

    return results
