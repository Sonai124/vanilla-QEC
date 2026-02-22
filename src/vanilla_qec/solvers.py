from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from qiskit_algorithms import QAOA, NumPyMinimumEigensolver
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler
from qiskit_optimization.algorithms import MinimumEigenOptimizer


@dataclass
class SolverBundle:
    qaoa: MinimumEigenOptimizer
    exact: MinimumEigenOptimizer


def make_qaoa_solver(maxiter: int = 30, reps: int = 1, seed: Optional[int] = 1234) -> MinimumEigenOptimizer:
    """Create a reusable QAOA solver.

    Note: this uses local simulation via StatevectorSampler.
    """
    sampler = StatevectorSampler(seed=seed)
    qaoa_mes = QAOA(
        sampler=sampler,
        optimizer=COBYLA(maxiter=maxiter),
        reps=reps,
    )
    return MinimumEigenOptimizer(qaoa_mes)


def make_exact_solver() -> MinimumEigenOptimizer:
    """Exact baseline solver (classical)."""
    exact_mes = NumPyMinimumEigensolver()
    return MinimumEigenOptimizer(exact_mes)


def decode_with_solver(solver: MinimumEigenOptimizer, qp) -> np.ndarray:
    """Solve QuadraticProgram and return the best binary sample."""
    result = solver.solve(qp)
    return result.samples[0].x.astype(int)
