import numpy as np


def syndrome_from_error(error: np.ndarray) -> np.ndarray:
    """Repetition code syndrome: s_k = e_k XOR e_{k+1}."""
    e = np.asarray(error, dtype=int)
    if e.ndim != 1 or e.size < 2:
        raise ValueError("error must be a 1D array of length >= 2")
    return (e[:-1] ^ e[1:]).astype(int)


def majority_vote(bits: np.ndarray) -> int:
    """Majority vote decision for repetition code logical bit."""
    b = np.asarray(bits, dtype=int)
    return int(np.sum(b) > (b.size // 2))


def sample_bitflip_errors(rng: np.random.Generator, n: int, p: float) -> np.ndarray:
    """Sample i.i.d. bit-flip errors."""
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0,1]")
    return (rng.random(n) < p).astype(int)
