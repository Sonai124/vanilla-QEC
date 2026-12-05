import math
from itertools import product

import numpy as np
import pytest

from vanilla_qec.qubo import build_repetition_decode_qubo


@pytest.mark.parametrize(
    ("p", "weight"),
    [(0.25, math.log(3.0)), (0.5, 0.0), (0.75, -math.log(3.0))],
)
def test_qubo_likelihood_weights(p, weight):
    qp = build_repetition_decode_qubo(np.array([0, 0]), p=p)
    no_flips = qp.objective.evaluate(np.array([0, 0, 0]))
    all_flips = qp.objective.evaluate(np.array([1, 1, 1]))

    assert all_flips - no_flips == pytest.approx(3.0 * weight)


@pytest.mark.parametrize(("p", "expected_bit"), [(0.0, 0), (1.0, 1)])
def test_qubo_deterministic_noise(p, expected_bit):
    qp = build_repetition_decode_qubo(np.array([0, 0]), p=p)
    energies = {
        bits: qp.objective.evaluate(np.array(bits))
        for bits in product((0, 1), repeat=3)
    }

    assert all(math.isfinite(energy) for energy in energies.values())
    minimum = min(energies.values())
    minimizers = [bits for bits, energy in energies.items() if energy == minimum]
    assert minimizers == [(expected_bit,) * 3]


def test_qubo_weight_stays_finite_at_smallest_positive_probability():
    p = math.nextafter(0.0, 1.0)
    qp = build_repetition_decode_qubo(np.array([0, 0]), p=p)
    all_flips = qp.objective.evaluate(np.array([1, 1, 1]))

    assert all_flips == pytest.approx(-3.0 * math.log(p))


@pytest.mark.parametrize("p", [-0.1, 1.1, math.nan])
def test_qubo_rejects_probability_out_of_range(p):
    with pytest.raises(ValueError, match=r"p must be in \[0,1\]"):
        build_repetition_decode_qubo(np.array([0, 0]), p=p)
