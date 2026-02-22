import numpy as np
from vanilla_qec.repetition import syndrome_from_error, majority_vote


def test_syndrome():
    e = np.array([0, 1, 1, 0, 1])
    s = syndrome_from_error(e)
    assert s.tolist() == [1, 0, 1, 1]


def test_majority_vote():
    assert majority_vote(np.array([0, 0, 1, 0, 1])) == 0
    assert majority_vote(np.array([1, 1, 0, 1, 0])) == 1
