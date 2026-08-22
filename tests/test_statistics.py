import numpy as np

from decision_memory.statistics import paired_bootstrap


def test_paired_bootstrap_sign_and_size():
    result = paired_bootstrap(np.array([0.1, 0.2, 0.3]), draws=2000, seed=4)
    assert result["estimate"] == 0.20000000000000004
    assert result["ci_low"] > 0
    assert result["n_pairs"] == 3

