"""Unit tests for sampling and FVA modules."""

import pytest
import numpy as np
from bilevel_milp_dnn.sampling.gapsplit import GapSplitSampler


def test_compute_target_continuous():
    # Max gap between 2.0 and 10.0 -> target = 6.0
    samples = np.array([[0.0, 2.0, 10.0]])
    target = GapSplitSampler.compute_target(
        samples=samples,
        var_index=0,
        var_type="C",
        lower_bound=0.0,
        var_range=10.0,
    )
    assert target == pytest.approx(6.0)


def test_compute_target_discrete():
    # Samples: 0 appears 2 times, 1 appears 1 time -> Target least frequent: 1
    samples = np.array([[0.0, 0.0, 1.0]])
    target = GapSplitSampler.compute_target(
        samples=samples,
        var_index=0,
        var_type="B",
        lower_bound=0.0,
        var_range=1.0,
    )
    assert target == pytest.approx(1.0)
