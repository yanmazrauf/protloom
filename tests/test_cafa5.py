import numpy as np
import pytest

from benchmarks.metrics import average_precision, curves, fmax, resample_weights
from research.cafa5 import PILOTS, sample_key


def test_cafa_averages_precision_over_covered_targets_and_recall_over_all():
    truth = np.array([[True, False], [False, True]])
    scores = np.array([[0.9, 0.8], [0.0, 0.0]])
    counts = np.array([[1, 1], [2, 0], [0, 2]])
    result = fmax(curves(scores, truth), counts)
    assert result == pytest.approx([2 / 3, 1, 0])


def test_threshold_reselected_inside_each_resample():
    truth = np.array([[True, False], [False, True]])
    scores = np.array([[0.9, 0.7], [0.0, 0.3]])
    counts = np.array([[1, 1], [2, 0], [0, 2]])
    assert fmax(curves(scores, truth), counts) == pytest.approx([6 / 7, 1, 1])


def test_average_precision_keeps_ties_and_missed_positives():
    truth = np.array([True, False, True])
    assert average_precision(np.array([0.5, 0.5, 0.0]), truth) == 0.25
    assert average_precision(np.zeros(3), truth) == 0


def test_empty_reference_is_rejected():
    with pytest.raises(ValueError, match="ground truth"):
        curves(np.ones((1, 2)), np.zeros((1, 2), dtype=bool))


def test_sample_order_is_independent_of_input_order():
    assert len(PILOTS) == 26
    ids = ["A", "B", "C"]
    assert sorted(ids, key=sample_key) == sorted(reversed(ids), key=sample_key)


def test_resampling_keeps_duplicate_sequences_together():
    weights = resample_weights(["x", "y", "x"], draws=100)
    assert np.array_equal(weights[:, 0], weights[:, 2])
    assert (weights[:, 0] + weights[:, 1] == 2).all()
    assert set(weights.sum(axis=1)) == {2, 3, 4}
