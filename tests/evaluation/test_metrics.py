import math

import pytest

from arxiv_scaled.evaluation.metrics import (
    bootstrap_ci,
    expected_calibration_error,
    macro_f1,
    ndcg_at_k,
    paired_difference,
    recall_at_k,
    reciprocal_rank,
)


def test_ndcg_matches_a_hand_computation():
    # Gains at ranks 1 and 3; ideal order has them at ranks 1 and 2.
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "x", "b"], {"a": 1, "b": 1}, 10) == pytest.approx(expected)
    # Graded: the weaker document first.
    graded = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert ndcg_at_k(["low", "high"], {"high": 2, "low": 1}, 2) == pytest.approx(graded)
    assert ndcg_at_k(["x"], {}, 10) == 0


def test_recall_and_reciprocal_rank_cut_at_k_and_ignore_repeats():
    ranked = ["x", "x", "a", "b"]
    relevant = {"a": 1, "b": 1, "c": 1, "d": 0}
    assert recall_at_k(ranked, relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k(ranked, relevant, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(ranked, relevant, 10) == 0.5
    assert reciprocal_rank(ranked, relevant, 1) == 0


def test_macro_f1_counts_a_label_that_is_only_predicted():
    # a: P=1, R=0.5, F1=2/3. b: P=0.5, R=1, F1=2/3. c: 0.
    assert macro_f1(["a", "a", "b"], ["a", "b", "b"]) == pytest.approx(2 / 3)
    assert macro_f1(["a", "a"], ["a", "c"]) == pytest.approx((2 / 3 + 0) / 2)


def test_calibration_error_weights_each_bin_by_its_size():
    # Bin 0.9: accuracy 0.5, confidence 0.95. Bin 0.1: accuracy 0, confidence 0.15.
    error = expected_calibration_error([0.95, 0.95, 0.15, 0.15], [True, False, False, False])
    assert error == pytest.approx(0.5 * 0.45 + 0.5 * 0.15)
    assert expected_calibration_error([1.0], [True]) == 0


def test_bootstrap_intervals():
    assert bootstrap_ci([0.5] * 20) == (0.5, 0.5)
    low, high = bootstrap_ci([0.0, 1.0] * 50)
    assert 0.35 < low < 0.5 < high < 0.65
    assert bootstrap_ci([0.0, 1.0] * 50) == (low, high)
    better = paired_difference([0.6, 0.7, 0.8] * 10, [0.5, 0.6, 0.7] * 10)
    assert better["difference"] == pytest.approx(0.1)
    assert better["ci_low"] == pytest.approx(0.1)
