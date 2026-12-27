import pytest

from arxiv_scaled.evaluation.smallmodel import (
    CONTRADICT,
    NEI,
    SUPPORT,
    against,
    calibrate,
    compare,
    gold_label,
    parse_label,
    score,
)


def test_gold_label() -> None:
    assert gold_label({"evidence": {}}) == NEI
    assert gold_label({"evidence": {"1": [{"label": "CONTRADICT"}]}}) == CONTRADICT
    both = {"evidence": {"1": [{"label": "SUPPORT"}], "2": [{"label": "CONTRADICT"}]}}
    assert gold_label(both) is None


def test_a_bad_reply_is_not_enough_information() -> None:
    assert parse_label('{"label": "support"}') == SUPPORT
    assert parse_label('{"label": "maybe"}') == NEI
    assert parse_label("support") == NEI


def test_score_and_gains_by_hand() -> None:
    truth = [SUPPORT, SUPPORT, CONTRADICT, NEI]
    new = [SUPPORT, NEI, CONTRADICT, NEI]
    old = [SUPPORT, SUPPORT, NEI, CONTRADICT]
    # F1: support 2/3, contradict 1, not enough information 2/3.
    assert score(truth, new) == {"accuracy": 0.75, "macro_f1": pytest.approx(7 / 9)}
    assert against(truth, new, old) == {"gained": 2, "lost": 1}
    difference = compare(truth, new, old)["accuracy"]
    assert difference["difference"] == pytest.approx(0.25)
    assert difference["ci_low"] <= 0.25 <= difference["ci_high"]


def test_calibrate_drops_weak_verdicts() -> None:
    rows = [
        {"label": SUPPORT, "probability": 0.9},
        {"label": SUPPORT, "probability": 0.6},
        {"label": CONTRADICT, "probability": 0.4},
    ]
    assert calibrate(rows, [SUPPORT, NEI, NEI]) == 0.9
    assert calibrate(rows, [SUPPORT, SUPPORT, CONTRADICT]) == 0.0
