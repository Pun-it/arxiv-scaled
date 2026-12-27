"""Ranking, classification, and uncertainty measures."""

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

_SAMPLES = 2000


# Linear gain, as trec_eval ndcg_cut uses.
def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    found = list(dict.fromkeys(ranked))[:k]
    gain = sum(relevant.get(item, 0) / math.log2(n + 2) for n, item in enumerate(found))
    best = sorted(relevant.values(), reverse=True)[:k]
    ideal = sum(value / math.log2(n + 2) for n, value in enumerate(best))
    return gain / ideal if ideal else 0.0


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    wanted = {item for item, gain in relevant.items() if gain > 0}
    return len(wanted & set(list(dict.fromkeys(ranked))[:k])) / len(wanted) if wanted else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    for rank, item in enumerate(list(dict.fromkeys(ranked))[:k], start=1):
        if relevant.get(item, 0) > 0:
            return 1 / rank
    return 0.0


# Mean over each label that is true or predicted. A label with no hit counts as zero.
def macro_f1(truth: Sequence[str], predicted: Sequence[str]) -> float:
    pairs = list(zip(truth, predicted, strict=True))
    scores = []
    for label in sorted(set(truth) | set(predicted)):
        hit = sum(t == p == label for t, p in pairs)
        total = sum(t == label for t, _ in pairs) + sum(p == label for _, p in pairs)
        scores.append(2 * hit / total)
    return float(np.mean(scores)) if scores else 0.0


# Gap between confidence and accuracy in equal-width bins, weighted by bin size.
def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    if not confidences:
        return 0.0
    confidence = np.asarray(confidences, dtype=np.float64)
    hit = np.asarray(correct, dtype=np.float64)
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for number in range(bins):
        inside = which == number
        if inside.any():
            error += float(inside.mean() * abs(hit[inside].mean() - confidence[inside].mean()))
    return error


# Percentile bootstrap over case indices, for measures that are not a mean of case values.
def bootstrap_statistic(
    size: int,
    statistic: Callable[[NDArray[np.int64]], float],
    samples: int = _SAMPLES,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    if not size:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    values = [statistic(rng.integers(0, size, size)) for _ in range(samples)]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_ci(values: Sequence[float], seed: int = 0) -> tuple[float, float]:
    data = np.asarray(values, dtype=np.float64)
    return bootstrap_statistic(len(data), lambda picks: float(data[picks].mean()), seed=seed)


# New minus old on the same cases.
def paired_difference(
    new: Sequence[float], old: Sequence[float], seed: int = 0
) -> dict[str, float]:
    difference = [a - b for a, b in zip(new, old, strict=True)]
    low, high = bootstrap_ci(difference, seed)
    mean = float(np.mean(difference)) if difference else 0.0
    return {"difference": mean, "ci_low": low, "ci_high": high}
