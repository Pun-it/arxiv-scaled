from collections.abc import Mapping, Sequence

import numpy as np

from arxiv_scaled.core.ports import Vectors


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return scores


def min_max(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    return {key: (v - low) / (high - low) if high > low else 1.0 for key, v in scores.items()}


def weighted_fusion(
    dense: Mapping[str, float], lexical: Mapping[str, float], dense_weight: float
) -> dict[str, float]:
    first, second = min_max(dense), min_max(lexical)
    return {
        key: dense_weight * first.get(key, 0.0) + (1 - dense_weight) * second.get(key, 0.0)
        for key in first | second
    }


# Picks top_k IDs. mmr_lambda=None keeps the relevance order. An ID without a vector is never
# counted as similar to another one.
def select(
    relevance: Mapping[str, float],
    groups: Mapping[str, str],
    top_k: int,
    max_per_group: int,
    mmr_lambda: float | None = None,
    vectors: Mapping[str, Vectors] | None = None,
) -> list[str]:
    scaled = min_max(relevance)
    remaining = sorted(relevance, key=lambda key: (-relevance[key], key))
    chosen: list[str] = []
    used: dict[str, int] = {}
    closest = dict.fromkeys(remaining, 0.0)
    vectors = vectors or {}
    while remaining and len(chosen) < top_k:
        best = remaining[0]
        if mmr_lambda is not None:
            best = max(
                remaining,
                key=lambda key: mmr_lambda * scaled[key] - (1 - mmr_lambda) * closest[key],
            )
        remaining.remove(best)
        if used.get(groups[best], 0) >= max_per_group:
            continue
        chosen.append(best)
        used[groups[best]] = used.get(groups[best], 0) + 1
        if mmr_lambda is not None and best in vectors:
            for key in remaining:
                if key in vectors:
                    similarity = float(np.dot(vectors[best], vectors[key]))
                    closest[key] = max(closest[key], similarity)
    return chosen
