"""Session recommendations from recent item IDs.

History is an argument to each call. The library does not store user IDs or
share history between calls. Viewed IDs are newest first.
"""

from __future__ import annotations

from typing import Sequence

from .models import Hit, validate_limit
from .search import CatalogRecommender, rank_hits
from .vectors import l2_norm, normalize_unit

HISTORY_WINDOW = 20


def unique_newest_first(recent_ids: Sequence[str]) -> list[str]:
    """Keep the first occurrence of each ID. ``recent_ids`` is newest first."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item_id in recent_ids:
        if not isinstance(item_id, str) or item_id == "":
            raise ValueError("recent ids must be non-empty strings")
        if item_id in seen:
            continue
        seen.add(item_id)
        ordered.append(item_id)
    return ordered


def viewed_ids(recent_ids: Sequence[str]) -> set[str]:
    """Every viewed ID, including IDs older than the averaging window."""
    viewed: set[str] = set()
    for item_id in recent_ids:
        if not isinstance(item_id, str) or item_id == "":
            raise ValueError("recent ids must be non-empty strings")
        viewed.add(item_id)
    return viewed


def eligible_history_vectors(
    engine: CatalogRecommender,
    recent_ids: Sequence[str],
) -> list[tuple[float, ...]]:
    """Up to 20 newest unique eligible vectors, newest first."""
    vectors: list[tuple[float, ...]] = []
    for item_id in unique_newest_first(recent_ids):
        if len(vectors) >= HISTORY_WINDOW:
            break
        item = engine.catalog.get(item_id)
        if item is None or not item.eligible:
            continue
        stored = engine.index.get(item_id)
        if stored is None:
            continue
        vectors.append(stored)
    return vectors


def average_and_normalize(vectors: Sequence[Sequence[float]]) -> tuple[float, ...] | None:
    """Average vectors and normalize. A zero average returns ``None``."""
    if not vectors:
        return None
    dimensions = len(vectors[0])
    totals = [0.0] * dimensions
    for vector in vectors:
        if len(vector) != dimensions:
            raise ValueError("history vectors have mismatched dimensions")
        for index, value in enumerate(vector):
            totals[index] += value
    count = float(len(vectors))
    averaged = [value / count for value in totals]
    if l2_norm(averaged) == 0.0:
        return None
    unit = normalize_unit(averaged, label="history average")
    if unit is None:
        return None
    return tuple(unit)


def filter_fallback_ids(
    engine: CatalogRecommender,
    fallback_ids: Sequence[str],
    *,
    exclude_ids: set[str],
) -> list[str]:
    """Drop seen, inactive, sold-out, unknown, and duplicate fallback IDs.

    The caller applies the result limit only after this filter.
    """
    kept: list[str] = []
    seen: set[str] = set()
    for item_id in fallback_ids:
        if not isinstance(item_id, str) or item_id == "":
            raise ValueError("fallback ids must be non-empty strings")
        if item_id in seen or item_id in exclude_ids:
            continue
        seen.add(item_id)
        item = engine.catalog.get(item_id)
        if item is None or not item.eligible:
            continue
        kept.append(item_id)
    return kept


def fallback_hits(
    engine: CatalogRecommender,
    fallback_ids: Sequence[str],
    *,
    limit: int,
    exclude_ids: set[str],
) -> list[Hit]:
    """Fill remaining slots from fallback IDs after eligibility filtering."""
    filtered = filter_fallback_ids(engine, fallback_ids, exclude_ids=exclude_ids)
    return [
        Hit(id=item_id, score=None, reason="fallback")
        for item_id in filtered[:limit]
    ]


def recommend(
    engine: CatalogRecommender,
    recent_ids: Sequence[str],
    limit: int,
    fallback_ids: Sequence[str] | None = None,
) -> list[Hit]:
    """Recommend items from a newest-first session history.

    The profile is the normalized average of up to 20 newest unique eligible
    vectors. Every viewed ID is dropped from the result. Empty history or a
    zero average uses ``fallback_ids``. Separate calls do not share history.
    """
    validate_limit(limit)
    if fallback_ids is None:
        fallback_ids = ()
    if limit == 0:
        return []

    viewed = viewed_ids(recent_ids)
    history_vectors = eligible_history_vectors(engine, recent_ids)
    profile = average_and_normalize(history_vectors)
    if not recent_ids or profile is None:
        return fallback_hits(engine, fallback_ids, limit=limit, exclude_ids=viewed)

    scored = engine._score_eligible(profile, exclude_ids=viewed)
    hits = rank_hits(scored, limit=limit, reason="profile")
    if len(hits) < limit:
        hits.extend(
            fallback_hits(
                engine,
                fallback_ids,
                limit=limit - len(hits),
                exclude_ids=viewed | {hit.id for hit in hits},
            )
        )
    return hits
