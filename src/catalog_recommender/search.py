"""Catalog search and similar-item ranking by unrounded cosine score."""

from __future__ import annotations

from typing import Mapping, Sequence

from .models import Catalog, EmbeddingProvider, Hit, Item, validate_limit
from .vectors import VectorError, VectorIndex, cosine_similarity, normalize_unit, validate_vector


class UsageError(ValueError):
    """The caller asked for text search without an embedding provider."""


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    score = 0.0
    for a, b in zip(left, right):
        score += a * b
    return max(-1.0, min(1.0, score))


def rank_hits(scored: list[tuple[str, float]], *, limit: int, reason: str) -> list[Hit]:
    """Sort by unrounded score descending, then ID ascending, then apply limit."""
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return [Hit(id=item_id, score=score, reason=reason) for item_id, score in scored[:limit]]


class CatalogRecommender:
    """Search and recommend catalog items from supplied or provider vectors."""

    def __init__(
        self,
        items: Sequence[Item] | Catalog,
        *,
        vectors: Mapping[str, Sequence[object]] | None = None,
        provider: EmbeddingProvider | None = None,
    ) -> None:
        self.catalog = items if isinstance(items, Catalog) else Catalog(items)
        self.provider = provider
        self.index = VectorIndex(self.catalog, vectors=vectors, provider=provider)

    def search(self, text: str, limit: int = 10) -> list[Hit]:
        """Search by text. Requires an EmbeddingProvider.

        An empty query returns an empty list and does not call the provider.
        """
        validate_limit(limit)
        if not isinstance(text, str):
            raise TypeError("search text must be a string")
        if text == "":
            return []
        if self.provider is None:
            raise UsageError(
                "search(text) requires an EmbeddingProvider; use search_vector() "
                "when only precomputed vectors are available"
            )
        if limit == 0 or len(self.catalog) == 0:
            return []
        query = self.provider.embed(text)
        return self.search_vector(query, limit)

    def search_vector(self, vector: Sequence[object], limit: int = 10) -> list[Hit]:
        """Search by a query vector against eligible catalog items."""
        validate_limit(limit)
        if limit == 0 or len(self.catalog) == 0:
            return []
        query = self._prepare_query(vector)
        return rank_hits(self._score_eligible(query), limit=limit, reason="search")

    def similar(self, item_id: str, limit: int = 10) -> list[Hit]:
        """Return similar eligible items. The source item is never included."""
        validate_limit(limit)
        if not isinstance(item_id, str) or item_id == "":
            raise ValueError("item_id must be a non-empty string")
        self.catalog.require(item_id)
        source = self.index.require(item_id)
        if limit == 0 or len(self.catalog) == 0:
            return []
        scored = [
            (hit_id, score)
            for hit_id, score in self._score_eligible(source)
            if hit_id != item_id
        ]
        return rank_hits(scored, limit=limit, reason="similar")

    def _prepare_query(self, vector: Sequence[object]) -> tuple[float, ...]:
        values = validate_vector(vector, dimensions=self.index.dimensions, label="query vector")
        unit = normalize_unit(values, label="query vector")
        if unit is None:
            raise VectorError("query vector must not be the zero vector")
        return tuple(unit)

    def _score_eligible(
        self,
        query: Sequence[float],
        *,
        exclude_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        blocked = exclude_ids or set()
        scored: list[tuple[str, float]] = []
        for item in self.catalog.eligible_items():
            if item.id in blocked:
                continue
            stored = self.index.get(item.id)
            if stored is None:
                continue
            scored.append((item.id, _dot(query, stored)))
        return scored

    def recommend(
        self,
        recent_ids: Sequence[str],
        limit: int = 10,
        fallback_ids: Sequence[str] | None = None,
    ) -> list[Hit]:
        """Recommend from newest-first recent IDs. History is not stored."""
        from .recommend import recommend as recommend_items

        return recommend_items(self, recent_ids, limit, fallback_ids)

    def score_against(self, left: Sequence[object], right: Sequence[object]) -> float:
        """Public cosine helper used by tests and callers that already have vectors."""
        return cosine_similarity(left, right)
