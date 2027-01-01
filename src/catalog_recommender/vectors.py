"""Vector validation, unit-length normalization, and an in-memory index.

Math uses the standard library only. Catalog vectors are normalized once when
the index is built and then reused for later queries.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from .models import Catalog, EmbeddingProvider, Item


class VectorError(ValueError):
    """Invalid vector shape, dimension, or numeric value."""


@dataclass(frozen=True, slots=True)
class SkipStatus:
    """Why an item was omitted from the searchable index."""

    item_id: str
    status: str


def _as_finite_floats(vector: Sequence[object], *, label: str) -> list[float]:
    if isinstance(vector, (str, bytes, bytearray)) or not isinstance(vector, Sequence):
        raise VectorError(f"{label} must be a sequence of numbers")
    if len(vector) == 0:
        raise VectorError(f"{label} must not be empty")
    values: list[float] = []
    for index, raw in enumerate(vector):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise VectorError(f"{label} value at index {index} must be a finite number")
        try:
            value = float(raw)
        except OverflowError as error:
            raise VectorError(f"{label} value at index {index} is outside finite float range") from error
        if not math.isfinite(value):
            raise VectorError(f"{label} contains a non-finite number")
        values.append(value)
    return values


def validate_vector(
    vector: Sequence[object],
    *,
    dimensions: int | None = None,
    label: str = "vector",
) -> list[float]:
    """Return a finite float vector. Empty, NaN, and infinity are rejected."""
    values = _as_finite_floats(vector, label=label)
    if dimensions is not None and len(values) != dimensions:
        raise VectorError(
            f"{label} dimension mismatch: expected {dimensions}, got {len(values)}"
        )
    return values


def l2_norm(vector: Sequence[float]) -> float:
    """Euclidean length computed with scaling to avoid overflow."""
    scale = max((abs(value) for value in vector), default=0.0)
    if scale == 0.0:
        return 0.0
    total = 0.0
    for value in vector:
        scaled = value / scale
        total += scaled * scaled
    return scale * math.sqrt(total)


def normalize_unit(vector: Sequence[object], *, label: str = "vector") -> list[float] | None:
    """Normalize to unit length. A zero vector returns ``None``."""
    values = validate_vector(vector, label=label)
    # Normalize in scaled space: the true norm itself can overflow or
    # round to a subnormal value even when every input is finite.
    scale = max(abs(value) for value in values)
    if scale == 0.0:
        return None
    scaled = [value / scale for value in values]
    length = math.sqrt(math.fsum(value * value for value in scaled))
    return [value / length for value in scaled]


def cosine_similarity(left: Sequence[object], right: Sequence[object]) -> float:
    """Cosine similarity of two vectors.

    Same direction yields 1, orthogonal vectors yield 0, and opposite
    directions yield -1. Mismatched dimensions, NaN, infinity, and empty
    vectors are rejected. A zero vector has no direction and is rejected.
    """
    left_values = validate_vector(left, label="left vector")
    right_values = validate_vector(right, dimensions=len(left_values), label="right vector")
    left_unit = normalize_unit(left_values, label="left vector")
    right_unit = normalize_unit(right_values, label="right vector")
    if left_unit is None or right_unit is None:
        raise VectorError("cosine similarity is undefined for a zero vector")
    score = 0.0
    for a, b in zip(left_unit, right_unit):
        score += a * b
    if not math.isfinite(score):
        raise VectorError("similarity score is not finite")
    return max(-1.0, min(1.0, score))


class VectorIndex:
    """Catalog vectors stored at unit length after a single build pass."""

    def __init__(
        self,
        catalog: Catalog,
        *,
        vectors: Mapping[str, Sequence[object]] | None = None,
        provider: EmbeddingProvider | None = None,
    ) -> None:
        if vectors is None and provider is None and len(catalog) > 0:
            raise VectorError("index build requires precomputed vectors or an EmbeddingProvider")
        self._catalog = catalog
        self._provider = provider
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._skipped: list[SkipStatus] = []
        self._dimensions: int | None = None
        self._catalog_embed_count = 0
        self._build(vectors)

    @property
    def dimensions(self) -> int | None:
        return self._dimensions

    @property
    def skipped(self) -> tuple[SkipStatus, ...]:
        return tuple(self._skipped)

    @property
    def catalog_embed_count(self) -> int:
        """How many times catalog texts were embedded during the build."""
        return self._catalog_embed_count

    def has_vector(self, item_id: str) -> bool:
        return item_id in self._vectors

    def get(self, item_id: str) -> tuple[float, ...] | None:
        return self._vectors.get(item_id)

    def require(self, item_id: str) -> tuple[float, ...]:
        vector = self.get(item_id)
        if vector is None:
            skipped = next((entry for entry in self._skipped if entry.item_id == item_id), None)
            if skipped is not None:
                raise VectorError(
                    f"catalog id {item_id!r} was skipped during index build: {skipped.status}"
                )
            raise KeyError(f"unknown catalog id: {item_id}")
        return vector

    def _ensure_dimensions(self, length: int, *, label: str) -> None:
        if self._dimensions is None:
            if length <= 0:
                raise VectorError(f"{label} must not be empty")
            self._dimensions = length
            return
        if length != self._dimensions:
            raise VectorError(
                f"{label} dimension mismatch: expected {self._dimensions}, got {length}"
            )

    def _source_vector(
        self,
        item: Item,
        vectors: Mapping[str, Sequence[object]] | None,
    ) -> Sequence[object]:
        if vectors is not None:
            if item.id not in vectors:
                raise VectorError(f"missing precomputed vector for catalog id: {item.id}")
            return vectors[item.id]
        if self._provider is None:
            raise VectorError("index build requires precomputed vectors or an EmbeddingProvider")
        self._catalog_embed_count += 1
        try:
            return self._provider.embed(item.text)
        except VectorError:
            raise
        except Exception as exc:
            raise VectorError(f"embedding provider failed for {item.id}: {exc}") from exc

    def _build(self, vectors: Mapping[str, Sequence[object]] | None) -> None:
        for item in self._catalog.items:
            raw = self._source_vector(item, vectors)
            values = validate_vector(raw, label=f"vector for {item.id}")
            self._ensure_dimensions(len(values), label=f"vector for {item.id}")
            unit = normalize_unit(values, label=f"vector for {item.id}")
            if unit is None:
                self._skipped.append(SkipStatus(item_id=item.id, status="zero_vector"))
                continue
            self._vectors[item.id] = tuple(unit)
