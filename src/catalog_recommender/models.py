"""Catalog data types and eligibility rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """User-supplied text embedding provider.

    Implementations must return a finite numeric sequence. The library never
    downloads models and does not depend on a specific embedding backend.
    """

    def embed(self, text: str) -> Sequence[float]:
        """Return an embedding vector for ``text``."""


@dataclass(frozen=True, slots=True)
class Item:
    """A catalog record. User identifiers are not part of this contract."""

    id: str
    text: str
    active: bool
    stock: int

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or self.id == "":
            raise ValueError("item id must be a non-empty string")
        if not isinstance(self.text, str):
            raise TypeError("item text must be a string")
        if not isinstance(self.active, bool):
            raise TypeError("item active must be a bool")
        if isinstance(self.stock, bool) or not isinstance(self.stock, int):
            raise TypeError("item stock must be an integer")
        if self.stock < 0:
            raise ValueError(f"item stock must not be negative: {self.id}")

    @property
    def eligible(self) -> bool:
        """True when the item may appear in default search and recommendations."""
        return self.active and self.stock > 0


@dataclass(frozen=True, slots=True)
class Hit:
    """One ranked catalog result."""

    id: str
    score: float | None
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or self.id == "":
            raise ValueError("hit id must be a non-empty string")
        if not isinstance(self.reason, str) or self.reason == "":
            raise ValueError("hit reason must be a non-empty string")
        if self.score is not None:
            if isinstance(self.score, bool) or not isinstance(self.score, (int, float)):
                raise TypeError("hit score must be a number or None")


def validate_limit(limit: int) -> int:
    """Reject a negative result limit. ``limit=0`` is allowed."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if limit < 0:
        raise ValueError("limit must not be negative")
    return limit


class Catalog:
    """In-memory catalog with unique item IDs.

    Default selection keeps only active items with positive stock. The catalog
    stores item records only and never stores user IDs or session history.
    """

    def __init__(self, items: Iterable[Item]) -> None:
        ordered: list[Item] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, Item):
                raise TypeError("catalog entries must be Item instances")
            if item.id in seen:
                raise ValueError(f"duplicate catalog id: {item.id}")
            seen.add(item.id)
            ordered.append(item)
        self._items = tuple(ordered)
        self._by_id = {item.id: item for item in self._items}

    @property
    def items(self) -> tuple[Item, ...]:
        return self._items

    def __len__(self) -> int:
        return len(self._items)

    def get(self, item_id: str) -> Item | None:
        return self._by_id.get(item_id)

    def require(self, item_id: str) -> Item:
        item = self.get(item_id)
        if item is None:
            raise KeyError(f"unknown catalog id: {item_id}")
        return item

    def eligible_items(self) -> tuple[Item, ...]:
        """Return active items with positive stock, in catalog order."""
        return tuple(item for item in self._items if item.eligible)

    def select(self, limit: int | None = None) -> list[Item]:
        """Select eligible items. An empty catalog returns an empty list."""
        eligible = list(self.eligible_items())
        if limit is None:
            return eligible
        validate_limit(limit)
        if limit == 0:
            return []
        return eligible[:limit]
