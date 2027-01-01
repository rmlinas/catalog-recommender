"""In-memory catalog search and session recommendations.

Semantic quality depends on the vectors or embedding provider you supply.
This package does not download models, open network connections, or store
user IDs.
"""

from .models import Catalog, EmbeddingProvider, Hit, Item, validate_limit
from .recommend import HISTORY_WINDOW, recommend
from .search import CatalogRecommender, UsageError
from .vectors import (
    SkipStatus,
    VectorError,
    VectorIndex,
    cosine_similarity,
    normalize_unit,
)

__all__ = [
    "HISTORY_WINDOW",
    "Catalog",
    "CatalogRecommender",
    "EmbeddingProvider",
    "Hit",
    "Item",
    "SkipStatus",
    "UsageError",
    "VectorError",
    "VectorIndex",
    "cosine_similarity",
    "normalize_unit",
    "recommend",
    "validate_limit",
]
