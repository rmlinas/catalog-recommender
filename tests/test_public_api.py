"""S6 public API export checks."""

from __future__ import annotations

import unittest

import catalog_recommender


class PublicApiTests(unittest.TestCase):
    def test_public_names_are_exported(self) -> None:
        expected = {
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
        }
        self.assertEqual(set(catalog_recommender.__all__), expected)
        for name in expected:
            self.assertTrue(hasattr(catalog_recommender, name), name)


if __name__ == "__main__":
    unittest.main()
