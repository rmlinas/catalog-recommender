"""S3 search and similar-item tests."""

from __future__ import annotations

import unittest

from catalog_recommender.models import Item
from catalog_recommender.search import CatalogRecommender, UsageError
from catalog_recommender.vectors import VectorError


# Synthetic directions: shirt-like texts share a nearby axis, mugs sit on another.
SYNTHETIC_VECTORS = {
    "linen shirt": [1.0, 0.05, 0.0],
    "cotton shirt": [0.98, 0.10, 0.0],
    "wool coat": [0.70, 0.30, 0.0],
    "ceramic mug": [0.0, 0.0, 1.0],
    "clay mug": [0.02, 0.0, 0.99],
    "query shirt": [1.0, 0.0, 0.0],
}


class TableProvider:
    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table
        self.calls: list[str] = []

    def embed(self, text: str) -> list[float]:
        self.calls.append(text)
        if text not in self.table:
            raise KeyError(text)
        return list(self.table[text])


def _catalog_items() -> list[Item]:
    return [
        Item(id="linen-shirt", text="linen shirt", active=True, stock=4),
        Item(id="cotton-shirt", text="cotton shirt", active=True, stock=2),
        Item(id="wool-coat", text="wool coat", active=True, stock=1),
        Item(id="ceramic-mug", text="ceramic mug", active=True, stock=6),
        Item(id="clay-mug", text="clay mug", active=True, stock=3),
        Item(id="sold-out-shirt", text="linen shirt", active=True, stock=0),
        Item(id="hidden-shirt", text="cotton shirt", active=False, stock=8),
    ]


def _item_vectors() -> dict[str, list[float]]:
    return {
        "linen-shirt": SYNTHETIC_VECTORS["linen shirt"],
        "cotton-shirt": SYNTHETIC_VECTORS["cotton shirt"],
        "wool-coat": SYNTHETIC_VECTORS["wool coat"],
        "ceramic-mug": SYNTHETIC_VECTORS["ceramic mug"],
        "clay-mug": SYNTHETIC_VECTORS["clay mug"],
        "sold-out-shirt": SYNTHETIC_VECTORS["linen shirt"],
        "hidden-shirt": SYNTHETIC_VECTORS["cotton shirt"],
    }


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = TableProvider(SYNTHETIC_VECTORS)
        self.engine = CatalogRecommender(
            _catalog_items(),
            vectors=_item_vectors(),
            provider=self.provider,
        )

    def test_search_ranks_nearby_shirt_directions_first(self) -> None:
        hits = self.engine.search("query shirt", limit=3)
        self.assertEqual([hit.id for hit in hits], ["linen-shirt", "cotton-shirt", "wool-coat"])
        self.assertGreater(hits[0].score or 0.0, hits[1].score or 0.0)
        self.assertGreater(hits[1].score or 0.0, hits[2].score or 0.0)
        self.assertTrue(all(hit.reason == "search" for hit in hits))

    def test_search_without_provider_raises_usage_error(self) -> None:
        engine = CatalogRecommender(_catalog_items(), vectors=_item_vectors())
        with self.assertRaises(UsageError) as raised:
            engine.search("query shirt", limit=3)
        self.assertIn("EmbeddingProvider", str(raised.exception))

    def test_search_vector_uses_unrounded_scores(self) -> None:
        hits = self.engine.search_vector([1.0, 0.0, 0.0], limit=2)
        linen = hits[0]
        expected = self.engine.score_against([1.0, 0.0, 0.0], SYNTHETIC_VECTORS["linen shirt"])
        self.assertEqual(linen.id, "linen-shirt")
        self.assertEqual(linen.score, expected)
        self.assertNotEqual(linen.score, round(expected, 2))

    def test_equal_scores_keep_stable_id_order(self) -> None:
        items = [
            Item(id="mug-b", text="ceramic mug", active=True, stock=1),
            Item(id="mug-a", text="ceramic mug", active=True, stock=1),
            Item(id="mug-c", text="ceramic mug", active=True, stock=1),
        ]
        vectors = {
            "mug-b": [0.0, 1.0],
            "mug-a": [0.0, 1.0],
            "mug-c": [0.0, 1.0],
        }
        engine = CatalogRecommender(items, vectors=vectors)
        hits = engine.search_vector([0.0, 1.0], limit=3)
        self.assertEqual([hit.id for hit in hits], ["mug-a", "mug-b", "mug-c"])
        self.assertEqual(hits[0].score, hits[1].score)
        self.assertEqual(hits[1].score, hits[2].score)

    def test_inactive_and_sold_out_items_are_excluded(self) -> None:
        hits = self.engine.search("query shirt", limit=10)
        ids = [hit.id for hit in hits]
        self.assertNotIn("sold-out-shirt", ids)
        self.assertNotIn("hidden-shirt", ids)

    def test_empty_search_does_not_call_provider(self) -> None:
        self.provider.calls.clear()
        self.assertEqual(self.engine.search("", limit=5), [])
        self.assertEqual(self.provider.calls, [])

    def test_empty_catalog_returns_empty_search(self) -> None:
        engine = CatalogRecommender([], provider=self.provider)
        self.assertEqual(engine.search("query shirt", limit=3), [])
        self.assertEqual(engine.search_vector([1.0, 0.0], limit=3), [])

    def test_limit_zero_returns_empty_list(self) -> None:
        self.assertEqual(self.engine.search("query shirt", limit=0), [])
        self.assertEqual(self.engine.search_vector([1.0, 0.0, 0.0], limit=0), [])
        self.assertEqual(self.engine.similar("linen-shirt", limit=0), [])

    def test_negative_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.search("query shirt", limit=-1)
        with self.assertRaises(ValueError):
            self.engine.search_vector([1.0, 0.0, 0.0], limit=-2)
        with self.assertRaises(ValueError):
            self.engine.similar("linen-shirt", limit=-1)

    def test_similar_does_not_return_the_item_itself(self) -> None:
        hits = self.engine.similar("linen-shirt", limit=3)
        ids = [hit.id for hit in hits]
        self.assertNotIn("linen-shirt", ids)
        self.assertEqual(ids[0], "cotton-shirt")
        self.assertTrue(all(hit.reason == "similar" for hit in hits))

    def test_search_vector_rejects_bad_query_vectors(self) -> None:
        with self.assertRaises(VectorError):
            self.engine.search_vector([1.0, 0.0], limit=2)
        with self.assertRaises(VectorError):
            self.engine.search_vector([], limit=2)
        with self.assertRaises(VectorError):
            self.engine.search_vector([0.0, 0.0, 0.0], limit=2)

    def test_repeated_search_does_not_reembed_catalog(self) -> None:
        provider = TableProvider(SYNTHETIC_VECTORS)
        engine = CatalogRecommender(_catalog_items(), provider=provider)
        catalog_calls = list(provider.calls)
        engine.search("query shirt", limit=2)
        engine.search("query shirt", limit=2)
        self.assertEqual(provider.calls[: len(catalog_calls)], catalog_calls)
        self.assertEqual(provider.calls[len(catalog_calls) :], ["query shirt", "query shirt"])
        self.assertEqual(engine.index.catalog_embed_count, len(_catalog_items()))


if __name__ == "__main__":
    unittest.main()
