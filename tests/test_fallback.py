"""S5 fallback fill tests."""

from __future__ import annotations

import unittest

from catalog_recommender.models import Item
from catalog_recommender.recommend import filter_fallback_ids
from catalog_recommender.search import CatalogRecommender


def _engine() -> CatalogRecommender:
    items = [
        Item(id="A", text="viewed shirt", active=True, stock=2),
        Item(id="B", text="profile shirt", active=True, stock=2),
        Item(id="C", text="fallback coat", active=True, stock=2),
        Item(id="D", text="fallback mug", active=True, stock=2),
        Item(id="inactive", text="hidden", active=False, stock=4),
        Item(id="sold-out", text="gone", active=True, stock=0),
    ]
    # C and D are eligible catalog rows without searchable vectors, so they
    # can enter results only through the fallback list.
    vectors = {
        "A": [1.0, 0.0],
        "B": [0.95, 0.05],
        "C": [0.0, 0.0],
        "D": [0.0, 0.0],
        "inactive": [0.2, 0.8],
        "sold-out": [0.1, 0.9],
    }
    return CatalogRecommender(items, vectors=vectors)


class FallbackFillTests(unittest.TestCase):
    def test_seen_and_already_recommended_then_fallback_fill(self) -> None:
        engine = _engine()
        hits = engine.recommend(["A"], limit=3, fallback_ids=["A", "B", "C", "C", "D"])
        self.assertEqual([hit.id for hit in hits], ["B", "C", "D"])
        self.assertEqual(hits[0].reason, "profile")
        self.assertIsNotNone(hits[0].score)
        self.assertEqual(hits[1].reason, "fallback")
        self.assertEqual(hits[2].reason, "fallback")
        self.assertIsNone(hits[1].score)
        self.assertIsNone(hits[2].score)

    def test_only_one_eligible_fallback_returns_shorter_list(self) -> None:
        items = [
            Item(id="A", text="viewed", active=True, stock=1),
            Item(id="B", text="inactive profile", active=False, stock=1),
            Item(id="C", text="only eligible", active=True, stock=1),
            Item(id="D", text="sold out", active=True, stock=0),
        ]
        vectors = {
            "A": [1.0, 0.0],
            "B": [0.9, 0.1],
            "C": [0.0, 0.0],
            "D": [0.0, 1.0],
        }
        engine = CatalogRecommender(items, vectors=vectors)
        hits = engine.recommend(["A"], limit=3, fallback_ids=["A", "B", "C", "C", "D"])
        self.assertEqual([hit.id for hit in hits], ["C"])
        self.assertEqual(hits[0].reason, "fallback")
        self.assertIsNone(hits[0].score)

    def test_limit_applied_before_filter_would_be_wrong(self) -> None:
        engine = _engine()
        fallback_ids = ["missing", "inactive", "sold-out", "C", "D"]
        early = fallback_ids[:2]
        self.assertEqual(early, ["missing", "inactive"])
        filtered = filter_fallback_ids(engine, fallback_ids, exclude_ids=set())
        self.assertEqual(filtered, ["C", "D"])
        hits = engine.recommend([], limit=2, fallback_ids=fallback_ids)
        self.assertEqual([hit.id for hit in hits], ["C", "D"])
        self.assertNotEqual([hit.id for hit in hits], early)

    def test_fallback_drops_unknown_duplicate_and_seen_before_limit(self) -> None:
        engine = _engine()
        filtered = filter_fallback_ids(
            engine,
            ["A", "missing", "B", "B", "inactive", "sold-out", "C", "D"],
            exclude_ids={"A"},
        )
        self.assertEqual(filtered, ["B", "C", "D"])


if __name__ == "__main__":
    unittest.main()
