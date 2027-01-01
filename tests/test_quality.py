"""S5 hand-computed ranking and fallback quality checks."""

from __future__ import annotations

import math
import unittest

from catalog_recommender.models import Item
from catalog_recommender.search import CatalogRecommender
from catalog_recommender.vectors import cosine_similarity


def _unit(x: float, y: float) -> tuple[float, float]:
    norm = math.sqrt(x * x + y * y)
    return (x / norm, y / norm)


class HandComputedQualityTests(unittest.TestCase):
    def test_profile_order_matches_hand_computed_cosine(self) -> None:
        viewed = _unit(1.0, 0.0)
        coat = _unit(0.8, 0.6)
        scarf = _unit(0.6, 0.8)
        mug = _unit(0.0, 1.0)
        items = [
            Item(id="viewed", text="viewed shirt", active=True, stock=1),
            Item(id="coat", text="wool coat", active=True, stock=1),
            Item(id="scarf", text="wool scarf", active=True, stock=1),
            Item(id="mug", text="ceramic mug", active=True, stock=1),
        ]
        vectors = {
            "viewed": list(viewed),
            "coat": list(coat),
            "scarf": list(scarf),
            "mug": list(mug),
        }
        engine = CatalogRecommender(items, vectors=vectors)
        hits = engine.recommend(["viewed"], limit=3, fallback_ids=["mug"])
        expected = [
            ("coat", cosine_similarity(viewed, coat)),
            ("scarf", cosine_similarity(viewed, scarf)),
            ("mug", cosine_similarity(viewed, mug)),
        ]
        expected.sort(key=lambda pair: (-pair[1], pair[0]))
        self.assertEqual([hit.id for hit in hits], [item_id for item_id, _ in expected])
        for hit, (_, score) in zip(hits, expected):
            self.assertEqual(hit.reason, "profile")
            self.assertEqual(hit.score, score)

        # Hand values for these unit vectors: coat 0.8, scarf 0.6, mug 0.0.
        self.assertAlmostEqual(expected[0][1], 0.8)
        self.assertAlmostEqual(expected[1][1], 0.6)
        self.assertAlmostEqual(expected[2][1], 0.0)

    def test_fallback_order_is_the_filtered_caller_order(self) -> None:
        items = [
            Item(id="A", text="viewed", active=True, stock=1),
            Item(id="B", text="profile", active=True, stock=1),
            Item(id="C", text="first fallback", active=True, stock=1),
            Item(id="D", text="second fallback", active=True, stock=1),
        ]
        vectors = {
            "A": [1.0, 0.0],
            "B": [0.9, 0.1],
            "C": [0.0, 0.0],
            "D": [0.0, 0.0],
        }
        engine = CatalogRecommender(items, vectors=vectors)
        hits = engine.recommend(["A"], limit=3, fallback_ids=["D", "C", "C", "A", "B"])
        # Profile yields B. Fallback keeps caller order after dropping A, B, and
        # the duplicate C, so the fill is D then C.
        self.assertEqual([hit.id for hit in hits], ["B", "D", "C"])
        self.assertEqual([hit.reason for hit in hits], ["profile", "fallback", "fallback"])
        self.assertIsNone(hits[1].score)
        self.assertIsNone(hits[2].score)


if __name__ == "__main__":
    unittest.main()
