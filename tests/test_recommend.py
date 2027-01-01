"""S4 session recommendation tests."""

from __future__ import annotations

import unittest

from catalog_recommender.models import Item
from catalog_recommender.recommend import HISTORY_WINDOW, average_and_normalize
from catalog_recommender.search import CatalogRecommender


def _engine() -> CatalogRecommender:
    items = [
        Item(id="shirt-a", text="linen shirt", active=True, stock=2),
        Item(id="shirt-b", text="cotton shirt", active=True, stock=2),
        Item(id="coat", text="wool coat", active=True, stock=2),
        Item(id="mug", text="ceramic mug", active=True, stock=2),
        Item(id="inactive-shirt", text="hidden shirt", active=False, stock=2),
        Item(id="sold-out-shirt", text="gone shirt", active=True, stock=0),
    ]
    vectors = {
        "shirt-a": [1.0, 0.0],
        "shirt-b": [0.9, 0.1],
        "coat": [0.6, 0.4],
        "mug": [0.0, 1.0],
        "inactive-shirt": [1.0, 0.0],
        "sold-out-shirt": [1.0, 0.0],
    }
    return CatalogRecommender(items, vectors=vectors)


class RecommendTests(unittest.TestCase):
    def test_profile_uses_recent_eligible_vectors(self) -> None:
        engine = _engine()
        hits = engine.recommend(["shirt-a"], limit=2, fallback_ids=["mug"])
        self.assertEqual(hits[0].id, "shirt-b")
        self.assertEqual(hits[0].reason, "profile")
        self.assertNotIn("shirt-a", [hit.id for hit in hits])

    def test_identical_views_do_not_get_double_weight(self) -> None:
        engine = _engine()
        once = engine.recommend(["shirt-a", "mug"], limit=3, fallback_ids=[])
        twice = engine.recommend(["shirt-a", "shirt-a", "mug"], limit=3, fallback_ids=[])
        self.assertEqual([hit.id for hit in once], [hit.id for hit in twice])
        self.assertEqual([hit.score for hit in once], [hit.score for hit in twice])

        only_shirt = average_and_normalize([(1.0, 0.0), (1.0, 0.0)])
        mixed_once = average_and_normalize([(1.0, 0.0), (0.0, 1.0)])
        mixed_twice_if_weighted = average_and_normalize([(1.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
        self.assertEqual(only_shirt, (1.0, 0.0))
        self.assertNotEqual(mixed_once, mixed_twice_if_weighted)
        profile_twice = engine.recommend(["shirt-a", "shirt-a", "mug"], limit=1, fallback_ids=[])
        profile_once = engine.recommend(["shirt-a", "mug"], limit=1, fallback_ids=[])
        self.assertEqual(profile_twice[0].id, profile_once[0].id)
        self.assertEqual(profile_twice[0].score, profile_once[0].score)

    def test_empty_history_returns_fallback(self) -> None:
        engine = _engine()
        hits = engine.recommend([], limit=2, fallback_ids=["mug", "coat"])
        self.assertEqual([hit.id for hit in hits], ["mug", "coat"])
        self.assertTrue(all(hit.reason == "fallback" for hit in hits))

    def test_opposite_vectors_do_not_divide_by_zero(self) -> None:
        items = [
            Item(id="east", text="east", active=True, stock=1),
            Item(id="west", text="west", active=True, stock=1),
            Item(id="north", text="north", active=True, stock=1),
        ]
        vectors = {
            "east": [1.0, 0.0],
            "west": [-1.0, 0.0],
            "north": [0.0, 1.0],
        }
        engine = CatalogRecommender(items, vectors=vectors)
        hits = engine.recommend(["east", "west"], limit=2, fallback_ids=["north", "east"])
        self.assertEqual([hit.id for hit in hits], ["north"])
        self.assertEqual(hits[0].reason, "fallback")
        self.assertIsNone(average_and_normalize([(1.0, 0.0), (-1.0, 0.0)]))

    def test_separate_calls_do_not_share_history(self) -> None:
        engine = _engine()
        first = engine.recommend(["shirt-a"], limit=2, fallback_ids=["mug"])
        second = engine.recommend(["mug"], limit=2, fallback_ids=["coat"])
        third = engine.recommend(["shirt-a"], limit=2, fallback_ids=["mug"])
        self.assertEqual([hit.id for hit in first], [hit.id for hit in third])
        self.assertNotEqual([hit.id for hit in first], [hit.id for hit in second])
        self.assertFalse(hasattr(engine, "history"))
        self.assertFalse(hasattr(engine, "user_id"))

    def test_viewed_ids_outside_latest_twenty_are_dropped(self) -> None:
        items = [
            Item(id=f"item-{index:02d}", text=f"item {index}", active=True, stock=1)
            for index in range(HISTORY_WINDOW + 1)
        ]
        items.append(Item(id="unseen", text="unseen item", active=True, stock=1))
        vectors = {item.id: [1.0, 0.01 * index] for index, item in enumerate(items)}
        engine = CatalogRecommender(items, vectors=vectors)
        viewed_items = items[: HISTORY_WINDOW + 1]
        newest_first = [item.id for item in reversed(viewed_items)]
        self.assertEqual(len(newest_first), HISTORY_WINDOW + 1)
        self.assertEqual(newest_first[-1], "item-00")
        hits = engine.recommend(newest_first, limit=5, fallback_ids=["item-00", "unseen"])
        result_ids = [hit.id for hit in hits]
        self.assertEqual(result_ids, ["unseen"])
        for viewed in newest_first:
            self.assertNotIn(viewed, result_ids)

    def test_ineligible_history_is_skipped_for_the_average(self) -> None:
        engine = _engine()
        hits = engine.recommend(
            ["inactive-shirt", "sold-out-shirt", "shirt-a"],
            limit=1,
            fallback_ids=["mug"],
        )
        self.assertEqual(hits[0].id, "shirt-b")
        self.assertNotIn("inactive-shirt", [hit.id for hit in hits])
        self.assertNotIn("sold-out-shirt", [hit.id for hit in hits])

    def test_average_uses_at_most_twenty_newest_unique_vectors(self) -> None:
        items = [
            Item(id=f"view-{index:02d}", text=f"view {index}", active=True, stock=1)
            for index in range(HISTORY_WINDOW)
        ]
        items.extend(
            [
                Item(id="old-opposite", text="old opposite", active=True, stock=1),
                Item(id="candidate", text="candidate", active=True, stock=1),
            ]
        )
        vectors = {f"view-{index:02d}": [1.0, 0.0] for index in range(HISTORY_WINDOW)}
        vectors["old-opposite"] = [-1.0, 0.0]
        vectors["candidate"] = [0.8, 0.2]
        engine = CatalogRecommender(items, vectors=vectors)
        newest_first = [f"view-{index:02d}" for index in reversed(range(HISTORY_WINDOW))]
        newest_first.append("old-opposite")
        twenty_only = engine.recommend(newest_first[:HISTORY_WINDOW], limit=1, fallback_ids=[])
        with_older = engine.recommend(newest_first, limit=1, fallback_ids=[])
        self.assertEqual(twenty_only[0].id, "candidate")
        self.assertEqual(with_older[0].id, "candidate")
        self.assertEqual(twenty_only[0].score, with_older[0].score)

    def test_limit_zero_returns_empty_recommendations(self) -> None:
        engine = _engine()
        self.assertEqual(engine.recommend(["shirt-a"], limit=0, fallback_ids=["mug"]), [])

    def test_negative_recommend_limit_is_rejected(self) -> None:
        engine = _engine()
        with self.assertRaises(ValueError):
            engine.recommend(["shirt-a"], limit=-1, fallback_ids=["mug"])


if __name__ == "__main__":
    unittest.main()
