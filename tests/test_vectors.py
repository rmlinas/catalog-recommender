"""S2 vector index tests."""

from __future__ import annotations

import math
import unittest

from catalog_recommender.models import Catalog, Item
from catalog_recommender.vectors import (
    VectorError,
    VectorIndex,
    cosine_similarity,
    normalize_unit,
    validate_vector,
)


def _item(item_id: str, text: str | None = None) -> Item:
    return Item(id=item_id, text=text or item_id, active=True, stock=1)


class CosineSimilarityTests(unittest.TestCase):
    def test_same_direction_is_one(self) -> None:
        self.assertEqual(cosine_similarity([2.0, 0.0], [5.0, 0.0]), 1.0)

    def test_orthogonal_is_zero(self) -> None:
        self.assertEqual(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0)

    def test_opposite_is_minus_one(self) -> None:
        self.assertEqual(cosine_similarity([1.0, 0.0], [-4.0, 0.0]), -1.0)

    def test_extreme_finite_vectors_preserve_direction(self) -> None:
        for magnitude in (1.7e308, 5e-324):
            with self.subTest(magnitude=magnitude):
                unit = normalize_unit([magnitude, magnitude])
                self.assertIsNotNone(unit)
                self.assertAlmostEqual(math.hypot(*unit), 1.0)
                self.assertAlmostEqual(cosine_similarity([magnitude, magnitude], [1.0, 1.0]), 1.0)
                self.assertAlmostEqual(cosine_similarity([magnitude, magnitude], [1.0, -1.0]), 0.0)

    def test_out_of_range_integer_and_binary_vector_are_rejected(self) -> None:
        for vector in ([10**1000], bytearray([1, 2])):
            with self.subTest(vector_type=type(vector)), self.assertRaises(VectorError):
                validate_vector(vector)

    def test_mismatched_dimensions_are_rejected(self) -> None:
        with self.assertRaises(VectorError):
            cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])

    def test_nan_is_rejected(self) -> None:
        with self.assertRaises(VectorError):
            cosine_similarity([1.0, math.nan], [1.0, 0.0])

    def test_infinity_is_rejected(self) -> None:
        with self.assertRaises(VectorError):
            cosine_similarity([1.0, math.inf], [1.0, 0.0])
        with self.assertRaises(VectorError):
            validate_vector([1.0, -math.inf])

    def test_empty_vectors_are_rejected(self) -> None:
        with self.assertRaises(VectorError):
            cosine_similarity([], [])
        with self.assertRaises(VectorError):
            validate_vector([])


class IndexBuildTests(unittest.TestCase):
    def test_precomputed_vectors_are_normalized(self) -> None:
        catalog = Catalog([_item("alpha")])
        index = VectorIndex(catalog, vectors={"alpha": [3.0, 4.0]})
        stored = index.require("alpha")
        self.assertAlmostEqual(stored[0], 0.6)
        self.assertAlmostEqual(stored[1], 0.8)
        self.assertAlmostEqual(math.sqrt(stored[0] ** 2 + stored[1] ** 2), 1.0)

    def test_provider_vectors_are_accepted(self) -> None:
        class Provider:
            def embed(self, text: str) -> list[float]:
                return [0.0, 2.0]

        catalog = Catalog([_item("beta", "blue mug")])
        index = VectorIndex(catalog, provider=Provider())
        stored = index.require("beta")
        self.assertEqual(stored, (0.0, 1.0))
        self.assertEqual(index.catalog_embed_count, 1)

    def test_zero_vector_is_skipped_with_status(self) -> None:
        catalog = Catalog([_item("zero"), _item("live")])
        index = VectorIndex(
            catalog,
            vectors={"zero": [0.0, 0.0], "live": [1.0, 0.0]},
        )
        self.assertFalse(index.has_vector("zero"))
        self.assertTrue(index.has_vector("live"))
        self.assertEqual(len(index.skipped), 1)
        self.assertEqual(index.skipped[0].item_id, "zero")
        self.assertEqual(index.skipped[0].status, "zero_vector")
        with self.assertRaises(VectorError) as raised:
            index.require("zero")
        self.assertIn("zero_vector", str(raised.exception))

    def test_index_rejects_mismatched_dimensions(self) -> None:
        catalog = Catalog([_item("a"), _item("b")])
        with self.assertRaises(VectorError):
            VectorIndex(catalog, vectors={"a": [1.0, 0.0], "b": [1.0, 0.0, 0.0]})

    def test_index_rejects_nan_and_infinity(self) -> None:
        catalog = Catalog([_item("a")])
        with self.assertRaises(VectorError):
            VectorIndex(catalog, vectors={"a": [1.0, math.nan]})
        with self.assertRaises(VectorError):
            VectorIndex(catalog, vectors={"a": [math.inf, 0.0]})

    def test_index_rejects_empty_vectors(self) -> None:
        catalog = Catalog([_item("a")])
        with self.assertRaises(VectorError):
            VectorIndex(catalog, vectors={"a": []})

    def test_repeated_query_does_not_recompute_catalog_vectors(self) -> None:
        class CountingProvider:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def embed(self, text: str) -> list[float]:
                self.calls.append(text)
                return [1.0, 0.0] if "shirt" in text else [0.0, 1.0]

        provider = CountingProvider()
        catalog = Catalog([_item("shirt", "linen shirt"), _item("mug", "ceramic mug")])
        index = VectorIndex(catalog, provider=provider)
        self.assertEqual(provider.calls, ["linen shirt", "ceramic mug"])
        first = index.require("shirt")
        second = index.require("shirt")
        third = cosine_similarity(first, index.require("mug"))
        self.assertEqual(first, second)
        self.assertEqual(third, 0.0)
        self.assertEqual(provider.calls, ["linen shirt", "ceramic mug"])
        self.assertEqual(index.catalog_embed_count, 2)

    def test_normalize_unit_skips_zero_without_raising(self) -> None:
        self.assertIsNone(normalize_unit([0.0, 0.0, 0.0]))

    def test_empty_catalog_builds_without_vectors(self) -> None:
        index = VectorIndex(Catalog([]))
        self.assertIsNone(index.dimensions)
        self.assertEqual(index.skipped, ())


if __name__ == "__main__":
    unittest.main()
