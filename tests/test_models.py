"""S1 catalog contract tests."""

from __future__ import annotations

import sys
import unittest

from catalog_recommender.models import Catalog, EmbeddingProvider, Hit, Item, validate_limit


class ItemContractTests(unittest.TestCase):
    def test_item_fields(self) -> None:
        item = Item(id="linen-shirt", text="linen shirt", active=True, stock=3)
        self.assertEqual(item.id, "linen-shirt")
        self.assertEqual(item.text, "linen shirt")
        self.assertTrue(item.active)
        self.assertEqual(item.stock, 3)
        self.assertTrue(item.eligible)

    def test_negative_stock_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Item(id="bad-stock", text="bad", active=True, stock=-1)

    def test_zero_stock_is_allowed_but_not_eligible(self) -> None:
        item = Item(id="sold-out", text="sold out", active=True, stock=0)
        self.assertFalse(item.eligible)

    def test_inactive_item_is_not_eligible(self) -> None:
        item = Item(id="hidden", text="hidden", active=False, stock=4)
        self.assertFalse(item.eligible)

    def test_hit_fields(self) -> None:
        hit = Hit(id="linen-shirt", score=0.91, reason="search")
        self.assertEqual(hit.id, "linen-shirt")
        self.assertEqual(hit.score, 0.91)
        self.assertEqual(hit.reason, "search")
        fallback = Hit(id="ceramic-mug", score=None, reason="fallback")
        self.assertIsNone(fallback.score)


class CatalogContractTests(unittest.TestCase):
    def test_empty_catalog_returns_empty_result(self) -> None:
        catalog = Catalog([])
        self.assertEqual(catalog.select(), [])
        self.assertEqual(catalog.eligible_items(), ())
        self.assertEqual(len(catalog), 0)

    def test_duplicate_ids_are_rejected(self) -> None:
        items = [
            Item(id="same", text="first", active=True, stock=1),
            Item(id="same", text="second", active=True, stock=2),
        ]
        with self.assertRaises(ValueError):
            Catalog(items)

    def test_default_selection_keeps_active_positive_stock(self) -> None:
        catalog = Catalog(
            [
                Item(id="keep", text="keep", active=True, stock=2),
                Item(id="inactive", text="inactive", active=False, stock=5),
                Item(id="sold-out", text="sold out", active=True, stock=0),
            ]
        )
        self.assertEqual([item.id for item in catalog.select()], ["keep"])

    def test_limit_zero_returns_empty_list(self) -> None:
        catalog = Catalog([Item(id="keep", text="keep", active=True, stock=1)])
        self.assertEqual(catalog.select(limit=0), [])

    def test_negative_limit_is_rejected(self) -> None:
        catalog = Catalog([Item(id="keep", text="keep", active=True, stock=1)])
        with self.assertRaises(ValueError):
            catalog.select(limit=-1)
        with self.assertRaises(ValueError):
            validate_limit(-3)

    def test_catalog_does_not_store_user_ids(self) -> None:
        catalog = Catalog([Item(id="keep", text="keep", active=True, stock=1)])
        self.assertFalse(hasattr(catalog, "user_id"))
        self.assertFalse(hasattr(catalog, "user_ids"))
        self.assertNotIn("user_id", Item.__dataclass_fields__)
        self.assertNotIn("user_id", Hit.__dataclass_fields__)


class ProviderAndImportTests(unittest.TestCase):
    def test_embedding_provider_protocol(self) -> None:
        class TableProvider:
            def embed(self, text: str) -> list[float]:
                return [1.0, 0.0]

        provider = TableProvider()
        self.assertIsInstance(provider, EmbeddingProvider)
        self.assertEqual(provider.embed("shirt"), [1.0, 0.0])

    def test_library_imports_without_web_orm_or_model_libraries(self) -> None:
        import catalog_recommender  # noqa: F401

        forbidden = (
            "fastapi",
            "starlette",
            "sqlalchemy",
            "django",
            "flask",
            "numpy",
            "torch",
            "tensorflow",
            "sentence_transformers",
            "openai",
            "sklearn",
        )
        loaded = [name for name in forbidden if name in sys.modules]
        self.assertEqual(loaded, [])
        self.assertTrue(hasattr(catalog_recommender, "Item"))
        self.assertTrue(hasattr(catalog_recommender, "Hit"))
        self.assertTrue(hasattr(catalog_recommender, "EmbeddingProvider"))


if __name__ == "__main__":
    unittest.main()
