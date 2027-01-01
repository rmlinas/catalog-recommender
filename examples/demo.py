"""Offline demo of search, similar items, session recommendation, and fallback.

Synthetic vectors are for logic checks only. Semantic quality depends on the
vectors or embedding provider you supply. This demo needs no network or keys.
"""

from __future__ import annotations

from catalog_recommender import CatalogRecommender, Item


# Nearby directions for shirt-like texts; mugs sit on another axis.
TABLE = {
    "linen shirt": [1.0, 0.05, 0.0],
    "cotton shirt": [0.98, 0.10, 0.0],
    "wool coat": [0.70, 0.30, 0.0],
    "ceramic mug": [0.0, 0.0, 1.0],
    "clay mug": [0.02, 0.0, 0.99],
    "shirt": [1.0, 0.0, 0.0],
}


class TableProvider:
    def embed(self, text: str) -> list[float]:
        if text not in TABLE:
            raise KeyError(f"no synthetic vector for {text!r}")
        return list(TABLE[text])


def _print_hits(title: str, hits: list) -> None:
    print(title)
    if not hits:
        print("  (empty)")
        return
    for hit in hits:
        score = "None" if hit.score is None else f"{hit.score:.6f}"
        print(f"  {hit.id}  score={score}  reason={hit.reason}")


def main() -> None:
    items = [
        Item(id="linen-shirt", text="linen shirt", active=True, stock=4),
        Item(id="cotton-shirt", text="cotton shirt", active=True, stock=2),
        Item(id="wool-coat", text="wool coat", active=True, stock=1),
        Item(id="ceramic-mug", text="ceramic mug", active=True, stock=6),
        Item(id="clay-mug", text="clay mug", active=True, stock=3),
        Item(id="sold-out-shirt", text="linen shirt", active=True, stock=0),
        Item(id="hidden-shirt", text="cotton shirt", active=False, stock=8),
    ]
    vectors = {item.id: TABLE[item.text] for item in items}
    engine = CatalogRecommender(items, vectors=vectors, provider=TableProvider())

    print("Synthetic vectors check ranking logic only.")
    print("Semantic quality depends on the vectors you supply.\n")

    _print_hits("search('shirt'):", engine.search("shirt", limit=3))
    print()
    _print_hits("similar('linen-shirt'):", engine.similar("linen-shirt", limit=3))
    print()
    _print_hits(
        "session recommend after viewing linen-shirt:",
        engine.recommend(["linen-shirt"], limit=3, fallback_ids=["ceramic-mug", "clay-mug"]),
    )
    print()
    _print_hits(
        "fallback recommend with empty history:",
        engine.recommend([], limit=3, fallback_ids=["ceramic-mug", "sold-out-shirt", "clay-mug"]),
    )


if __name__ == "__main__":
    main()
