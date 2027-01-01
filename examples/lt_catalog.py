"""Optional Lithuanian synthetic catalog. Logic check only, not a product list."""

from __future__ import annotations

from catalog_recommender import CatalogRecommender, Item

ITEMS = [
    Item(id="lininiai-marškiniai", text="lininiai marškiniai", active=True, stock=3),
    Item(id="medvilniniai-marškiniai", text="medvilniniai marškiniai", active=True, stock=2),
    Item(id="keramikinis-puodelis", text="keramikinis puodelis", active=True, stock=5),
]
VECTORS = {
    "lininiai-marškiniai": [1.0, 0.04, 0.0],
    "medvilniniai-marškiniai": [0.97, 0.08, 0.0],
    "keramikinis-puodelis": [0.0, 0.0, 1.0],
}


def main() -> None:
    engine = CatalogRecommender(ITEMS, vectors=VECTORS)
    hits = engine.search_vector([1.0, 0.0, 0.0], limit=2)
    print("Lithuanian synthetic catalog (logic check only):")
    for hit in hits:
        print(f"  {hit.id}  score={hit.score:.6f}")


if __name__ == "__main__":
    main()
