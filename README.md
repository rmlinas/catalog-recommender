# catalog-recommender

In-memory catalog search and session recommendations from vectors you supply.

The library ranks items with **cosine similarity**. It does not run a store
server, SQL database, HTTP API, account system, or model download. Semantic
quality depends entirely on the vectors or `EmbeddingProvider` you pass in.
The synthetic vectors in the examples and tests exist only to check ranking
logic.

## Screenshot

![Catalog Recommender demo ranking synthetic shirts, a coat and mugs](docs/screenshots/catalog-recommender.png)

Captured from `python examples/demo.py`.

## Similarity

Catalog vectors are normalized to unit length, then compared with cosine
similarity. A higher score means a closer direction: the same direction
scores `1`, orthogonal vectors score `0`, and opposite directions score `-1`.

L2 distance ranks by Euclidean length and prefers smaller values. After
unit-length normalization, smaller L2 and larger cosine produce the same
order, but the numeric scores differ. This library reports cosine scores and
does not convert them to distances.

## Requirements

- Python 3.11+
- Standard library only at runtime

## Install

```sh
python -m pip install .
```

## Quick start

```python
from catalog_recommender import CatalogRecommender, Item

items = [
    Item(id="linen-shirt", text="linen shirt", active=True, stock=4),
    Item(id="cotton-shirt", text="cotton shirt", active=True, stock=2),
    Item(id="ceramic-mug", text="ceramic mug", active=True, stock=6),
]
vectors = {
    "linen-shirt": [1.0, 0.05, 0.0],
    "cotton-shirt": [0.98, 0.10, 0.0],
    "ceramic-mug": [0.0, 0.0, 1.0],
}
engine = CatalogRecommender(items, vectors=vectors)

print(engine.search_vector([1.0, 0.0, 0.0], limit=2))
print(engine.similar("linen-shirt", limit=2))
print(engine.recommend(["linen-shirt"], limit=2, fallback_ids=["ceramic-mug"]))
print(engine.recommend([], limit=2, fallback_ids=["ceramic-mug", "cotton-shirt"]))
```

`search(text, limit)` needs an `EmbeddingProvider`. If you only have
precomputed vectors, call `search_vector(vector, limit)`.

## Behaviour

- Catalog IDs must be unique. Negative stock is rejected.
- Default ranking keeps active items with positive stock.
- Empty catalogs return an empty result. `limit=0` returns an empty list.
  A negative limit is rejected.
- Index build checks dimensions and finite numbers, then stores unit-length
  vectors. A zero vector is skipped with status `zero_vector`.
- Hits are sorted by unrounded cosine score descending, then ID ascending.
- `similar(item_id, limit)` never returns the source item.
- `recommend(recent_ids, limit, fallback_ids)` treats IDs as newest first,
  averages up to 20 newest unique eligible vectors, and drops every viewed ID.
- Empty history, or a zero average, uses the fallback list.
- Fallback fill drops seen, inactive, sold-out, unknown, and duplicate IDs
  before applying the limit. Profile hits use `reason="profile"`. Fallback
  hits use `reason="fallback"` and `score=None`.
- The library does not store user IDs or share history between calls.

## Demo

After install, from this directory:

```sh
python examples/demo.py
```

The demo runs offline and needs no API keys.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests use synthetic vectors and do not download a model.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for authorship notices of
the public sources consulted while designing this package.
