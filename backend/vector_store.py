"""Step 4 — local (file-based) Qdrant index. No Docker.

Note: a file-based Qdrant client holds an exclusive lock on its directory, so
only one process can have the index open at a time. Stop the API before running
the notebooks against the same path (the notebooks use their own paths).

Run: python -m vector_store   (embeds + indexes chunks.jsonl)
"""
import atexit
import time

from qdrant_client import QdrantClient, models

import config
from chunking import load_chunks
from embeddings import embed_query, embed_texts, estimate_cost

# One client per index directory — the notebooks open several side by side.
_clients: dict[str, QdrantClient] = {}


def client(path=None) -> QdrantClient:
    key = str(path or config.QDRANT_PATH)
    if key not in _clients:
        _clients[key] = QdrantClient(path=key)
    return _clients[key]


def close(path=None) -> None:
    """Close one index (or all of them). A file-based Qdrant holds an exclusive
    lock on its directory, so release it before another process opens it."""
    keys = [str(path)] if path else list(_clients)
    for k in keys:
        c = _clients.pop(k, None)
        if c is not None:
            c.close()


# qdrant-client's __del__ runs during interpreter teardown and raises there
atexit.register(close)


def upsert_chunks(chunks: list[dict], vectors: list[list[float]], collection=None, path=None):
    """(Re)create the collection and upsert every chunk with its vector."""
    coll = collection or config.COLLECTION
    c = client(path)
    c.recreate_collection(
        collection_name=coll,
        vectors_config=models.VectorParams(
            size=len(vectors[0]), distance=models.Distance.COSINE
        ),
    )
    c.upsert(
        collection_name=coll,
        points=[
            models.PointStruct(id=i, vector=vec, payload=chunk)
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ],
    )
    return c.count(collection_name=coll).count


def search(query_vector: list[float], top_n: int | None = None, collection=None, path=None):
    """Cosine search. Returns [{id, source, cluster, text, score}, ...] best first."""
    hits = client(path).query_points(
        collection_name=collection or config.COLLECTION,
        query=query_vector,
        limit=top_n or config.TOP_N,
        with_payload=True,
    ).points
    return [{**h.payload, "score": h.score} for h in hits]


def search_text(query: str, top_n: int | None = None, **kw):
    """Convenience: embed the query then search."""
    return search(embed_query(query), top_n, **kw)


def index_all(chunks_path=None, collection=None, path=None, verbose: bool = True) -> int:
    """Full ingestion: load chunks.jsonl → embed (cached) → upsert."""
    chunks = load_chunks(chunks_path)
    texts = [c["text"] for c in chunks]
    if verbose:
        print(f"{len(chunks)} chunks; worst-case embedding cost ${estimate_cost(texts):.4f}")
    t0 = time.time()
    vectors = embed_texts(texts, verbose=verbose)
    n = upsert_chunks(chunks, vectors, collection, path)
    if verbose:
        print(f"\nindexed {n} points in {time.time() - t0:.1f}s → {path or config.QDRANT_PATH}")
    return n


if __name__ == "__main__":
    index_all()
    for q in ["What converts T4 into T3?", "How does the Bohr effect work?"]:
        print(f"\n{q}")
        for hit in search_text(q, top_n=3):
            print(f"  {hit['score']:.3f}  {hit['id']:<28} {hit['text'][:90]}...")
