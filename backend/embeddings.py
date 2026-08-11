"""Step 3 — Gemini embeddings with a local cache.

Asymmetric encoding: documents are embedded with task_type=RETRIEVAL_DOCUMENT,
queries with RETRIEVAL_QUERY. Both are cached in a sqlite file keyed by
(model, dim, task_type, sha256(text)), so re-running indexing costs nothing.

Run: python -m embeddings   (embeds chunks.jsonl, reports cost)
"""
import hashlib
import sqlite3
import struct
import time

from google import genai
from google.genai import types

import config

BATCH = 32  # contents per embed_content call
_client: genai.Client | None = None

# Rough token count for cost reporting only. ~4 chars/token for English prose.
CHARS_PER_TOKEN = 4


def client() -> genai.Client:
    global _client
    if _client is None:
        if not config.GOOGLE_API_KEY:
            raise RuntimeError(
                "GOOGLE_API_KEY missing. Copy .env.example to .env and fill it in."
            )
        _client = genai.Client(api_key=config.GOOGLE_API_KEY)
    return _client


# --- cache ------------------------------------------------------------------


def _db() -> sqlite3.Connection:
    config.EMBED_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.EMBED_CACHE_PATH)
    conn.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")
    return conn


def _key(text: str, task_type: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"{config.EMBED_MODEL}:{config.EMBED_DIM}:{task_type}:{h}"


def _pack(vec: list[float]) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack(blob: bytes) -> list[float]:
    return list(struct.unpack(f"{len(blob) // 4}f", blob))


# --- embedding --------------------------------------------------------------


def _normalize(vec: list[float]) -> list[float]:
    """gemini-embedding-001 only returns unit vectors at full 3072 dims; any
    MRL-truncated output has to be re-normalized before cosine similarity."""
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm for x in vec] if norm else vec


def _call_api(texts: list[str], task_type: str) -> list[list[float]]:
    resp = client().models.embed_content(
        model=config.EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type, output_dimensionality=config.EMBED_DIM
        ),
    )
    return [_normalize(list(e.values)) for e in resp.embeddings]


def embed_texts(
    texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT", verbose: bool = False
) -> list[list[float]]:
    """Embed a list of texts, using and filling the local cache. Order preserved."""
    conn = _db()
    out: list[list[float] | None] = [None] * len(texts)
    todo: list[int] = []
    for i, t in enumerate(texts):
        row = conn.execute("SELECT v FROM emb WHERE k=?", (_key(t, task_type),)).fetchone()
        if row:
            out[i] = _unpack(row[0])
        else:
            todo.append(i)

    if verbose:
        print(f"  {len(texts) - len(todo)} cached, {len(todo)} to embed")

    for start in range(0, len(todo), BATCH):
        idxs = todo[start : start + BATCH]
        batch = [texts[i] for i in idxs]
        try:
            vecs = _call_api(batch, task_type)
        except Exception as e:  # batch limits / transient errors → one at a time
            if verbose:
                print(f"  batch failed ({e}); retrying individually")
            vecs = []
            for t in batch:
                time.sleep(0.2)
                vecs.extend(_call_api([t], task_type))
        for i, vec in zip(idxs, vecs):
            out[i] = vec
            conn.execute(
                "INSERT OR REPLACE INTO emb VALUES (?,?)",
                (_key(texts[i], task_type), _pack(vec)),
            )
        conn.commit()
        if verbose:
            print(f"  embedded {min(start + BATCH, len(todo))}/{len(todo)}", end="\r")

    conn.close()
    assert all(v is not None for v in out)
    return out  # type: ignore[return-value]


def embed_query(query: str) -> list[float]:
    """Single query embedding (asymmetric: RETRIEVAL_QUERY task type)."""
    return embed_texts([query], task_type="RETRIEVAL_QUERY")[0]


def estimate_cost(texts: list[str]) -> float:
    tokens = sum(len(t) for t in texts) / CHARS_PER_TOKEN
    return tokens / 1_000_000 * config.PRICE_PER_1M["embed"]


if __name__ == "__main__":
    from chunking import load_chunks

    chunks = load_chunks()
    texts = [c["text"] for c in chunks]
    print(f"{len(texts)} chunks, worst-case cost if none cached: ${estimate_cost(texts):.4f}")
    t0 = time.time()
    vecs = embed_texts(texts, verbose=True)
    print(f"\n{len(vecs)} vectors of dim {len(vecs[0])} in {time.time() - t0:.1f}s")
