"""Reranking — two interchangeable implementations with the same signature.

    rerank(query, candidates, top_k) -> list[(chunk, score)]

`candidates` are the dicts returned by vector_store.search().
Scores are NOT comparable across methods (cosine vs LLM 0-10 vs cross-encoder
logit); only the induced ordering is.

Run: python -m reranker   (side-by-side comparison on two queries)
"""
import time

from google.genai import types

import config
from embeddings import client

Scored = list[tuple[dict, float]]

_cross_encoder = None


# --- (a) Gemini-as-reranker -------------------------------------------------

RERANK_PROMPT = """You are a retrieval reranker for a biochemistry/endocrinology corpus.

Rate how well each passage answers the QUERY, on a 0-10 scale:
10 = directly and completely answers it
5  = same topic, partially relevant
0  = unrelated

Judge only the passage text. Do not use outside knowledge.

QUERY: {query}

PASSAGES:
{passages}

Return one object per passage, using the passage index."""

_SCHEMA = types.Schema(
    type=types.Type.ARRAY,
    items=types.Schema(
        type=types.Type.OBJECT,
        required=["index", "score"],
        properties={
            "index": types.Schema(type=types.Type.INTEGER),
            "score": types.Schema(type=types.Type.NUMBER),
        },
    ),
)


def gemini_rerank(query: str, candidates: list[dict], top_k: int | None = None) -> Scored:
    """Score every candidate in ONE structured-output call.

    ponytail: batched into a single call instead of one call per passage — same
    ordering, ~20x cheaper and ~20x faster. Split into groups if the candidate
    list ever outgrows the context window.
    """
    top_k = top_k or config.TOP_K
    if not candidates:
        return []
    passages = "\n\n".join(
        f"[{i}] {c['text']}" for i, c in enumerate(candidates)
    )
    resp = client().models.generate_content(
        model=config.GEN_MODEL,
        contents=RERANK_PROMPT.format(query=query, passages=passages),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_SCHEMA,
            temperature=0.0,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),
        ),
    )
    scores = {int(r["index"]): float(r["score"]) for r in resp.parsed or []}
    # a passage the model skipped keeps its dense rank as a tiebreaker, below
    # everything it did score
    ranked = sorted(
        ((c, scores.get(i, -1.0)) for i, c in enumerate(candidates)),
        key=lambda p: p[1],
        reverse=True,
    )
    return ranked[:top_k]


# --- (b) local cross-encoder ------------------------------------------------


def cross_encoder_rerank(query: str, candidates: list[dict], top_k: int | None = None) -> Scored:
    """Score every candidate with a local ms-marco cross-encoder (no API cost)."""
    global _cross_encoder
    top_k = top_k or config.TOP_K
    if not candidates:
        return []
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(config.CROSS_ENCODER_MODEL)
    scores = _cross_encoder.predict([(query, c["text"]) for c in candidates])
    ranked = sorted(zip(candidates, (float(s) for s in scores)), key=lambda p: p[1], reverse=True)
    return ranked[:top_k]


# --- (c) no reranking -------------------------------------------------------


def no_rerank(query: str, candidates: list[dict], top_k: int | None = None) -> Scored:
    """Baseline: keep the dense order and its cosine scores."""
    return [(c, c["score"]) for c in candidates[: (top_k or config.TOP_K)]]


METHODS = {
    "gemini": gemini_rerank,
    "cross_encoder": cross_encoder_rerank,
    "none": no_rerank,
}


def rerank(query: str, candidates: list[dict], top_k: int | None = None, method: str | None = None) -> Scored:
    """Dispatch to the configured reranker."""
    method = method or config.RERANK_METHOD
    if method not in METHODS:
        raise ValueError(f"unknown rerank method {method!r}; pick one of {list(METHODS)}")
    return METHODS[method](query, candidates, top_k)


if __name__ == "__main__":
    from vector_store import search_text

    for q in [
        "Which enzyme converts pregnenolone into progesterone?",
        "How does CO2 affect oxygen release from hemoglobin?",
    ]:
        print(f"\n=== {q}")
        cands = search_text(q, top_n=config.TOP_N)
        for name in METHODS:
            t0 = time.time()
            ranked = rerank(q, cands, method=name)
            print(f"  -- {name} ({time.time() - t0:.2f}s)")
            for chunk, score in ranked:
                print(f"     {score:7.3f}  {chunk['id']:<28} {chunk['text'][:70]}...")
