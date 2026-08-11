"""Step 5 — end-to-end RAG: embed → dense search → rerank → prompt → generate.

Run: python -m pipeline "your question"
"""
import sys
import time
from typing import Iterator

from google.genai import types

import config
import reranker
import vector_store
from embeddings import client, embed_query

SYSTEM_PROMPT = """You answer questions about biochemistry and endocrinology using ONLY the numbered sources below.

Rules:
- Ground every claim in the sources. Cite them inline as [1], [2], ...
- If the sources do not contain the answer, say so explicitly instead of filling the gap from general knowledge.
- If the question presupposes a link the sources do not make, name that gap.
- Be concise and concrete.

SOURCES:
{context}

QUESTION: {query}"""


def build_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] ({c['source']}) {c['text']}" for i, c in enumerate(chunks)
    )
    return SYSTEM_PROMPT.format(context=context, query=query)


def retrieve(
    query: str,
    rerank_method: str | None = None,
    top_k: int | None = None,
    top_n: int | None = None,
    **store_kw,
) -> dict:
    """Dense search + rerank. Returns chunks, scores and per-stage latency."""
    rerank_method = rerank_method or config.RERANK_METHOD
    t0 = time.time()
    qvec = embed_query(query)
    t_embed = time.time() - t0

    t0 = time.time()
    candidates = vector_store.search(qvec, top_n or config.TOP_N, **store_kw)
    t_search = time.time() - t0

    t0 = time.time()
    ranked = reranker.rerank(query, candidates, top_k, rerank_method)
    t_rerank = time.time() - t0

    return {
        "chunks": [c for c, _ in ranked],
        "scores": [s for _, s in ranked],
        "candidates": candidates,
        "rerank_method": rerank_method,
        "latency": {
            "embed_s": t_embed,
            "search_s": t_search,
            "rerank_s": t_rerank,
        },
    }


def _sources(ret: dict) -> list[dict]:
    return [
        {
            "n": i + 1,
            "id": c["id"],
            "source": c["source"],
            "cluster": c.get("cluster", "unknown"),
            "text": c["text"],
            "rerank_score": round(s, 4),
            "dense_score": round(c["score"], 4),
        }
        for i, (c, s) in enumerate(zip(ret["chunks"], ret["scores"]))
    ]


def answer_stream(
    query: str, rerank_method: str | None = None, top_k: int | None = None, **kw
) -> Iterator[tuple[str, object]]:
    """Yield ('sources', [...]) first, then ('token', str) chunks, then ('done', meta)."""
    ret = retrieve(query, rerank_method, top_k, **kw)
    yield "sources", _sources(ret)

    t0 = time.time()
    stream = client().models.generate_content_stream(
        model=config.GEN_MODEL,
        contents=build_prompt(query, ret["chunks"]),
        config=types.GenerateContentConfig(temperature=0.2),
    )
    usage = None
    for part in stream:
        if part.text:
            yield "token", part.text
        usage = part.usage_metadata or usage

    lat = {**ret["latency"], "generate_s": time.time() - t0}
    cost = 0.0
    if usage:
        cost = (
            (usage.prompt_token_count or 0) / 1e6 * config.PRICE_PER_1M["gen_in"]
            + (usage.candidates_token_count or 0) / 1e6 * config.PRICE_PER_1M["gen_out"]
        )
    yield "done", {
        "rerank_method": ret["rerank_method"],
        "latency": {k: round(v, 3) for k, v in lat.items()},
        "cost_usd": round(cost, 6),
    }


def answer(query: str, rerank_method: str | None = None, top_k: int | None = None, **kw) -> dict:
    """Non-streaming convenience wrapper (used by the notebooks)."""
    text, sources, meta = "", [], {}
    for kind, payload in answer_stream(query, rerank_method, top_k, **kw):
        if kind == "token":
            text += payload
        elif kind == "sources":
            sources = payload
        else:
            meta = payload
    return {"answer": text, "sources": sources, **meta}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What converts T4 into T3, and where does it happen?"
    print(f"Q: {q}\n")
    for kind, payload in answer_stream(q):
        if kind == "token":
            print(payload, end="", flush=True)
        elif kind == "sources":
            for s in payload:
                print(f"  [{s['n']}] {s['source']:<25} dense={s['dense_score']:.3f} "
                      f"rerank={s['rerank_score']:.3f}")
            print()
        else:
            print(f"\n\n{payload}")
