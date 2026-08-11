"""FastAPI wrapper — POST /query streams the answer over SSE.

Run: uvicorn api:app --reload --port 8000
"""
import json
from typing import Iterator, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import config
import pipeline
import vector_store

app = FastAPI(title="Bioenergetics RAG")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    rerank_method: Literal["gemini", "cross_encoder", "none"] = config.RERANK_METHOD
    top_k: int = Field(default=config.TOP_K, ge=1, le=20)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/health")
def health():
    try:
        n = vector_store.client().count(collection_name=config.COLLECTION).count
    except Exception as e:
        return {"ok": False, "error": str(e)}
    return {
        "ok": True,
        "indexed_chunks": n,
        "embed_model": config.EMBED_MODEL,
        "gen_model": config.GEN_MODEL,
        "default_rerank": config.RERANK_METHOD,
    }


@app.post("/query")
def query(req: QueryRequest):
    def events() -> Iterator[str]:
        try:
            for kind, payload in pipeline.answer_stream(
                req.query, req.rerank_method, req.top_k
            ):
                yield _sse(kind, payload if kind != "token" else {"t": payload})
        except Exception as e:
            yield _sse("error", {"message": str(e)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
