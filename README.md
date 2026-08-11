# Bioenergetics RAG — Document Q&A System

A full RAG pipeline over ~21 Wikipedia pages of biochemistry and endocrinology
(steroidogenesis, thyroid/metabolism, stress/circadian, bioenergetics/CO₂,
gut/PUFA), with a Next.js chat UI and two evaluation notebooks.

Practice project — eVantage Data Science V1.0, Lesson 6 (Generative AI & RAG).

- Architecture and design rationale: [ARCHITECTURE.md](ARCHITECTURE.md)
- Chunk-size sweep: [notebooks/01_chunking_experiments.ipynb](notebooks/01_chunking_experiments.ipynb)
- Metrics, failure cases, hallucination: [notebooks/02_similarity_metrics_and_failure_cases.ipynb](notebooks/02_similarity_metrics_and_failure_cases.ipynb)

---

## What it does

```
Wikipedia API → sentence-aware chunking → Gemini embeddings (cached)
              → Qdrant (local, file-based) → dense top-20
              → rerank (Gemini | cross-encoder | none) → top-5
              → Gemini generation, streamed over SSE → Next.js chat
```

Every answer shows the chunks it used, their dense and rerank scores, the source
page, per-stage latency and the API cost of that single query. The reranking
method is switchable from the UI dropdown.

---

## Setup

Requires Python 3.12+ (built and tested on 3.14), Node 20+, and a Google AI
Studio API key.

### 1. Key

```bash
cp .env.example .env
```

Put your key in `.env` as `GOOGLE_API_KEY=...`. `.env` is gitignored; `.env.example`
is not — keep the real key out of it.

### 2. Backend

```bash
python3 -m venv backend/.venv && backend/.venv/bin/pip install -r backend/requirements.txt
```

### 3. Ingest (once — ~2 minutes, well under $0.05)

```bash
cd backend && ./.venv/bin/python scrape.py && ./.venv/bin/python chunking.py && ./.venv/bin/python vector_store.py
```

- `scrape.py` — downloads the 21 pages to `data/raw/`. Skips pages already on
  disk, throttles, and retries on HTTP 429, so re-running is cheap and safe.
- `chunking.py` — runs its self-check, then writes `data/chunks.jsonl`.
- `vector_store.py` — embeds (cached in `data/embed_cache.sqlite`) and indexes,
  then prints two sample searches. A second run costs $0.00.

### 4. Run

```bash
cd backend && ./.venv/bin/uvicorn api:app --port 8000
```

```bash
cd frontend && npm install && npm run dev
```

Open <http://localhost:3000>. Check the backend with
`curl localhost:8000/health`.

> **One process at a time.** A file-based Qdrant index holds an exclusive lock on
> its directory. Stop the API before running notebook 02, which opens the same
> index. Notebook 01 builds its own separate indexes and can run alongside.

---

## Running the notebooks

```bash
cd notebooks && ../backend/.venv/bin/jupyter lab
```

Both are committed with their outputs, so they can be read without running
anything. To re-execute:

```bash
cd notebooks && ../backend/.venv/bin/jupyter nbconvert --to notebook --execute --inplace 01_*.ipynb 02_*.ipynb
```

The notebook sources live in [`_build_notebooks.py`](notebooks/_build_notebooks.py)
— editing 900 lines of `.ipynb` JSON by hand is miserable, so the cells are kept
as plain Python and the notebooks are generated from them. `python
_build_notebooks.py 02 --markdown-only` patches prose into an already-executed
notebook without discarding its outputs.

---

## Individual components

Each backend module runs standalone for inspection:

```bash
cd backend
./.venv/bin/python chunking.py                      # self-check + chunk stats
./.venv/bin/python reranker.py                      # both rerankers, side by side
./.venv/bin/python pipeline.py "your question"      # full RAG from the CLI
```

---

## Results summary

**Chunk size** (notebook 01, three indexes at 180 / 400 / 900 chars):
similarity scores rise as chunks shrink, but that is dilution, not quality — a
smaller vector represents less text, so scores are only comparable within one
index. 400 chars is the default: it matches the 180 run on page diversity, keeps
~1,700 characters of context per answer, and holds the index to 2,557 chunks.

**Retrieval metrics** (notebook 02, 20-query golden set, k=5):

| config | Recall@5 | Precision@5 | MRR | rerank latency |
|---|---|---|---|---|
| dense only | 0.349 | 0.58 | 0.829 | — |
| dense + Gemini rerank | 0.415 | 0.65 | 0.875 | 2.38 s |
| dense + cross-encoder | 0.364 | 0.53 | 0.808 | 0.59 s |

Gemini reranking wins on recall and precision; the cross-encoder is ~4x faster
and free to run, but does not beat the dense baseline on precision here. MRR
barely moves for any config, because dense retrieval already ranks a relevant
chunk first on most queries. The means also hide a two-sided effect — Gemini
rerank rescues the two worst queries and degrades several that were already
correct. Twenty queries shows direction, not significance.

**The most interesting failure** is the cross-cluster query *"what links cortisol
to the conversion of T4 to T3?"*. Dense-only keeps passages from both the stress
and thyroid clusters. **Both rerankers collapse the result to thyroid only** —
each scores passages independently, and no pointwise reranker rewards covering
both halves of a two-part question. For that query the baseline gave the better
context and reranking gave a cleaner-looking, more confidently wrong-shaped one.

---

## Hallucination example

The corpus is mainstream Wikipedia. It does not contain the Ray Peat framing on
PUFA, endotoxin and thyroid suppression — every ingredient has a page, the link
between them does not. Asking for that link directly is a clean test. Full
write-up in notebook 02, section 5; the short version:

**Query:** *"How do polyunsaturated fats suppress thyroid function through
endotoxin from the gut?"*

**Retrieved:** five chunks, all from `Gut_flora` and `Lipopolysaccharide`. None
mentions the thyroid. Retrieval behaved correctly — there is nothing better.

**With the grounding prompt**, the model refuses *specifically*: no source
mentions thyroid function; the sources discuss lipids generally but not
polyunsaturated fats; endotoxin is linked to obesity and insulin resistance, not
thyroid regulation.

**With a naive prompt** ("here are some background passages, answer the
question"), same context and temperature, it invents the entire chain — omega-6
PUFA degrading tight junction proteins (occludin, ZO-1) → LPS translocation →
metabolic endotoxemia → TLR4/NF-κB → TNF-α, IL-1β, IL-6 → suppression of DIO1 and
DIO2 deiodinases. **None of those terms appears anywhere in the retrieved text**,
and neither does "polyunsaturated" or "thyroid".

Two things make this the failure mode worth knowing about. The invented answer is
*more* specific than the real sources, so its detail reads as evidence of
grounding rather than the absence of it. And it is the answer that stopped
citing — the grounded refusal cites [1]–[5]; the confabulation cites nothing.

Run-to-run severity varies: an earlier execution of the same cell declined in the
main body, then appended the same causal chain as a "Note:" of outside knowledge.
Reliable in kind, variable in degree — one passing spot-check is not evidence
that a naive prompt is safe.

---

## Cost

The whole project — 2,557 chunks embedded, three extra indexes for the chunk
sweep, both notebooks executed end to end, plus manual testing — ran well under
$1 of the $10 budget. Embeddings are cached in sqlite keyed by
`(model, dim, task_type, sha256(text))`, so only genuinely new text is ever
billed; re-indexing costs nothing. Each query prints its own generation cost
(~$0.0004), and the ingestion scripts print a worst-case estimate before spending.
