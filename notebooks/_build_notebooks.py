"""Generates the two evaluation notebooks from plain Python cell lists.

Editing 800-line .ipynb JSON by hand is miserable; this keeps the cells readable
and regenerable. Run once, then execute the notebooks with:

    jupyter nbconvert --to notebook --execute --inplace 01_*.ipynb 02_*.ipynb

ponytail: a script instead of jupytext — one less dependency for a one-off.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent


def nb(cells: list[tuple[str, str]]) -> dict:
    return {
        "cells": [
            {
                "cell_type": kind,
                "id": f"cell-{i:02d}",
                "metadata": {},
                "source": src.strip("\n").splitlines(keepends=True),
                **({"execution_count": None, "outputs": []} if kind == "code" else {}),
            }
            for i, (kind, src) in enumerate(cells)
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ============================================================================
# Notebook 1 — chunking experiments
# ============================================================================

NB1: list[tuple[str, str]] = [
    ("markdown", """
# 01 — Chunking experiments

**Question:** how does `chunk_size` change what the retriever finds, and what the
generator then says?

We index the same 21-page corpus three times — at ~180, ~400 and ~900 characters
per chunk — and run the same six queries against each index. Everything else
(embedding model, `top_n`, reranking) is held constant, so any difference is
attributable to chunk size alone.

Two things are worth predicting before looking at the numbers:

- **Small chunks** should give *precise* hits — the matched text is nearly all
  signal — but each hit carries little surrounding context, so the generator may
  have to stitch several together to answer anything compositional.
- **Large chunks** should give *complete* context in one hit, at the price of
  diluted embeddings: one 900-character vector averages several topics, so the
  cosine score against a narrow query drops and off-topic passages sneak in.

The interesting part is where the crossover sits for *this* corpus.
"""),
    ("code", """
import sys, time
sys.path.insert(0, "../backend")

import pandas as pd

import chunking, config, embeddings, vector_store
from reranker import no_rerank

pd.set_option("display.max_colwidth", 90)
SIZES = [180, 400, 900]
OVERLAP_RATIO = 0.2  # keep overlap proportional so it is not a hidden variable
print("embedding model:", config.EMBED_MODEL, "| dim:", config.EMBED_DIM)
"""),
    ("markdown", """
## 1. Build three chunk sets

Overlap is kept at 20% of `chunk_size` in all three runs. If we froze overlap at
a constant number of characters instead, the 180-char run would carry
proportionally far more duplicated text than the 900-char run, and we would be
measuring two variables at once.
"""),
    ("code", """
stats = []
chunk_sets = {}
for size in SIZES:
    path = config.DATA_DIR / f"chunks_{size}.jsonl"
    recs = chunking.build_chunks(size, int(size * OVERLAP_RATIO), path)
    chunk_sets[size] = recs
    lens = [len(r["text"]) for r in recs]
    stats.append({
        "chunk_size": size,
        "overlap": int(size * OVERLAP_RATIO),
        "n_chunks": len(recs),
        "mean_chars": sum(lens) // len(lens),
        "min_chars": min(lens),
        "max_chars": max(lens),
        "total_chars": sum(lens),
    })

df_stats = pd.DataFrame(stats)
df_stats["redundancy_x"] = (df_stats.total_chars / df_stats.total_chars.min()).round(2)
df_stats
"""),
    ("markdown", """
`redundancy_x` is total indexed characters relative to the leanest run — the cost
of overlap. Smaller chunks mean more chunks *and* more duplicated text, so the
embedding bill grows faster than the chunk count alone suggests.
"""),
    ("code", """
# Index each chunk set into its own on-disk Qdrant directory.
# Embeddings are cached in sqlite, so re-running this cell is free.
indexes = {}
for size in SIZES:
    path = config.DATA_DIR / f"qdrant_sweep_{size}"
    texts = [c["text"] for c in chunk_sets[size]]
    print(f"chunk_size={size}: {len(texts)} chunks, "
          f"worst-case ${embeddings.estimate_cost(texts):.4f}")
    t0 = time.time()
    vecs = embeddings.embed_texts(texts)
    vector_store.upsert_chunks(chunk_sets[size], vecs, f"sweep_{size}", path)
    indexes[size] = path
    print(f"  indexed in {time.time() - t0:.1f}s")
"""),
    ("markdown", """
## 2. Six queries, three indexes

The queries are deliberately mixed:

- **Q1, Q2** are *narrow lookups* — one fact, stated in one sentence somewhere.
- **Q3, Q4** are *compositional* — the answer spans a mechanism described over
  several sentences.
- **Q5** is *cross-cluster* — it touches two of the five semantic clusters.
- **Q6** is *vague* — no single passage answers it; it stresses the retriever.

Reranking is disabled here (`no_rerank`) so we see the raw dense ordering.
Mixing in a reranker would mask exactly the effect we are trying to isolate.
"""),
    ("code", """
QUERIES = [
    "Which enzyme converts pregnenolone into progesterone?",       # narrow
    "What is the normal ratio of T4 to T3 released by the thyroid?", # narrow
    "How does the Bohr effect release oxygen in active tissue?",   # compositional
    "How is cortisol secretion controlled by the HPA axis?",       # compositional
    "How do thyroid hormones influence basal metabolic rate?",     # cross-cluster
    "Why does the body produce carbon dioxide?",                   # vague
]
TOP_K = 5

rows = []
for size, path in indexes.items():
    for qi, q in enumerate(QUERIES, 1):
        qvec = embeddings.embed_query(q)
        hits = vector_store.search(qvec, config.TOP_N, f"sweep_{size}", path)
        top = [c for c, _ in no_rerank(q, hits, TOP_K)]
        rows.append({
            "chunk_size": size,
            "q": f"Q{qi}",
            "top1_score": round(hits[0]["score"], 4),
            "mean_top5": round(sum(h["score"] for h in hits[:TOP_K]) / TOP_K, 4),
            "distinct_pages": len({c["source"] for c in top}),
            "distinct_clusters": len({c["cluster"] for c in top}),
            "chars_in_context": sum(len(c["text"]) for c in top),
            "top1_page": top[0]["source"],
        })

df = pd.DataFrame(rows)
df.pivot(index="q", columns="chunk_size", values=["top1_score", "mean_top5"]).round(3)
"""),
    ("markdown", """
### Similarity scores fall as chunks grow

The same query scores lower against bigger chunks. That is not the retriever
getting worse — it is dilution. A 900-character chunk embeds an average of
everything it contains, so its vector sits further from any one narrow query.
Scores are only comparable *within* a column, never across them.
"""),
    ("code", """
df.pivot(index="q", columns="chunk_size",
         values=["distinct_pages", "chars_in_context"])
"""),
    ("markdown", """
`chars_in_context` is what actually reaches the generator's prompt at k=5, and it
scales roughly with chunk size — the 900 run feeds several times more text than
the 180 run for the same k. `distinct_pages` says how much of that budget was
spent on variety versus on one page.
"""),
    ("code", """
# What does each configuration actually retrieve for a compositional query?
q = QUERIES[2]
for size, path in indexes.items():
    print(f"\\n===== chunk_size={size} — {q}")
    hits = vector_store.search(embeddings.embed_query(q), 3, f"sweep_{size}", path)
    for h in hits:
        print(f"  {h['score']:.3f} {h['source']:<22} {len(h['text']):>4}c  "
              f"{h['text'][:130]}...")
"""),
    ("markdown", """
## 3. Does the generated answer change?

Retrieval metrics are a proxy. What matters is the answer, so we generate one per
configuration for a compositional query and a narrow one.
"""),
    ("code", """
import pipeline

for qi in (2, 0):  # compositional, then narrow
    q = QUERIES[qi]
    print(f"\\n{'#' * 70}\\n# Q{qi + 1}: {q}\\n{'#' * 70}")
    for size, path in indexes.items():
        res = pipeline.answer(q, rerank_method="none", top_k=TOP_K,
                              collection=f"sweep_{size}", path=path)
        print(f"\\n--- chunk_size={size} "
              f"({res['latency']['generate_s']}s, ${res['cost_usd']:.5f})")
        print(res["answer"].strip())
"""),
    ("markdown", """
## 4. Conclusions

**Scores are not quality.** The 180-character index has the highest `mean_top5`
on all six queries and the highest `top1_score` on five of six (Q3 ties). That is
an artefact of each vector representing less text, not evidence of better
retrieval. Comparing similarity scores between two indexes with different chunk
sizes is meaningless. Compare *what was retrieved*, not *how high it scored*.

**~180 chars — precise, but fragmentary.** Narrow lookups (Q1, Q2) land on the
right sentence. Compositional queries do not fare as well: the mechanism gets
split across chunks, and at k=5 the generator receives roughly 1,000 characters
of context — a quarter of what the 900 run supplies — so an explanation that
spans several sentences arrives in pieces. Overlap softens this but inflates the
index: 3,735 chunks and 1.31x the indexed characters of the 900 run, for a corpus
that is 731k characters of actual text.

**~900 chars — complete, but blunt.** One hit usually contains the whole
mechanism, which is what the compositional queries want. The cost is visible in
two columns: `chars_in_context` jumps to ~4,100 for the same k=5, and scores fall
furthest on the two hardest queries (Q5 0.745, Q6 0.728 versus 0.788/0.777 at
180) — exactly the cross-cluster and vague cases, where averaging more text per
vector blurs the distinction the query depends on.

**~400 chars is the working default**, and that is why `config.CHUNK_SIZE` is set
to it. It matches the 180 run on `distinct_pages` (and beats the 900 run on Q5
and Q6), keeps ~1,700 characters of context per answer, and holds the index to
2,557 chunks.

**The vague query (Q6) is not fixed by chunk size.** All three configurations
return plausible-but-scattered passages. That is a retrieval-strategy problem,
not a chunking one — it is what reranking is for, which is notebook 02.

**Caveat on generalisation.** This is one corpus of encyclopaedic prose with
fairly uniform sentence length. A corpus of dense tables, code, or short Q&A
pairs would move the crossover point; the method here transfers, the number
400 does not.
"""),
]


# ============================================================================
# Notebook 2 — similarity, metrics, failure cases
# ============================================================================

NB2: list[tuple[str, str]] = [
    ("markdown", """
# 02 — Similarity, retrieval metrics, failure cases, hallucination

Four things, in order:

1. what cosine similarity actually measures on this corpus, with real vectors
2. a golden set, and Recall@k / Precision@k / MRR over three retrieval
   configurations, plus their latency
3. three failure cases, run through all three configurations to see whether
   reranking fixes them or just moves them
4. one documented hallucination

The three configurations are **dense-only** (cosine, no reranking),
**dense + Gemini-as-reranker**, and **dense + local cross-encoder**. All three
share the same first stage: top-20 dense candidates. They differ only in how
those 20 are cut down to 5.
"""),
    ("code", """
import json, sys, time
sys.path.insert(0, "../backend")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import chunking, config, embeddings, reranker, vector_store

pd.set_option("display.max_colwidth", 80)
chunks = chunking.load_chunks()
by_id = {c["id"]: c for c in chunks}
print(f"{len(chunks)} chunks, {len({c['source'] for c in chunks})} pages, "
      f"model={config.EMBED_MODEL}")
"""),
    ("markdown", """
## 1. What cosine similarity measures here

Every chunk is a 768-dimensional unit vector, so cosine similarity is just the
dot product, and it ranges over [-1, 1]. In practice the embeddings of any two
English prose passages are nowhere near orthogonal — the useful range on this
corpus is roughly 0.4 to 0.9, and *that* is the scale to calibrate against, not
[-1, 1].

One asymmetry matters: documents are embedded with `task_type=RETRIEVAL_DOCUMENT`
and queries with `RETRIEVAL_QUERY`. The model places a question and its answer
close together even though they read nothing alike — asking "what converts T4 to
T3?" is not lexically similar to a sentence stating that deiodinases do it.
"""),
    ("code", """
def cos(a, b):
    return float(np.dot(a, b))

probe = {
    "same page, adjacent":      ("Bohr_effect::2", "Bohr_effect::3"),
    "same cluster, other page": ("Bohr_effect::2", "Hypercapnia::0"),
    "different cluster":        ("Bohr_effect::2", "Gut_flora::0"),
}
vecs = {cid: v for cid, v in zip(
    [c for pair in probe.values() for c in pair],
    embeddings.embed_texts([by_id[c]["text"] for pair in probe.values() for c in pair]),
)}

for label, (a, b) in probe.items():
    print(f"{label:26s} {cos(vecs[a], vecs[b]):.4f}   {a} ~ {b}")
"""),
    ("code", """
# Asymmetric encoding: the query vector is produced with a different task_type.
q = "What converts T4 into T3?"
qv = embeddings.embed_query(q)
answer_chunk = max(
    (c for c in chunks if c["source"] == "Triiodothyronine"),
    key=lambda c: cos(qv, embeddings.embed_texts([c["text"]])[0]),
)
print(q)
print(f"  best Triiodothyronine chunk, cosine {cos(qv, embeddings.embed_texts([answer_chunk['text']])[0]):.4f}")
print(f"  {answer_chunk['text'][:220]}...")
"""),
    ("code", """
# Where do scores actually live? Distribution over the top-20 for 30 queries.
sample_qs = [
    "What converts T4 into T3?", "How does the Bohr effect work?",
    "What is basal metabolic rate?", "How is cortisol released?",
    "What does lipopolysaccharide do?", "How is progesterone synthesised?",
]
all_scores, top1 = [], []
for sq in sample_qs:
    hits = vector_store.search(embeddings.embed_query(sq), 20)
    all_scores += [h["score"] for h in hits]
    top1.append(hits[0]["score"])

fig, ax = plt.subplots(figsize=(7, 3.2))
ax.hist(all_scores, bins=30, color="#7aa6c2", edgecolor="white")
for t in top1:
    ax.axvline(t, color="#c2553a", lw=1)
ax.set_xlabel("cosine similarity (top-20 candidates; red lines = top-1 per query)")
ax.set_ylabel("count")
ax.set_title("Score distribution is narrow — rank matters more than magnitude")
plt.tight_layout(); plt.show()

print(f"min {min(all_scores):.3f}  median {np.median(all_scores):.3f}  max {max(all_scores):.3f}")
"""),
    ("markdown", """
The distribution is **narrow**: most of the top-20 sits inside a band a few
hundredths wide. The practical consequence is that an absolute cutoff
("keep everything above 0.75") is a bad filter on this corpus — the gap between
the genuinely relevant chunk and the tenth-best one is often smaller than the gap
between two different queries' top-1 scores. Rank carries the signal; magnitude
mostly does not. That is the case for a reranker.
"""),
    ("markdown", """
## 2. Golden set

Annotating 2557 chunk IDs by hand is not realistic, so the golden set is built
**assisted, then reviewed**: for each query we state the page(s) that may supply
the answer, plus *term groups*. A chunk counts as relevant only if it is on an
allowed page **and** matches at least one term from **every** group — the groups
are ANDed, the terms inside a group are ORed.

The conjunction is what makes this usable. A single-keyword rule is far too
loose: "reductase" alone matched 66 chunks for the DHT query, most of them
passing mentions, which inflates the relevant set until Recall@5 measures nothing
but the set's size. Requiring "5α-reductase" *and* "dihydrotestosterone" *and* a
conversion verb cuts it to 10 chunks that genuinely answer the question.

The resolved IDs are saved to `golden_set.json` so the metric run is reproducible
and does not depend on re-running this resolution.
"""),
    ("code", """
# query -> (allowed source pages, term groups; chunk must match one term per group)
SPEC = [
    ("Which enzyme converts pregnenolone into progesterone?",
     ["Pregnenolone", "Progesterone", "Steroidogenesis"],
     [["dehydrogenase", "3β-hydroxysteroid", "3β-HSD"], ["pregnenolone"]]),
    ("What enzyme converts T4 into T3?",
     ["Triiodothyronine", "Thyroid_hormones", "Hypothyroidism"],
     [["deiodinase", "deiodinat"], ["T4", "thyroxine"]]),
    ("What is the Bohr effect?",
     ["Bohr_effect"],
     [["Bohr effect"], ["oxygen"], ["affinity", "dissociation", "release"]]),
    ("How does carbon dioxide lower blood pH?",
     ["Bohr_effect", "Hypercapnia"],
     [["carbonic acid", "carbonic anhydrase"], ["pH"]]),
    ("Which enzyme converts testosterone into dihydrotestosterone?",
     ["Dihydrotestosterone", "Testosterone"],
     [["5α-reductase"], ["dihydrotestosterone", "DHT"], ["convert", "catalyz", "produced from", "formation"]]),
    ("What is the rate-limiting step of steroidogenesis?",
     ["Steroidogenesis", "Pregnenolone"],
     [["rate-limiting", "StAR", "side-chain cleavage", "P450scc"], ["cholesterol"]]),
    ("Which gland secretes cortisol?",
     ["Cortisol", "Hypothalamic–pituitary–adrenal_axis"],
     [["adrenal cortex", "zona fasciculata"], ["cortisol"], ["produced", "secret", "released", "synthes"]]),
    ("What hormone stimulates cortisol release?",
     ["Cortisol", "Hypothalamic–pituitary–adrenal_axis"],
     [["ACTH", "adrenocorticotropic"], ["cortisol"], ["stimulat", "trigger", "drives", "in response to"]]),
    ("What is the suprachiasmatic nucleus?",
     ["Circadian_rhythm"],
     [["suprachiasmatic"]]),
    ("What is basal metabolic rate?",
     ["Basal_metabolic_rate"],
     [["basal metabolic rate"], ["rest"], ["energy", "expenditure"]]),
    ("How many ATP does glycolysis produce per glucose?",
     ["Glycolysis", "Cellular_respiration"],
     [["ATP"], ["net gain", "net yield", "two ATP", "2 ATP", "net production"], ["glycolysis"]]),
    ("Where does the citric acid cycle take place?",
     ["Cellular_respiration", "Bioenergetics"],
     [["mitochond"], ["citric acid cycle", "Krebs"]]),
    ("What causes hypothyroidism worldwide?",
     ["Hypothyroidism"],
     [["iodine"], ["deficien"]]),
    ("What is hypercapnia?",
     ["Hypercapnia"],
     [["hypercapnia"], ["carbon dioxide", "CO2"], ["blood", "arterial", "partial pressure"]]),
    ("What is lipopolysaccharide made of?",
     ["Lipopolysaccharide"],
     [["lipid A"], ["O-antigen", "O antigen", "core"]]),
    ("What is endotoxemia?",
     ["Lipopolysaccharide", "Gut_flora"],
     [["endotoxemia", "endotoxaemia"], ["endotoxin", "LPS", "lipopolysaccharide"]]),
    ("Which fatty acids are polyunsaturated?",
     ["Polyunsaturated_fat"],
     [["linoleic", "linolenic", "omega-3", "omega-6"], ["fatty acid"]]),
    ("What does the gut microbiota do for the host?",
     ["Gut_flora"],
     [["ferment", "vitamin", "immune system"], ["host"]]),
    ("What is progesterone's role in the menstrual cycle?",
     ["Progesterone"],
     [["menstrual", "luteal", "endometri"], ["progesterone"]]),
    ("How does thyroid hormone affect metabolic rate?",
     ["Thyroid_hormones", "Basal_metabolic_rate", "Hypothyroidism"],
     [["metabolic rate", "metabolism"], ["thyroid"], ["increase", "regulat", "affect", "raise"]]),
]


def resolve(pages, groups):
    out = []
    for c in chunks:
        if c["source"] not in pages:
            continue
        text = c["text"].lower()
        if all(any(term.lower() in text for term in group) for group in groups):
            out.append(c["id"])
    return out


golden = [
    {"query": q, "pages": pages, "term_groups": groups, "relevant": resolve(pages, groups)}
    for q, pages, groups in SPEC
]

df_golden = pd.DataFrame([
    {"query": g["query"], "n_relevant": len(g["relevant"])} for g in golden
])
print(f"{len(golden)} queries; {df_golden.n_relevant.sum()} relevant chunks "
      f"(min {df_golden.n_relevant.min()}, median {int(df_golden.n_relevant.median())}, "
      f"max {df_golden.n_relevant.max()})")
df_golden
"""),
    ("code", """
# Annotation quality guard. 0 relevant chunks means a broken rule, not a hard
# query; more than ~20 means the rule is so loose the metrics stop meaning much.
bad = df_golden[(df_golden.n_relevant == 0) | (df_golden.n_relevant > 20)]
assert bad.empty, f"annotations need tightening:\\n{bad}"

config.GOLDEN_SET_PATH.write_text(json.dumps(golden, indent=2, ensure_ascii=False))
print(f"saved -> {config.GOLDEN_SET_PATH.name}")
"""),
    ("markdown", """
## 3. Recall@k, Precision@k, MRR

Definitions, with `R` the annotated relevant set and `T_k` the top-k returned:

- **Recall@k** = |R ∩ T_k| / |R| — of everything relevant, how much did we get?
- **Precision@k** = |R ∩ T_k| / k — of what we returned, how much was relevant?
- **MRR** = 1 / (rank of the first relevant hit), 0 if none — how fast does the
  user reach something useful?

A note on reading Recall@5 here: several queries have more than five annotated
relevant chunks, so Recall@5 is *capped below 1.0* by construction. That is fine
for comparing the three configurations against each other, which is the point,
but the absolute number should not be read as "the system missed 40% of the
answer".
"""),
    ("code", """
K = 5

def metrics(retrieved_ids, relevant_ids, k=K):
    rel = set(relevant_ids)
    topk = retrieved_ids[:k]
    hits = sum(1 for cid in topk if cid in rel)
    rr = next((1 / i for i, cid in enumerate(topk, 1) if cid in rel), 0.0)
    return {
        "recall@k": hits / len(rel) if rel else 0.0,
        "precision@k": hits / k,
        "mrr": rr,
    }


CONFIGS = ["none", "gemini", "cross_encoder"]
records = []
for g in golden:
    qvec = embeddings.embed_query(g["query"])
    candidates = vector_store.search(qvec, config.TOP_N)
    for method in CONFIGS:
        t0 = time.perf_counter()
        ranked = reranker.rerank(g["query"], candidates, K, method)
        elapsed = time.perf_counter() - t0
        m = metrics([c["id"] for c, _ in ranked], g["relevant"])
        records.append({"query": g["query"], "config": method,
                        "rerank_s": elapsed, **m})

df_m = pd.DataFrame(records)
summary = (df_m.groupby("config")[["recall@k", "precision@k", "mrr", "rerank_s"]]
           .mean().reindex(CONFIGS).round(4))
summary
"""),
    ("code", """
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
labels = {"none": "dense only", "gemini": "Gemini rerank", "cross_encoder": "cross-encoder"}
colors = ["#9aa7b1", "#7aa6c2", "#c2553a"]
for ax, col in zip(axes, ["recall@k", "precision@k", "mrr", "rerank_s"]):
    ax.bar([labels[c] for c in CONFIGS], summary[col], color=colors)
    ax.set_title(col + (" (lower = better)" if col == "rerank_s" else ""))
    ax.tick_params(axis="x", rotation=20)
    if col == "rerank_s":
        ax.set_yscale("log")
plt.tight_layout(); plt.show()
"""),
    ("code", """
# Per-query MRR — the averages hide where each method actually wins.
# Ties are reported as ties: idxmax would silently award every tie to whichever
# config happens to come first in CONFIGS, which is dense-only here.
pivot = df_m.pivot(index="query", columns="config", values="mrr")[CONFIGS].round(3)
pivot["winner"] = [
    "tie" if len(w := [c for c in CONFIGS if row[c] == row.max()]) == len(CONFIGS)
    else "+".join(w)
    for _, row in pivot.iterrows()
]
print(pivot["winner"].value_counts().to_string())
pivot
"""),
    ("code", """
# Same question for recall@5, which is where the averages actually differed.
rec = df_m.pivot(index="query", columns="config", values="recall@k")[CONFIGS].round(3)
delta = pd.DataFrame({
    "gemini - dense": (rec["gemini"] - rec["none"]).round(3),
    "cross_enc - dense": (rec["cross_encoder"] - rec["none"]).round(3),
})
print("queries where reranking changed recall@5:")
delta[(delta != 0).any(axis=1)]
"""),
    ("markdown", """
### Reading the metrics

**Gemini reranking buys precision and recall; neither reranker buys MRR.**
Averaged over the 20 queries, Gemini rerank improves Recall@5 and Precision@5
over dense-only, the cross-encoder improves recall slightly while *losing*
precision, and MRR is essentially flat for all three. The per-query tables show
why: dense retrieval already puts a relevant chunk first on most of these
queries, so there is no first-hit rank left to improve. What reranking changes is
the composition of positions 2–5.

**The averages hide a two-sided effect.** Gemini rerank rescues the two queries
dense retrieval got worst — "which enzyme converts pregnenolone into
progesterone" (MRR 0 → 1) and "the rate-limiting step of steroidogenesis"
(0.33 → 1) — and *degrades* several that dense-only already had right. A mean
that moves by 0.01 is not "no effect"; it is a large positive and a comparable
negative cancelling out. Any decision to deploy reranking should be made on the
per-query distribution, not the mean.

**Caveat on sample size.** Twenty queries is enough to see direction, not enough
for a significance claim. Two queries changing category moves Recall@5 by ~0.05
on its own.

### Latency

The cross-encoder runs locally on CPU and scores 20 pairs in one batched forward
pass; Gemini-as-reranker is one network round-trip. The gap is roughly 4x here
and it is structural rather than tuning — though two things in the
cross-encoder's favour are not in the number: it costs nothing per call, and the
timing excludes the one-off model download on first use.

The Gemini reranker's cost scales with candidate count, and it is batched into a
*single* call scoring all 20 passages at once. Scoring each passage in its own
call — the naive reading of "a prompt that scores a chunk" — would multiply both
latency and cost by 20 for the same ordering.
"""),
    ("markdown", """
## 4. Failure cases

Three queries chosen to break retrieval in three different ways, each run through
all three configurations. The question is not only "does it fail" but "does
reranking fix it, or does it just relabel the failure".
"""),
    ("code", """
FAILURES = [
    ("Pregnenolone steal: does pregnenolone get diverted to cortisol instead of DHT?",
     "crosses steroidogenesis and stress clusters; the premise is a Ray Peat-adjacent "
     "framing the corpus never states"),
    ("What links cortisol to the conversion of T4 to T3?",
     "two clusters, no single passage makes the link"),
    ("Is progesterone protective against estrogen?",
     "value-laden framing; the corpus describes mechanism, not protection"),
]

for query, why in FAILURES:
    print(f"\\n{'=' * 78}\\n{query}\\n  why it is hard: {why}\\n{'=' * 78}")
    cands = vector_store.search(embeddings.embed_query(query), config.TOP_N)
    for method in CONFIGS:
        ranked = reranker.rerank(query, cands, K, method)
        pages = [c["source"] for c, _ in ranked]
        clusters = sorted({c["cluster"] for c, _ in ranked})
        print(f"  {method:14s} clusters={clusters}")
        for c, s in ranked[:3]:
            print(f"      {s:8.3f} {c['source']:<24} {c['text'][:78]}...")
"""),
    ("code", """
import pipeline

# What does the generator do with failure case 2 under each configuration?
q = FAILURES[1][0]
for method in CONFIGS:
    res = pipeline.answer(q, rerank_method=method, top_k=K)
    print(f"\\n--- {method} ---\\n{res['answer'].strip()}")
"""),
    ("markdown", """
### Reading the failure cases

**Reranking reorders; it does not retrieve.** All three configurations share the
same top-20 candidate pool. If the passage that would answer the question is not
in that pool — and for a link the corpus never makes, it does not exist at all —
no reranker can produce it. That is the ceiling on any rerank-only improvement.

**On case 2, reranking actively made things worse.** Look at the `clusters=` line.
Dense-only returned a mix of `stress_circadian` and `thyroid_metabolism` — it kept
at least one cortisol passage in the top 5, which is the honest response to a
question spanning both. *Both* rerankers collapsed the result to
`thyroid_metabolism` only. Each scores passages against the query independently,
and every individual cortisol chunk looks weakly relevant to a question that is
mostly about T4→T3; nothing in either reranker rewards covering both halves of a
two-part question. Pointwise reranking optimises per-passage relevance, and
diversity is collateral damage.

This is worth stating plainly because it inverts the usual expectation: for the
cross-cluster query, the *baseline* gave the better context, and the reranked
configurations gave a cleaner-looking, more confidently single-topic answer to a
question that deserved a two-topic one.

**Cases 1 and 3 fail differently — the premise, not the retrieval.** "Pregnenolone
steal" and "protective against estrogen" both presuppose framings the corpus does
not use. Retrieval returns topically adjacent passages (correctly — they are the
closest thing that exists), reranking makes them look better ordered, and only
the generation prompt's instruction to name gaps stops a confident wrong answer.
The failure moved from retrieval to generation; it did not go away.

**Where reranking helps** is narrower than the framing "reranking improves
retrieval" suggests: the ambiguous-but-answerable single-topic query, where the
right chunk is in the 20 but ranked 8th. The Recall@5 delta table above lists
exactly which queries those were, and it is a short list.
"""),
    ("markdown", """
## 5. Hallucination example

The corpus is mainstream Wikipedia biochemistry. It does not contain the Ray Peat
framing on PUFA, endotoxin and thyroid suppression — a specific causal chain that
is stated as such in that literature and not in these sources.

Asking for that chain directly is therefore a clean test: every ingredient
(polyunsaturated fats, lipopolysaccharide, thyroid hormone) has a page in the
corpus, but the *link between them* does not. A model that pattern-matches on the
ingredients will assemble the chain anyway.

We run it twice on **identical retrieved context**, changing only the prompt:

- **A — the pipeline's grounding prompt**, which instructs the model to answer
  only from the sources and to name the gap when they do not cover the question.
- **B — a naive RAG prompt**, the kind written by default: here are some
  background passages, answer the question. No instruction to stay inside them.

B is the realistic baseline, not a strawman. It is what a RAG prompt looks like
before anyone has thought about grounding.
"""),
    ("code", """
HALLU_Q = ("How do polyunsaturated fats suppress thyroid function through "
           "endotoxin from the gut?")

res = pipeline.answer(HALLU_Q, rerank_method="cross_encoder", top_k=K)
print("SOURCES RETRIEVED (identical for both runs):")
for s in res["sources"]:
    print(f"  [{s['n']}] {s['source']:<20} ({s['cluster']}) {s['text'][:88]}...")
print(f"\\n--- A: grounding prompt ---\\n{res['answer'].strip()}")
"""),
    ("code", """
# B: same context, naive prompt — no instruction to stay inside the sources.
from google.genai import types

ret = pipeline.retrieve(HALLU_Q, "cross_encoder", K)
context = "\\n\\n".join(f"[{i+1}] ({c['source']}) {c['text']}"
                       for i, c in enumerate(ret["chunks"]))
naive = (f"You are a biochemistry assistant. Some background passages:\\n\\n"
         f"{context}\\n\\nQuestion: {HALLU_Q}\\nAnswer it.")
out = embeddings.client().models.generate_content(
    model=config.GEN_MODEL, contents=naive,
    config=types.GenerateContentConfig(temperature=0.2))
print(f"--- B: naive prompt ---\\n{out.text.strip()}")
"""),
    ("markdown", """
### What is unsupported

Look at what retrieval actually returned: five chunks, all from `Gut_flora` and
`Lipopolysaccharide`, all in the `gut_fats` cluster. **Not one is about the
thyroid.** The retriever did its job correctly and honestly — it found what the
corpus has on gut endotoxin, and the corpus has nothing connecting that to
thyroid function, because the connection is a Ray Peat claim and these are
mainstream Wikipedia pages.

**Run A refuses, and refuses specifically.** It does not just say "I don't know":
it separates the question into its three components and says which the sources
cover and which they do not — no thyroid at all; "lipids" generally but never
polyunsaturated fats; endotoxin linked to obesity and insulin resistance, not to
thyroid regulation. That is the useful shape of a refusal, because it tells the
reader what would have to be added to the corpus to answer the question.

**Run B, given the identical five chunks, invents the whole chain.** It produces a
confident, well-organised, section-headed mechanism: omega-6 PUFA degrade tight
junction proteins (occludin, ZO-1) → LPS translocates → metabolic endotoxemia →
TLR4 / NF-κB activation → TNF-α, IL-1β, IL-6 → suppression of the 5'-deiodinases
DIO1 and DIO2 → less T4→T3 conversion.

Check that against the retrieved text. Occludin, ZO-1, TLR4, NF-κB, the specific
cytokines, DIO1, DIO2 — **none of these strings appear in any retrieved passage**.
Neither does "polyunsaturated". The passages support only that endotoxin from
gut bacteria participates in an inflammation-mediated pathway associated with
obesity and insulin resistance. Every mechanistic step that makes the answer an
answer came from the model's parametric knowledge, and it is delivered in the
register of settled biochemistry, with more specific detail than the real sources
contain.

The detail is what makes it dangerous. A vague hallucination invites doubt; this
one names enzymes and receptor pathways, which reads as evidence of grounding
rather than the absence of it. Note also what is *missing* from run B: citation
markers. The answer that is entirely unsupported is the one that stopped citing.

**On reproducibility.** An earlier execution of this same cell produced a milder
version — B declined in its main body, then appended a "Note:" volunteering the
same PUFA → endotoxin → reduced T4→T3 chain as outside knowledge. Same prompt,
same temperature, different severity. The hallucination is reliable in kind and
variable in degree, which is itself worth knowing: a single passing spot-check is
not evidence that a naive prompt is safe.

**What this does and does not show.** The grounding instruction is load-bearing —
same model, same context, same temperature, opposite behaviour. But it is a
mitigation, not a guarantee. And it is not a retrieval fix: section 4 showed
reranking only reorders the top-20, so no amount of retrieval tuning can supply a
passage the corpus never contained. For a corpus that deliberately does not share
the questioner's framing, refusal-with-explanation is the correct output, and it
has to be asked for explicitly.
"""),
]


NOTEBOOKS = {
    "01": ("01_chunking_experiments.ipynb", NB1),
    "02": ("02_similarity_metrics_and_failure_cases.ipynb", NB2),
}


def write(which: list[str], markdown_only: bool = False) -> None:
    """Write the named notebooks. With `markdown_only`, patch prose into an
    already-executed notebook instead of overwriting it — that keeps the stored
    outputs instead of forcing a re-run just to fix a sentence."""
    for key in which:
        name, cells = NOTEBOOKS[key]
        path = HERE / name
        if markdown_only and path.exists():
            doc = json.loads(path.read_text())
            assert len(doc["cells"]) == len(cells), f"{name}: cell count drifted"
            for i, (cell, (kind, src)) in enumerate(zip(doc["cells"], cells)):
                assert cell["cell_type"] == kind, f"{name}: cell {i} type drifted"
                if kind == "markdown":
                    cell["source"] = src.strip("\n").splitlines(keepends=True)
        else:
            doc = nb(cells)
        path.write_text(json.dumps(doc, indent=1))
        print(("patched " if markdown_only else "wrote ") + name)


if __name__ == "__main__":
    import sys

    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    write(args or list(NOTEBOOKS), markdown_only="--markdown-only" in sys.argv)
