"""Step 2 — sentence-aware chunking of the raw corpus.

Run: python -m chunking
"""
import json
import re

import config

# Wikipedia extracts end with sections that are pure noise for retrieval.
DROP_SECTIONS = re.compile(
    r"^==+\s*(References|External links|See also|Further reading|Notes|"
    r"Bibliography|Sources|Citations)\s*==+\s*$",
    re.IGNORECASE | re.MULTILINE,
)
# Split after . ! ? when followed by whitespace + an uppercase/digit start.
# Guarded against the usual abbreviations so "e.g. foo" stays one sentence.
_ABBREV = r"(?<!\be\.g)(?<!\bi\.e)(?<!\bcf)(?<!\bvs)(?<!\bapprox)(?<!\bFig)(?<!\bNo)"
SENT_SPLIT = re.compile(rf"{_ABBREV}(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[str]:
    """Split into sentences; section headings become their own 'sentence'."""
    out: list[str] = []
    for block in text.split("\n"):
        block = block.strip()
        if not block:
            continue
        out.extend(s.strip() for s in SENT_SPLIT.split(block) if s.strip())
    return out


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Group whole sentences into ~chunk_size-char chunks with ~overlap-char carry-over.

    Sentences are never cut mid-way; a single sentence longer than chunk_size
    becomes its own oversized chunk rather than being truncated.
    """
    sentences = split_sentences(text)
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for sent in sentences:
        if cur and cur_len + len(sent) + 1 > chunk_size:
            chunks.append(" ".join(cur))
            # carry back the trailing sentences worth ~`overlap` chars
            carry: list[str] = []
            carry_len = 0
            for s in reversed(cur):
                if carry_len >= overlap:
                    break
                carry.insert(0, s)
                carry_len += len(s) + 1
            # never let the carry be the entire chunk, that would not advance
            if len(carry) == len(cur):
                carry = carry[1:]
            cur, cur_len = carry, sum(len(s) + 1 for s in carry)
        cur.append(sent)
        cur_len += len(sent) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks(
    chunk_size: int | None = None,
    overlap: int | None = None,
    out_path=None,
) -> list[dict]:
    """Chunk everything in data/raw/ and write chunks.jsonl ({id, source, text})."""
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP
    out_path = out_path or config.CHUNKS_PATH

    records: list[dict] = []
    for path in sorted(config.RAW_DIR.glob("*.txt")):
        source = path.stem
        text = DROP_SECTIONS.split(path.read_text(encoding="utf-8"))[0]
        for i, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            records.append(
                {
                    "id": f"{source}::{i}",
                    "source": source,
                    "cluster": config.CLUSTER_OF.get(source, "unknown"),
                    "text": chunk,
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def load_chunks(path=None) -> list[dict]:
    path = path or config.CHUNKS_PATH
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _self_check() -> None:
    text = (
        "Cortisol is a steroid hormone. It is produced in the adrenal cortex. "
        "Levels peak in the morning, e.g. around 8 a.m. for most adults. "
        "The HPA axis regulates its release. Chronic stress flattens the rhythm."
    )
    assert len(split_sentences(text)) == 5, split_sentences(text)

    chunks = chunk_text(text, chunk_size=80, overlap=30)
    assert len(chunks) > 1, "should split"
    assert all(c.strip() for c in chunks)
    # no sentence was cut in half: every chunk ends on terminal punctuation
    assert all(c.rstrip()[-1] in ".!?" for c in chunks), chunks
    # overlap actually overlaps
    assert any(chunks[0].split(". ")[-1][:20] in chunks[1] for _ in [0]), chunks

    # a sentence longer than chunk_size survives whole
    long = "A" * 200 + "."
    assert chunk_text(long, chunk_size=50, overlap=10) == [long]

    # zero overlap must still terminate
    assert len(chunk_text(text, chunk_size=40, overlap=0)) >= 4
    print("chunking self-check ok")


if __name__ == "__main__":
    _self_check()
    recs = build_chunks()
    sizes = [len(r["text"]) for r in recs]
    print(
        f"{len(recs)} chunks from {len(set(r['source'] for r in recs))} pages "
        f"→ {config.CHUNKS_PATH}"
    )
    if sizes:
        print(f"chars/chunk: min {min(sizes)}, mean {sum(sizes)//len(sizes)}, max {max(sizes)}")
