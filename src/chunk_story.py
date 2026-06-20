"""
Semantic chunking with cl-nagoya/ruri-v3-310m.

Algorithm:
  1. Split story into sentences at Japanese punctuation boundaries.
  2. Treat paragraph/chapter breaks as forced split points.
  3. Embed sentences with ruri-v3-310m.
  4. Compute cosine similarity between adjacent sentences.
  5. Mark semantic breakpoints where similarity < 25th-percentile.
  6. Greedily merge sentences into chunks targeting TARGET_CHARS.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
STORY_PATH = DATA_DIR / "story.md"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))

MODEL_NAME = "cl-nagoya/ruri-v3-310m"
TARGET_CHARS = 256
PERCENTILE = 25


def split_sentences(text: str) -> list[tuple[str, bool]]:
    """Return (sentence, forced_break_after) pairs.

    forced_break_after=True when the sentence ends a paragraph or chapter header,
    meaning we must NOT merge it with the next sentence.
    """
    results: list[tuple[str, bool]] = []
    # Split on blank lines first (paragraph/chapter boundaries)
    blocks = re.split(r"\n\n+", text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        # Chapter/title headers → keep as-is, force break after
        if block.startswith("#"):
            results.append((block, True))
            continue
        # Split block into sentences at 。！？
        parts = re.split(r"(?<=[。！？])", block)
        parts = [p.strip() for p in parts if p.strip()]
        for i, part in enumerate(parts):
            is_last_in_block = i == len(parts) - 1
            results.append((part, is_last_in_block))
    return results


def embed(sentences: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    vecs = model.encode(sentences, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return vecs.astype(np.float32)


def build_chunks(
    items: list[tuple[str, bool]],
    embeddings: np.ndarray,
    target: int,
) -> list[dict]:
    sentences = [s for s, _ in items]
    forced = [f for _, f in items]
    n = len(sentences)

    # Cosine similarities between adjacent sentences
    sims: list[float] = []
    for i in range(n - 1):
        sims.append(float(np.dot(embeddings[i], embeddings[i + 1])))

    # Semantic breakpoint threshold
    threshold = float(np.percentile(sims, PERCENTILE)) if sims else 1.0

    chunks: list[dict] = []
    cur_texts: list[str] = []
    cur_start = 0  # character offset in original text (approximated)
    char_pos = 0

    def flush(end_pos: int) -> None:
        if not cur_texts:
            return
        text = " ".join(cur_texts)
        chunks.append(
            {
                "chunk_id": f"chunk_{len(chunks) + 1:03d}",
                "text": text,
                "char_start": cur_start,
                "char_end": end_pos,
            }
        )

    for i, sent in enumerate(sentences):
        if not cur_texts:
            cur_start = char_pos

        cur_texts.append(sent)
        char_pos += len(sent) + 1  # +1 for space/newline

        cur_len = sum(len(t) for t in cur_texts)
        is_last = i == n - 1
        must_break = forced[i]

        semantic_break = i < len(sims) and sims[i] < threshold
        size_break = cur_len >= target * 1.5

        if is_last or must_break or (semantic_break and cur_len >= target * 0.5) or size_break:
            flush(char_pos)
            cur_texts = []

    flush(char_pos)
    return chunks


def main() -> None:
    text = STORY_PATH.read_text(encoding="utf-8")
    items = split_sentences(text)
    sentences = [s for s, _ in items]

    print(f"Sentences: {len(sentences)}")
    embeddings = embed(sentences)

    chunks = build_chunks(items, embeddings, TARGET_CHARS)

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    print(f"Wrote {CHUNKS_PATH} ({len(chunks)} chunks)")
    for c in chunks:
        print(f"  {c['chunk_id']}  {len(c['text'])} chars  {c['text'][:40]}…")


if __name__ == "__main__":
    main()
