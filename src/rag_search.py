from __future__ import annotations

import argparse
import os
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
INDEX_PATH = DATA_DIR / "index.faiss"
DEFAULT_MODEL = "cl-nagoya/ruri-v3-310m"
# ruri-v3 requires this prefix for query vectors (not for document vectors)
QUERY_PREFIX = "クエリ: "
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_query(model_name: str, query: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vec = model.encode(
        [QUERY_PREFIX + query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vec.astype(np.float32)


def search(query_vector: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    index = faiss.read_index(str(INDEX_PATH))
    scores, indices = index.search(query_vector, top_k)
    return scores[0], indices[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    chunks = load_chunks()
    query_vector = encode_query(args.model, args.query)
    scores, indices = search(query_vector, args.top_k)

    print(json.dumps({"query": args.query, "top_k": args.top_k}, ensure_ascii=False))
    for rank, (score, idx) in enumerate(zip(scores, indices), start=1):
        chunk = chunks[int(idx)]
        print(json.dumps({
            "rank": rank,
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "char_start": chunk["char_start"],
            "char_end": chunk["char_end"],
            "text": chunk["text"],
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
