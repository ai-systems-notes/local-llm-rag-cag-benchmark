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
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_texts(texts: list[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    # Documents are encoded without any prefix
    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype(np.float32)


def save_faiss_index(embeddings: np.ndarray) -> None:
    import faiss

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    chunks = load_chunks()
    embeddings = encode_texts([c["text"] for c in chunks], args.model)
    np.save(EMBEDDINGS_PATH, embeddings)
    print(f"Wrote {EMBEDDINGS_PATH} {embeddings.shape}")

    save_faiss_index(embeddings)
    print(f"Wrote {INDEX_PATH}")


if __name__ == "__main__":
    main()
