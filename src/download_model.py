"""Download cl-nagoya/ruri-v3-310m to the local cache."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))

MODEL_NAME = "cl-nagoya/ruri-v3-310m"


def main() -> None:
    from sentence_transformers import SentenceTransformer

    print(f"Downloading {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    # Smoke test
    vec = model.encode(["テスト"], normalize_embeddings=True)
    print(f"OK  dim={vec.shape[1]}  cache={os.environ['HF_HOME']}")


if __name__ == "__main__":
    main()
