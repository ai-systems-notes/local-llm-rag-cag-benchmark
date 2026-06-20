"""RAG inference: retrieve relevant chunks, then answer with vLLM."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
INDEX_PATH = DATA_DIR / "index.faiss"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_EMBED_MODEL = "cl-nagoya/ruri-v3-310m"
QUERY_PREFIX = "クエリ: "
LLM_BASE_URL = "http://localhost:8000/v1"
LLM_MODEL = "RedHatAI/Qwen3.5-4B-FP8-dynamic"

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_questions() -> list[dict]:
    with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_retriever(embed_model_name: str):
    from sentence_transformers import SentenceTransformer
    import faiss

    model = SentenceTransformer(embed_model_name, device="cpu")
    index = faiss.read_index(str(INDEX_PATH))
    chunks = load_chunks()
    return model, index, chunks


def retrieve(model, index, chunks: list[dict], query: str, top_k: int) -> list[dict]:
    vec = model.encode(
        [QUERY_PREFIX + query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    scores, indices = index.search(vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        c = chunks[int(idx)].copy()
        c["score"] = float(score)
        results.append(c)
    return results


def build_prompt(question: str, context_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[チャンク{i+1}]\n{c['text']}" for i, c in enumerate(context_chunks)
    )
    return (
        "以下の文章を参考にして、質問に日本語で簡潔に答えてください。\n\n"
        f"【参考文章】\n{context}\n\n"
        f"【質問】\n{question}\n\n"
        "【回答】"
    )


def call_llm(prompt: str, client) -> tuple[str, float, float, int, int]:
    """Returns (answer, ttft_sec, total_sec, prompt_tokens, completion_tokens)."""
    t0 = time.perf_counter()
    t_first: float | None = None
    parts: list[str] = []
    prompt_tokens = completion_tokens = 0

    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if t_first is None:
                t_first = time.perf_counter()
            parts.append(chunk.choices[0].delta.content)
        if chunk.usage:
            prompt_tokens = chunk.usage.prompt_tokens
            completion_tokens = chunk.usage.completion_tokens

    total_sec = time.perf_counter() - t0
    ttft_sec = (t_first - t0) if t_first is not None else total_sec
    return "".join(parts).strip(), ttft_sec, total_sec, prompt_tokens, completion_tokens


def run_rag(
    questions: list[dict],
    model,
    index,
    chunks: list[dict],
    client,
    top_k: int,
) -> list[dict]:
    records = []
    total = len(questions)
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{total}] {q['id']} ...", end=" ", flush=True)

        t_retrieval_start = time.perf_counter()
        retrieved = retrieve(model, index, chunks, q["question"], top_k)
        retrieval_sec = time.perf_counter() - t_retrieval_start

        prompt = build_prompt(q["question"], retrieved)
        answer, ttft_sec, llm_sec, prompt_tokens, completion_tokens = call_llm(prompt, client)
        decode_sec = llm_sec - ttft_sec
        total_sec = retrieval_sec + llm_sec

        records.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "gold_answer": q["answer"],
                "rag_answer": answer,
                "retrieved_chunks": [c["chunk_id"] for c in retrieved],
                "top_scores": [round(c["score"], 4) for c in retrieved],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "retrieval_sec": round(retrieval_sec, 3),
                "ttft_sec": round(ttft_sec, 3),
                "decode_sec": round(decode_sec, 3),
                "llm_sec": round(llm_sec, 3),
                "total_sec": round(total_sec, 3),
            }
        )
        print(f"ret={retrieval_sec:.2f}s ttft={ttft_sec:.2f}s dec={decode_sec:.2f}s ptok={prompt_tokens} ctok={completion_tokens}  → {answer[:30]}")
    return records


def _summary(records: list[dict]) -> dict:
    n = len(records)
    return {
        "_type": "summary",
        "method": "rag",
        "n_questions": n,
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in records) / n, 1),
        "avg_completion_tokens": round(sum(r["completion_tokens"] for r in records) / n, 1),
        "avg_retrieval_sec": round(sum(r["retrieval_sec"] for r in records) / n, 3),
        "avg_ttft_sec": round(sum(r["ttft_sec"] for r in records) / n, 3),
        "avg_decode_sec": round(sum(r["decode_sec"] for r in records) / n, 3),
        "avg_llm_sec": round(sum(r["llm_sec"] for r in records) / n, 3),
        "avg_total_sec": round(sum(r["total_sec"] for r in records) / n, 3),
        "total_elapsed_sec": round(sum(r["total_sec"] for r in records), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--question-ids", nargs="*", help="Run subset of questions, e.g. q001 q002")
    parser.add_argument("--out", default=None, help="Output JSONL path (default: results/rag_results.jsonl)")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else RESULTS_DIR / "rag_results.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from openai import OpenAI
    client = OpenAI(base_url=LLM_BASE_URL, api_key="dummy")

    print(f"Loading embedding model: {args.embed_model}")
    model, index, chunks = build_retriever(args.embed_model)

    questions = load_questions()
    if args.question_ids:
        ids = set(args.question_ids)
        questions = [q for q in questions if q["id"] in ids]
        if not questions:
            print(f"No questions matched: {args.question_ids}", file=sys.stderr)
            sys.exit(1)

    print(f"Running RAG on {len(questions)} questions (top_k={args.top_k})")
    records = run_rag(questions, model, index, chunks, client, args.top_k)

    summary = _summary(records)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(f"\nWrote {out_path}  ({len(records)} records + 1 summary)")
    print(f"avg retrieval={summary['avg_retrieval_sec']}s  llm={summary['avg_llm_sec']}s  total={summary['avg_total_sec']}s/question")


if __name__ == "__main__":
    main()
