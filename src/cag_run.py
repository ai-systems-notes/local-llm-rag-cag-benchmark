"""CAG inference: full story in system prompt, vLLM prefix cache reused per question."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
STORY_PATH = DATA_DIR / "story.md"
QUESTIONS_PATH = DATA_DIR / "questions.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"

LLM_BASE_URL = "http://localhost:8000/v1"
LLM_MODEL = "RedHatAI/Qwen3.5-4B-FP8-dynamic"

SYSTEM_PROMPT_TEMPLATE = (
    "あなたは以下の物語についての質問に答えるアシスタントです。"
    "物語の内容だけを根拠にして、日本語で簡潔に答えてください。"
    "物語に記載のない情報は「記載なし」と答えてください。\n\n"
    "【物語】\n{story}"
)


def load_story() -> str:
    return STORY_PATH.read_text(encoding="utf-8")


def load_questions() -> list[dict]:
    with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def call_llm(system: str, question: str, client) -> tuple[str, float, float, int, int]:
    """Returns (answer, ttft_sec, total_sec, prompt_tokens, completion_tokens)."""
    t0 = time.perf_counter()
    t_first: float | None = None
    parts: list[str] = []
    prompt_tokens = completion_tokens = 0

    stream = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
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


def run_cag(questions: list[dict], system: str, client) -> list[dict]:
    records = []
    total = len(questions)
    for i, q in enumerate(questions, start=1):
        cache_status = "miss" if i == 1 else "hit"
        print(f"[{i}/{total}] {q['id']} ({cache_status}) ...", end=" ", flush=True)
        answer, ttft_sec, llm_sec, prompt_tokens, completion_tokens = call_llm(system, q["question"], client)
        decode_sec = llm_sec - ttft_sec
        records.append(
            {
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "gold_answer": q["answer"],
                "cag_answer": answer,
                "cache_status": cache_status,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "ttft_sec": round(ttft_sec, 3),
                "decode_sec": round(decode_sec, 3),
                "llm_sec": round(llm_sec, 3),
                "total_sec": round(llm_sec, 3),
            }
        )
        print(f"ttft={ttft_sec:.2f}s dec={decode_sec:.2f}s ptok={prompt_tokens} ctok={completion_tokens}  → {answer[:30]}")
    return records


def _summary(records: list[dict]) -> dict:
    n = len(records)
    hits = [r for r in records if r["cache_status"] == "hit"]
    misses = [r for r in records if r["cache_status"] == "miss"]
    return {
        "_type": "summary",
        "method": "cag",
        "n_questions": n,
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in records) / n, 1),
        "avg_completion_tokens": round(sum(r["completion_tokens"] for r in records) / n, 1),
        "avg_ttft_sec": round(sum(r["ttft_sec"] for r in records) / n, 3),
        "avg_decode_sec": round(sum(r["decode_sec"] for r in records) / n, 3),
        "avg_llm_sec": round(sum(r["llm_sec"] for r in records) / n, 3),
        "avg_total_sec": round(sum(r["total_sec"] for r in records) / n, 3),
        "avg_ttft_sec_cache_miss": round(sum(r["ttft_sec"] for r in misses) / len(misses), 3) if misses else None,
        "avg_ttft_sec_cache_hit": round(sum(r["ttft_sec"] for r in hits) / len(hits), 3) if hits else None,
        "total_elapsed_sec": round(sum(r["total_sec"] for r in records), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--question-ids", nargs="*", help="Run subset of questions, e.g. q001 q002")
    parser.add_argument("--out", default=None)
    parser.add_argument("--warmup", action="store_true", help="Send a dummy request first to warm up prefix cache")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else RESULTS_DIR / "cag_results.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    from openai import OpenAI
    client = OpenAI(base_url=LLM_BASE_URL, api_key="dummy")

    story = load_story()
    system = SYSTEM_PROMPT_TEMPLATE.format(story=story)
    print(f"Story length: {len(story)} chars")
    print(f"System prompt length: {len(system)} chars")

    questions = load_questions()
    if args.question_ids:
        ids = set(args.question_ids)
        questions = [q for q in questions if q["id"] in ids]
        if not questions:
            print(f"No questions matched: {args.question_ids}", file=sys.stderr)
            sys.exit(1)

    if args.warmup:
        print("Warming up prefix cache...")
        _, _, t, _, _ = call_llm(system, "物語の舞台はどこですか？", client)
        print(f"Warmup done ({t:.2f}s) — prefix cache loaded")

    print(f"Running CAG on {len(questions)} questions")
    records = run_cag(questions, system, client)

    summary = _summary(records)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(f"\nWrote {out_path}  ({len(records)} records + 1 summary)")
    print(f"cache miss ttft={summary['avg_ttft_sec_cache_miss']}s  hit ttft={summary['avg_ttft_sec_cache_hit']}s  avg total={summary['avg_total_sec']}s/question")


if __name__ == "__main__":
    main()
