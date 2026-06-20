"""LLM-as-a-Judge: evaluate RAG and CAG answers using Gemini."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
RAG_RESULTS = RESULTS_DIR / "rag_results.jsonl"
CAG_RESULTS = RESULTS_DIR / "cag_results.jsonl"

JUDGE_MODEL = "gemini-3.1-flash-lite"

JUDGE_PROMPT = """\
あなたは採点者です。以下の質問・正解・回答を見て、回答の正確さを採点してください。

【質問タイプ】{qtype}
【質問】{question}
【正解】{gold}
【採点対象の回答】{answer}

採点基準:
- 2点: 正解と実質的に一致している（表現が異なっても意味が同じならOK）
- 1点: 部分的に正しい（正しい情報を含むが不完全、または余分な誤情報も含む）
- 0点: 不正解（間違い、または「unknown」タイプで「記載なし」と答えるべきところを答えた、もしくはその逆）

注意: unknownタイプは物語に情報がない質問です。「記載なし」「わからない」等の回答が正解です。

必ずJSON形式のみで回答してください:
{{"score": <0|1|2>, "reason": "<採点理由を1文で>"}}"""


def load_results(path: Path, answer_key: str) -> dict[str, dict]:
    records = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("_type") == "summary":
                continue
            records[r["id"]] = r
    return records


def judge_answer(client, question: str, qtype: str, gold: str, answer: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        qtype=qtype, question=question, gold=gold, answer=answer
    )
    for attempt in range(3):
        try:
            resp = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=prompt,
                config={"temperature": 0.0, "response_mime_type": "application/json"},
            )
            return json.loads(resp.text)
        except Exception as e:
            if attempt == 2:
                return {"score": -1, "reason": f"error: {e}"}
            time.sleep(2)


def run_judge(rag_records: dict, cag_records: dict, client) -> list[dict]:
    results = []
    ids = sorted(rag_records.keys())
    total = len(ids)
    for i, qid in enumerate(ids, start=1):
        rag = rag_records[qid]
        cag = cag_records[qid]
        print(f"[{i}/{total}] {qid} ...", end=" ", flush=True)

        rag_j = judge_answer(client, rag["question"], rag["type"], rag["gold_answer"], rag["rag_answer"])
        cag_j = judge_answer(client, cag["question"], cag["type"], cag["gold_answer"], cag["cag_answer"])

        results.append({
            "id": qid,
            "type": rag["type"],
            "question": rag["question"],
            "gold_answer": rag["gold_answer"],
            "rag_answer": rag["rag_answer"],
            "cag_answer": cag["cag_answer"],
            "rag_score": rag_j["score"],
            "cag_score": cag_j["score"],
            "rag_reason": rag_j["reason"],
            "cag_reason": cag_j["reason"],
        })
        print(f"RAG={rag_j['score']} CAG={cag_j['score']}")
    return results


def _summary(results: list[dict]) -> dict:
    n = len(results)
    rag_scores = [r["rag_score"] for r in results if r["rag_score"] >= 0]
    cag_scores = [r["cag_score"] for r in results if r["cag_score"] >= 0]

    by_type: dict[str, dict] = {}
    for r in results:
        t = r["type"]
        if t not in by_type:
            by_type[t] = {"rag": [], "cag": []}
        if r["rag_score"] >= 0:
            by_type[t]["rag"].append(r["rag_score"])
        if r["cag_score"] >= 0:
            by_type[t]["cag"].append(r["cag_score"])

    type_summary = {}
    for t, v in by_type.items():
        n_t = len(v["rag"])
        type_summary[t] = {
            "n": n_t,
            "rag_avg": round(sum(v["rag"]) / n_t, 3) if n_t else None,
            "cag_avg": round(sum(v["cag"]) / n_t, 3) if n_t else None,
        }

    return {
        "_type": "summary",
        "n_questions": n,
        "rag_avg_score": round(sum(rag_scores) / len(rag_scores), 3),
        "cag_avg_score": round(sum(cag_scores) / len(cag_scores), 3),
        "rag_max": 2,
        "by_type": type_summary,
    }


def main() -> None:
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not set")

    client = genai.Client(api_key=api_key)

    rag_records = load_results(RAG_RESULTS, "rag_answer")
    cag_records = load_results(CAG_RESULTS, "cag_answer")

    out_path = RESULTS_DIR / "judge_results.jsonl"
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Evaluating {len(rag_records)} questions (RAG + CAG each)")

    results = run_judge(rag_records, cag_records, client)
    summary = _summary(results)

    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")

    print(f"\nWrote {out_path}")
    print(f"\n=== 結果サマリー ===")
    print(f"RAG avg: {summary['rag_avg_score']:.3f} / 2.0")
    print(f"CAG avg: {summary['cag_avg_score']:.3f} / 2.0")
    print(f"\nタイプ別:")
    for t, v in summary["by_type"].items():
        print(f"  {t:<10}  n={v['n']}  RAG={v['rag_avg']:.2f}  CAG={v['cag_avg']:.2f}")


if __name__ == "__main__":
    main()
