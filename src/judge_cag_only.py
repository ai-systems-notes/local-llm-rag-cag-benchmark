"""CAG-only judge: score one cag_results jsonl's cag_answer with Gemini.

KV dtype 実験用。baseline と fp8 を別々に採点して比較する。
使い方:
  .venv/bin/python src/judge_cag_only.py results/cag_kv_baseline.jsonl
  .venv/bin/python src/judge_cag_only.py results/cag_kv_fp8.jsonl
出力: 入力名に .judged.jsonl を付けたファイル + 標準出力に avg/by-type。
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
JUDGE_MODEL = "gemini-3.1-flash-lite"

# judge_run.py と同一プロンプト（採点基準を揃えるため）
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


def judge_answer(client, question, qtype, gold, answer):
    prompt = JUDGE_PROMPT.format(qtype=qtype, question=question, gold=gold, answer=answer)
    for attempt in range(6):
        try:
            resp = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=prompt,
                config={"temperature": 0.0, "response_mime_type": "application/json"},
            )
            return json.loads(resp.text)
        except Exception as e:
            if attempt == 5:
                return {"score": -1, "reason": f"error: {e}"}
            # 429(レート制限)は長めに待つ
            wait = 20 if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) else 3
            time.sleep(wait)


def main():
    in_path = Path(sys.argv[1])
    records = []
    with in_path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("_type") == "summary":
                continue
            records.append(r)

    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    out = []
    for i, r in enumerate(records, 1):
        j = judge_answer(client, r["question"], r["type"], r["gold_answer"], r["cag_answer"])
        out.append({**r, "cag_score": j["score"], "cag_reason": j["reason"]})
        print(f"[{i}/{len(records)}] {r['id']} score={j['score']}", flush=True)
        time.sleep(4)  # 無料枠レート制限(約15 RPM)対策

    scores = [r["cag_score"] for r in out if r["cag_score"] >= 0]
    by_type = {}
    for r in out:
        if r["cag_score"] < 0:
            continue
        by_type.setdefault(r["type"], []).append(r["cag_score"])
    type_summary = {t: round(sum(v) / len(v), 3) for t, v in by_type.items()}
    avg = round(sum(scores) / len(scores), 3)

    out_path = in_path.with_suffix(".judged.jsonl")
    with out_path.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(json.dumps({"_type": "summary", "n": len(scores), "cag_avg_score": avg,
                            "by_type": type_summary}, ensure_ascii=False) + "\n")

    print(f"\n=== {in_path.name} ===")
    print(f"CAG avg: {avg:.3f} / 2.0   (n={len(scores)})")
    for t, v in sorted(type_summary.items()):
        print(f"  {t:<10} {v:.2f}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
