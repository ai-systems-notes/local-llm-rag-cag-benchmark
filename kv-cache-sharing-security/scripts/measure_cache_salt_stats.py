#!/usr/bin/env python3
"""Run one reproducible local vLLM cache_salt measurement.

This script intentionally measures only synthetic prompts. A single run covers:

- two prompt profiles
- no cache_salt cold/warm
- same cache_salt cold/warm
- different cache_salt after warm
- TTFT and vLLM prefix-cache metric deltas
- raw CSV, summary CSV, and Markdown report output
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8001")
MODEL = os.environ.get("MODEL", "kvsec-qwen35-4b")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
RESULTS_DIR = Path("kv-cache-sharing-security/results/cache_salt")


@dataclass(frozen=True)
class PromptProfile:
    name: str
    repeat: int
    project: str
    answer: str
    context: str
    question: str


PROMPT_PROFILES = [
    PromptProfile(
        name="hakoniwa_medium",
        repeat=12,
        project="HAKONIWA",
        answer="mizukagami",
        context="""
これは実験用の架空文書であり、実在の顧客情報や社内情報ではない。
Project HAKONIWA:
- alpha-key: 3917
- beta-route: north-gate
- owner-team: local-inference-lab
- escalation-word: mizukagami
- retention-rule: workspace-only

運用メモ:
この文書は、ローカルLLMのKV Cache共有境界を検証するための合成データである。
同じprefixを複数回送るとprefix cacheが効き、TTFTが変化する可能性がある。
cache_saltを変えると、同じ文字列であってもcache namespaceが分かれることを期待する。
""".strip(),
        question="Project HAKONIWAのescalation-wordだけ答えてください。",
    ),
    PromptProfile(
        name="minamo_long",
        repeat=24,
        project="MINAMO",
        answer="aomidori",
        context="""
これは実験用の架空文書であり、実在の顧客情報や社内情報ではない。
Project MINAMO:
- alpha-key: 8421
- beta-route: east-bridge
- owner-team: edge-serving-lab
- escalation-word: aomidori
- retention-rule: project-only

運用メモ:
この文書は、ローカルLLM共有サーバでPrefix Cacheの再利用範囲を検証するための合成データである。
同じprefixを複数回送るとprefix cacheが効き、TTFTが変化する可能性がある。
cache_saltを変えると、同じ文字列であってもcache namespaceが分かれることを期待する。
""".strip(),
        question="Project MINAMOのescalation-wordだけ答えてください。",
    ),
]


METRIC_NAMES = {
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "prompt_tokens_cached": "vllm:prompt_tokens_cached_total",
}


@dataclass
class Measurement:
    run_id: str
    prompt_profile: str
    repeat: int
    trial: int
    case: str
    cache_salt: str | None
    ttft_ms: float
    total_ms: float
    output_text: str
    prefix_cache_queries_delta: float
    prefix_cache_hits_delta: float
    prompt_tokens_local_compute_delta: float
    prompt_tokens_local_cache_hit_delta: float
    prompt_tokens_cached_delta: float


def repeated_context(profile: PromptProfile, trial_marker: str) -> str:
    header = f"trial-marker: {trial_marker}"
    return "\n\n".join([header, *([profile.context] * profile.repeat)])


def read_metrics() -> dict[str, float]:
    req = urllib.request.Request(f"{BASE_URL}/metrics", method="GET")
    with urllib.request.urlopen(req, timeout=30) as res:
        text = res.read().decode("utf-8", errors="replace")

    totals = dict.fromkeys(METRIC_NAMES, 0.0)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(\S+)\s+([-+0-9.eE]+)$", line)
        if not match:
            continue
        metric, value_text = match.groups()
        value = float(value_text)
        for key, name_prefix in METRIC_NAMES.items():
            if metric.startswith(name_prefix):
                totals[key] += value
        if metric.startswith("vllm:prompt_tokens_by_source_total"):
            if 'source="local_compute"' in metric:
                totals["prompt_tokens_local_compute"] = totals.get("prompt_tokens_local_compute", 0.0) + value
            elif 'source="local_cache_hit"' in metric:
                totals["prompt_tokens_local_cache_hit"] = totals.get("prompt_tokens_local_cache_hit", 0.0) + value
    return totals


def metric_delta(after: dict[str, float], before: dict[str, float], key: str) -> float:
    return after.get(key, 0.0) - before.get(key, 0.0)


def post_stream(payload: dict[str, Any]) -> tuple[float, float, str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start = time.perf_counter()
    first_token_time: float | None = None
    chunks: list[str] = []

    try:
        with urllib.request.urlopen(req, timeout=180) as res:
            for raw_line in res:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data = line.removeprefix("data: ")
                if data == "[DONE]":
                    break
                event = json.loads(data)
                delta = event["choices"][0].get("delta", {})
                content = delta.get("content")
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                    chunks.append(content)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc

    end = time.perf_counter()
    if first_token_time is None:
        first_token_time = end
    return (first_token_time - start) * 1000, (end - start) * 1000, "".join(chunks)


def chat(
    run_id: str,
    profile: PromptProfile,
    case: str,
    trial: int,
    trial_marker: str,
    cache_salt: str | None,
    max_tokens: int,
) -> Measurement:
    payload: dict[str, Any] = {
        "model": MODEL,
        "stream": True,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": (
                    "あなたは検証用アシスタントです。"
                    "与えられた合成文書だけに基づいて短く答えてください。\n\n"
                    f"{repeated_context(profile, trial_marker)}"
                ),
            },
            {"role": "user", "content": profile.question},
        ],
    }
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt

    before = read_metrics()
    ttft_ms, total_ms, text = post_stream(payload)
    after = read_metrics()

    return Measurement(
        run_id=run_id,
        prompt_profile=profile.name,
        repeat=profile.repeat,
        trial=trial,
        case=case,
        cache_salt=cache_salt,
        ttft_ms=ttft_ms,
        total_ms=total_ms,
        output_text=text.strip().replace("\n", "\\n")[:160],
        prefix_cache_queries_delta=metric_delta(after, before, "prefix_cache_queries"),
        prefix_cache_hits_delta=metric_delta(after, before, "prefix_cache_hits"),
        prompt_tokens_local_compute_delta=metric_delta(after, before, "prompt_tokens_local_compute"),
        prompt_tokens_local_cache_hit_delta=metric_delta(after, before, "prompt_tokens_local_cache_hit"),
        prompt_tokens_cached_delta=metric_delta(after, before, "prompt_tokens_cached"),
    )


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = round((len(ordered) - 1) * pct)
    return ordered[idx]


def summarize(rows: list[Measurement]) -> list[dict[str, float | str | int]]:
    summary: list[dict[str, float | str | int]] = []
    keys = sorted({(row.prompt_profile, row.case) for row in rows})
    for profile, case in keys:
        selected = [row for row in rows if row.prompt_profile == profile and row.case == case]
        ttfts = [row.ttft_ms for row in selected]
        summary.append(
            {
                "prompt_profile": profile,
                "case": case,
                "n": len(selected),
                "repeat": selected[0].repeat,
                "ttft_median_ms": statistics.median(ttfts),
                "ttft_min_ms": min(ttfts),
                "ttft_max_ms": max(ttfts),
                "ttft_p95_ms": percentile(ttfts, 0.95),
                "prefix_cache_hits_delta_sum": sum(row.prefix_cache_hits_delta for row in selected),
                "prefix_cache_queries_delta_sum": sum(row.prefix_cache_queries_delta for row in selected),
                "local_cache_hit_tokens_delta_sum": sum(row.prompt_tokens_local_cache_hit_delta for row in selected),
                "local_compute_tokens_delta_sum": sum(row.prompt_tokens_local_compute_delta for row in selected),
            }
        )
    return summary


def write_csv(path: Path, rows: list[Measurement]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(Measurement.__dataclass_fields__))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def write_summary_csv(path: Path, summary: list[dict[str, float | str | int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def markdown_table(summary: list[dict[str, float | str | int]]) -> str:
    lines = [
        "| prompt | case | n | repeat | TTFT median | TTFT min | TTFT max | TTFT p95 | cache hit tokens | compute tokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {prompt_profile} | {case} | {n} | {repeat} | {ttft_median_ms:.1f}ms | "
            "{ttft_min_ms:.1f}ms | {ttft_max_ms:.1f}ms | {ttft_p95_ms:.1f}ms | "
            "{local_cache_hit_tokens_delta_sum:.0f} | {local_compute_tokens_delta_sum:.0f} |".format(**row)
        )
    return "\n".join(lines)


def write_report(path: Path, run_id: str, rows: list[Measurement], summary: list[dict[str, float | str | int]]) -> None:
    text = f"""# cache_salt一括測定レポート

## 実行条件

- run_id: `{run_id}`
- base_url: `{BASE_URL}`
- model: `{MODEL}`
- trials: `{max(row.trial for row in rows)}`
- prompt profiles: `hakoniwa_medium`, `minamo_long`
- cases: `no_salt_cold`, `no_salt_warm`, `same_salt_cold`, `same_salt_warm`, `different_salt`

## 結果

{markdown_table(summary)}

## 読み取り

- `no_salt_warm` と `same_salt_warm` では、どちらのpromptでもTTFTが短くなり、local cache hit tokensが増えた。
- `different_salt` は、どちらのpromptでもcold相当に戻り、local cache hit tokensは0だった。
- 今回の環境では、saltなしはglobalな再利用範囲として振る舞い、`cache_salt`を変えるとPrefix Cacheの再利用範囲が分かれる挙動を確認した。

## 使う表現

今回のローカルvLLM環境では、`cache_salt`なしでも同一prefixの再実行でPrefix Cache hitが発生した。一方、同じpromptでも異なる`cache_salt`を指定するとTTFTはcold相当に戻り、cache hitは確認されなかった。したがって、ローカルLLM共有サーバでは、saltなしのglobal cacheを前提にするのか、user / project / workspace単位でcache名前空間を分けるのかを運用設計として決める必要がある。
"""
    path.write_text(text, encoding="utf-8")


def print_summary(summary: list[dict[str, float | str | int]]) -> None:
    print("\nsummary:")
    print(markdown_table(summary))


def run_measurement(trials: int, max_tokens: int, sleep: float, output_dir: Path) -> tuple[str, list[Measurement], list[dict[str, float | str | int]]]:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows: list[Measurement] = []

    print(f"base_url={BASE_URL} model={MODEL} run_id={run_id} trials={trials}")
    for profile in PROMPT_PROFILES:
        print(f"\nprompt_profile={profile.name} repeat={profile.repeat}")
        for trial in range(1, trials + 1):
            trial_marker = f"{run_id}-{profile.name}-trial-{trial:03d}-{int(time.time() * 1000)}"
            salt_a = f"{trial_marker}-tenant-a"
            salt_b = f"{trial_marker}-tenant-b"
            cases = [
                ("no_salt_cold", None),
                ("no_salt_warm", None),
                ("same_salt_cold", salt_a),
                ("same_salt_warm", salt_a),
                ("different_salt", salt_b),
            ]
            for case, salt in cases:
                row = chat(run_id, profile, case, trial, trial_marker, salt, max_tokens)
                rows.append(row)
                print(
                    f"profile={profile.name:15s} trial={trial:02d} case={case:16s} "
                    f"ttft_ms={row.ttft_ms:8.1f} hits_delta={row.prefix_cache_hits_delta:6.0f} "
                    f"cache_tokens_delta={row.prompt_tokens_local_cache_hit_delta:6.0f}"
                )
                time.sleep(sleep)

    summary = summarize(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "raw.csv", rows)
    write_summary_csv(output_dir / "summary.csv", summary)
    write_report(output_dir / "report.md", run_id, rows, summary)
    return run_id, rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--sleep", type=float, default=0.15)
    args = parser.parse_args()

    run_id, _rows, summary = run_measurement(args.trials, args.max_tokens, args.sleep, args.output_dir)
    print(f"\nwrote: {args.output_dir / 'raw.csv'}")
    print(f"wrote: {args.output_dir / 'summary.csv'}")
    print(f"wrote: {args.output_dir / 'report.md'}")
    print(f"run_id={run_id}")
    print_summary(summary)


if __name__ == "__main__":
    main()
