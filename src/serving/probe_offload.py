"""CPU KV オフロード（SimpleCPUOffloadConnector）の計測プローブ。

cold / GPU プレフィックスヒット / evict / CPU 復元 の各段階で TTFT 近似（総時間）と
Prometheus `/metrics` の出所メトリクス（GPU ヒット・外部ヒット・prompt_tokens_by_source）を実測する。

前提:
  - `docker/start_vllm_offload.sh` で vLLM を起動しておく（http://localhost:8000）。
  - 計測は vLLM 0.21.1rc1.dev243+ga5bbd81e2（vllm/vllm-openai:nightly）で確認。

使い方:
  # GDN ハイブリッド（既定）: 起動・オフロード・GPU ヒットまでは動くが CPU 復元は塞がれ engine が落ちる
  .venv/bin/python src/serving/probe_offload.py

  # dense 対照: CPU 復元まで動く（サーバも MODEL=RedHatAI/Qwen3-4B-FP8-dynamic で起動しておくこと）
  MODEL=RedHatAI/Qwen3-4B-FP8-dynamic NEVICT=16 .venv/bin/python src/serving/probe_offload.py

環境変数:
  MODEL   計測対象モデル（既定 RedHatAI/Qwen3.5-4B-FP8-dynamic）。起動中のサーバと一致させる。
  NEVICT  evict 用に流す別長文の件数（既定 16）。多すぎると 8GB CPU キャッシュを溢れさせ
          対象プレフィックス自身を追い出すため、GPU 容量を少し超える程度に抑える。
"""
import os
import re
import time
from pathlib import Path

import requests

BASE = os.environ.get("BASE", "http://localhost:8000")
MODEL = os.environ.get("MODEL", "RedHatAI/Qwen3.5-4B-FP8-dynamic")
NEVICT = int(os.environ.get("NEVICT", "16"))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STORY = (PROJECT_ROOT / "data" / "story.md").read_text(encoding="utf-8")
SYS_A = "あなたは以下の物語に基づいて答えるアシスタントです。\n\n【物語】\n" + STORY
Q = "主人公アオイが灯台で行っていた作業は何ですか。"


def metrics_text():
    return requests.get(f"{BASE}/metrics", timeout=10).text


def val(txt, name):
    m = re.search(rf'^{re.escape(name)}\{{[^}}]*}}\s+([0-9.eE+-]+)', txt, re.M)
    return float(m.group(1)) if m else 0.0


def src_tokens(txt):
    out = {}
    for m in re.finditer(r'vllm:prompt_tokens_by_source_total\{([^}]*)\}\s+([0-9.eE+-]+)', txt):
        sm = re.search(r'source="([^"]+)"', m.group(1))
        if sm:
            out[sm.group(1)] = float(m.group(2))
    return out


def snap():
    t = metrics_text()
    return {"gpu_h": val(t, "vllm:prefix_cache_hits_total"),
            "gpu_q": val(t, "vllm:prefix_cache_queries_total"),
            "ext_h": val(t, "vllm:external_prefix_cache_hits_total"),
            "ext_q": val(t, "vllm:external_prefix_cache_queries_total"),
            "src": src_tokens(t)}


def ask(system, q, max_tokens=16):
    """非ストリームで総時間を計測（max_tokens が小さいので TTFT 近似として妥当）＋ usage 取得。"""
    payload = {"model": MODEL,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}],
               "max_tokens": max_tokens, "temperature": 0.0}
    t0 = time.perf_counter()
    try:
        r = requests.post(f"{BASE}/v1/chat/completions", json=payload, timeout=300)
    except Exception as e:
        return {"dt": time.perf_counter() - t0, "err": f"REQ_FAIL {e}"}
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        return {"dt": dt, "err": f"HTTP {r.status_code}: {r.text[:200]}"}
    o = r.json()
    return {"dt": dt, "ans": o["choices"][0]["message"]["content"],
            "ptok": o["usage"].get("prompt_tokens")}


def step(label, system, q, max_tokens=16):
    b = snap(); res = ask(system, q, max_tokens); a = snap()
    print(f"[{label}]  time={res['dt']*1000:8.1f} ms"
          + (f"   !! {res['err']}" if res.get("err") else f"   ptok={res.get('ptok')}"))
    if not res.get("err"):
        print(f"     ans={res['ans'][:50]!r}")
    print(f"     GPU hit Δ={a['gpu_h']-b['gpu_h']:.0f}/{a['gpu_q']-b['gpu_q']:.0f}"
          f"   ext hit Δ={a['ext_h']-b['ext_h']:.0f}/{a['ext_q']-b['ext_q']:.0f}")
    dsrc = {k: a['src'].get(k, 0) - b['src'].get(k, 0) for k in set(list(a['src']) + list(b['src']))}
    dsrc = {k: v for k, v in dsrc.items() if v}
    if dsrc:
        print(f"     prompt_tokens_by_source Δ={dsrc}")
    return res


def main():
    print(f"MODEL={MODEL}  NEVICT={NEVICT}  BASE={BASE}")

    print("\n=== (1) cold ===")
    r1 = step("cold", SYS_A, Q)
    print("\n=== (2) GPU hit ===")
    r2 = step("GPU hit", SYS_A, Q)

    print(f"\n=== (3) evict: 別長文 ×{NEVICT} ===")
    for i in range(NEVICT):
        res = ask("あなたは資料アシスタントです。\n\n" + f"[文書ID={i:03d} マーカー{i}]\n" * 3 + STORY,
                  "文書IDは何番ですか。", max_tokens=8)
        if res.get("err"):
            print(f"   evict#{i} ERROR: {res['err']}"); break
        if (i + 1) % 10 == 0:
            print(f"   evict {i+1}/{NEVICT} (last time={res['dt']*1000:.0f}ms)")

    print("\n=== (4) evict後 A 再要求（CPU restore 期待）===")
    r4 = step("after-evict", SYS_A, Q)

    print("\n=== (5) さらに直後再要求（GPU hit 復帰確認）===")
    r5 = step("after-evict-2", SYS_A, Q)

    print("\n================ まとめ ================")
    def ms(r): return f"{r['dt']*1000:.1f}ms" + (" (ERR)" if r.get("err") else "")
    print(f"(1) cold         : {ms(r1)}")
    print(f"(2) GPU hit      : {ms(r2)}")
    print(f"(4) evict後再要求 : {ms(r4)}")
    print(f"(5) その直後      : {ms(r5)}")
    if not r1.get("err") and not r4.get("err"):
        ratio = r4['dt'] / r1['dt']
        print(f"\n(4)/(1) = {ratio:.2f}  → "
              + ("CPU restore が効き高速化" if ratio < 0.8 else "cold 同等（restore 未発火/再計算）"))


if __name__ == "__main__":
    main()
