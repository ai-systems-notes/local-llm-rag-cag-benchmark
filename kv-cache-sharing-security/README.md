# KV Cache 共有境界を cache_salt で実測する

ローカル LLM（vLLM）を複数人・複数アプリで共有すると、Prefix Cache が「高速化の仕組み」であると同時に「**共有される内部状態**」になる。この実験は、RTX 4070（12GB）1 枚のローカル vLLM で、`cache_salt` によって Prefix Cache の再利用範囲がどう変わるかを実測したもの。

- **問題編**: `cache_salt` なしだと、同じ文章が利用者・案件の区切りと無関係に同じキャッシュへ入る。
- **対策編**: `cache_salt` を運用単位（利用者 / チーム / 案件）から決めると、分けたい相手とは分け、共有してよい相手とは速さを残せる。

> このリポジトリのもう一方の実験（RAG vs CAG）とはテーマが独立している。共通するのは「RTX 4070 + vLLM で再現できる形にして実測する」という方針だけ。

---

## 何を測るか

同じ prompt に対して、次の条件で **TTFT（最初の 1 トークンが返るまでの時間）** と、vLLM の内部メトリクスから取った **使い回したトークン数（`local_cache_hit` 由来）** を並べて取る。

| 条件 | 意味 |
|---|---|
| `no_salt` cold / warm | 合言葉なし。1 回目と 2 回目 |
| `same_salt` cold / warm | 同じ合言葉。1 回目と 2 回目 |
| `different_salt` | 同じ文章に違う合言葉 |

対策編（namespace）では、利用者 A が送ったあとに利用者 B が同じ文章を送るシナリオを、`no_namespace` / `shared_workspace`（同じ合言葉）/ `isolated`（別の合言葉）の 3 方針で測る。

prompt は合成した架空文書 2 種（`hakoniwa_medium` = 中くらい / `minamo_long` = 長め）で、実在データではない。スクリプトに埋め込んであるので外部データは不要。

---

## 再現手順（git clone から）

計測スクリプトは Python 標準ライブラリのみで動く（追加の `pip install` は不要）。必要なのは Docker + NVIDIA GPU と、vLLM の公式イメージだけ。**リポジトリのルートで**実行する。

```bash
# 1. KV Cache 検証専用の vLLM を起動（既存の :8000 とは別に :8001 で立てる）
bash kv-cache-sharing-security/scripts/start_vllm_kvsec.sh
docker logs -f vllm-kvsec        # "Application startup complete" を確認

# 2. 問題編の測定（cache_salt あり/なしで再利用範囲を見る）
python3 kv-cache-sharing-security/scripts/measure_cache_salt_stats.py --trials 10 --max-tokens 4

# 3. 対策編の測定（namespace 方針別）
python3 kv-cache-sharing-security/scripts/measure_cache_namespace_mitigation.py --trials 10 --max-tokens 4

# 4. 後片付け（専用コンテナだけ止める）
bash kv-cache-sharing-security/scripts/stop_vllm_kvsec.sh
```

結果は `results/cache_salt/` と `results/mitigation/` に `raw.csv` / `summary.csv` / `report.md` として上書き保存される。`--max-tokens 4` と小さくしているのは、生成そのものではなく「入力を処理し終えて最初の返事が返り始めるまで」を見たいため（Prefix Cache が効くのは入力処理の部分）。

### 測定環境（この結果を出したマシン）

| 項目 | 値 |
|---|---|
| GPU / VRAM | NVIDIA RTX 4070 / 12 GB |
| OS | Ubuntu 24.04 |
| 推論基盤 | vLLM（`vllm/vllm-openai:nightly`, OpenAI 互換 API） |
| モデル | `RedHatAI/Qwen3.5-4B-FP8-dynamic`（FP8） |
| 主な vLLM フラグ | `--enable-prefix-caching` / `--enforce-eager` / `--max-model-len 32768` / `--gpu-memory-utilization 0.90` |
| 測定条件 | `temperature 0` / `max_tokens 4` / 各条件 10 試行 |

`--enforce-eager` は 12GB では CUDA graph が OOM しやすいため。数値は特定条件の実測で、すべてのモデル・バージョン・負荷で同じになるとは限らない。

---

## 結果（RTX 4070 実測・エビデンス）

走らせなくても数値が見えるよう、要点だけ抜粋する。全量は下記 CSV / レポートを参照。

### 問題編: cache_salt で再利用範囲が分かれる

TTFT は 10 試行の中央値、使い回したトークンは 10 試行の合計。（→ `results/cache_salt/`）

| prompt | 条件 | TTFT median | 使い回しトークン |
|---|---|---:|---:|
| hakoniwa_medium | 合言葉なし・1 回目 | 274.9ms | 0 |
| hakoniwa_medium | 合言葉なし・2 回目 | 70.4ms | 15,840 |
| hakoniwa_medium | 同じ合言葉・2 回目 | 68.6ms | 15,840 |
| hakoniwa_medium | 同じ文章＋違う合言葉 | 273.4ms | 0 |
| minamo_long | 合言葉なし・1 回目 | 500.8ms | 0 |
| minamo_long | 合言葉なし・2 回目 | 73.8ms | 31,680 |
| minamo_long | 同じ合言葉・2 回目 | 74.6ms | 31,680 |
| minamo_long | 同じ文章＋違う合言葉 | 499.7ms | 0 |

2 回目は数倍速くなり使い回しトークンが増える。違う合言葉を付けると使い回しは 0 に戻り、TTFT も 1 回目相当に戻る。

### 対策編: 分けても、同じグループ内では速さが残る

利用者 A の後に利用者 B が同じ文章を送るシナリオ。（→ `results/mitigation/`）

| prompt | 方針 | 誰が | TTFT median | 使い回しトークン |
|---|---|---|---:|---:|
| hakoniwa_medium | 区切りなし | B（別人） | 72.7ms | 15,840 |
| hakoniwa_medium | 同じチーム | B（同僚） | 73.6ms | 15,840 |
| hakoniwa_medium | 分離 | B（別合言葉） | 278.8ms | 0 |
| hakoniwa_medium | 分離 | B（再送） | 72.0ms | 15,840 |
| minamo_long | 区切りなし | B（別人） | 86.7ms | 31,680 |
| minamo_long | 同じチーム | B（同僚） | 90.2ms | 31,680 |
| minamo_long | 分離 | B（別合言葉） | 517.1ms | 0 |
| minamo_long | 分離 | B（再送） | 88.7ms | 31,680 |

別の合言葉なら B は使い回さない（分離）。同じグループ内で再送すれば速さは残る。分離と高速化は両立する。

---

## 注意（結果の解釈）

ここで確認できたのは「**キャッシュが利用者ごとに分かれていない / 分けられる**」という状態まで。他人のプロンプト本文や回答がそのまま読める、という情報の混入そのものを実証したものではない。つまり「混入が起きた」ではなく「混入の可能性を上げる状態にある」という線引きで読む。

---

## フォルダ構成

```text
kv-cache-sharing-security/
├── README.md
├── scripts/
│   ├── start_vllm_kvsec.sh                  # 専用 vLLM（vllm-kvsec, :8001）を起動
│   ├── stop_vllm_kvsec.sh                   # 専用コンテナだけ停止・削除
│   ├── measure_cache_salt_stats.py          # 問題編: cache_salt あり/なしを一括測定
│   └── measure_cache_namespace_mitigation.py # 対策編: namespace 方針別を一括測定
└── results/
    ├── cache_salt/    { raw.csv, summary.csv, report.md }
    └── mitigation/    { raw.csv, summary.csv, policy_summary.csv, report.md }
```

---

## 出典

- vLLM — [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/design/prefix_caching/)（`cache_salt` による Cache Isolation を含む正式機能）
- vLLM PR [#17045](https://github.com/vllm-project/vllm/pull/17045)（`cache_salt` の実装。2025-04-30 マージ）／ RFC [#16016](https://github.com/vllm-project/vllm/issues/16016)（提案・議論）
- NDSS 2025 — [Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving](https://www.ndss-symposium.org/wp-content/uploads/2025-1772-paper.pdf)
- NVIDIA — [Structuring Applications to Secure the KV Cache](https://developer.nvidia.com/blog/structuring-applications-to-secure-the-kv-cache/)
