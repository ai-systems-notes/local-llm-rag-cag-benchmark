# 実測まとめ

このリポジトリで測った最終結果と、その解析・考察をまとめます。生ログ（`results/*.jsonl` などの
ナマデータ）は同梱しません。数値は下記の環境・コードで再現できます。

計測環境: RTX 4070 12GB / Ubuntu 24.04 / vLLM（`vllm/vllm-openai:nightly`, 実験②③は
`0.21.1rc1.dev243+ga5bbd81e2`）/ V1 engine。生成は `temperature=0.0`。TTFT 系は各条件 1〜数試行の
単発計測（厳密なスループットベンチではなく「どこまで動きどこで止まるか」の境界確認）。キャッシュヒット・
トークン出所は Prometheus `/metrics`（`vllm:prefix_cache_*` / `vllm:external_prefix_cache_*` /
`vllm:prompt_tokens_by_source_total`）を正準とする。

---

## 1. RAG vs CAG（50 問ベンチ）

同じ題材（自作小説『潮霧湾の門守り』約 2,450 トークン）・同じ 50 問・同じ採点者で、知識の渡し方だけを
変えて比較した。採点は LLM-as-a-Judge（Gemini, 0/1/2 点）。

| | RAG | CAG |
|---|---|---|
| 平均スコア（/2.00） | **1.58** | **1.90** |
| 0 点（不正解） | 7 問 | 1 問 |
| プロンプト長 | 平均 393 tok | 2,529 tok（6.4×） |
| TTFT | 0.099 s | **0.088 s** |

プロンプトが 6.4 倍でも CAG の TTFT が短いのは、全文をプレフィックスキャッシュに載せて 2 問目以降の
再計算を消せるため。差が最も開いたのは「本文に答えがない（unknown）」型で、RAG は引いたチャンクに
引きずられて幻覚を起こしやすい。再現は `src/rag_run.py` / `src/cag_run.py` → `src/judge_run.py`。

---

## 2. fp8 KV キャッシュ — 常駐容量 1.82×

KV キャッシュを `--kv-cache-dtype fp8` で 8bit 化すると、GPU に常駐できる総 KV 容量が増える。
起動: `docker/start_vllm_fp8kv.sh`。採点: `src/judge_cag_only.py`。

| 項目 | baseline（BF16 KV） | fp8 KV |
|---|---|---|
| GPU 総 KV 容量 | 70,284 tok | **127,622 tok（1.82×）** |
| CAG 採点（50 問） | 1.900 | 1.880（−0.02, judge ノイズ内） |

- 精度は実質不変（50 問中 26 問がバイト一致、残りも文字類似 0.817 で正誤は不変）。表現が揺れるだけ。
- 約 2 倍でなく 1.82 倍なのは、KV が伸びるのはフルアテンション層（32 層中 8 層）だけのため。
- 注意: `--attention-backend flash_attn` は fp8 KV 非対応（外して FLASHINFER 自動選択）。
  `--calculate-kv-scales` はこのハイブリッドモデルでは無効（scale=1.0 固定・deprecated）。

---

## 3. CPU KV オフロード — dense は復元でき、GDN ハイブリッドは塞がれる

VRAM から溢れた KV を CPU RAM に退避し、再利用時に GPU へ戻す（`SimpleCPUOffloadConnector`, 8GB）。
起動: `docker/start_vllm_offload.sh`。計測: `src/serving/probe_offload.py`。

同 publisher・同 4B・同 FP8 で **アテンション構造だけ** を変えた 2 モデルで挙動が分かれた。

| | dense（Qwen3-4B-FP8） | GDN ハイブリッド（Qwen3.5-4B-FP8） |
|---|---|---|
| アテンション | 純フル（36 層） | 線形 24 : フル 8 |
| GPU プレフィックスヒット | 約 230 ms（`local_cache_hit=2880`） | 約 83 ms（`local_cache_hit=2112`） |
| **CPU 復元** | **動く（`external_kv_transfer=2880` / 254 ms）** | **塞がれている（engine 即死→デッドロック, ext hit=0）** |
| 真の cold | 602 ms | 2,646 ms（復元側へ到達不可） |

dense では CPU 復元が cold の約 2.4 倍速で、`external_kv_transfer=2880` が KV の CPU→GPU 転送を裏付ける。
GDN では起動・オフロード・GPU ヒットまで動くのに、CPU 復元だけがクラッシュする。

### なぜ GDN だけ止まるか（2 重の意図的ガード）

1. `scheduler.py` の align パスにある `assert num_external_computed_tokens == 0`
   （"External KV connector is not verified yet"）。外部（CPU）復元が発火した瞬間に engine が落ちる。
2. `qwen3_5.py` の `if mamba_cache_mode == "all": raise NotImplementedError(...)`。align 回避を試みると
   今度はこちらで止まる。

`patch_route_a.py`（assert 除去）は「クラッシュ→デッドロック」に変わるだけで復元は 1 トークンも成立せず、
`patch_route_b.py`（フラグ opt-in）はモデル側の `NotImplementedError` に阻まれる。どちらの直感的な
「直し方」も、その先が本当に未実装であることを実走で確認した。分岐の起点は
`need_mamba_block_aligned_split = (has_mamba_layers and mamba_cache_mode == "align")` で、
純フルアテンション（`has_mamba_layers=False`）なら到達しない。

---

## 考察

- **常駐予算を VRAM 内で広げるなら fp8 KV が素直に効く**（1.82×・精度ほぼ無劣化）。GDN ハイブリッドでも使える。
- **VRAM の外（CPU RAM）まで広げたいなら、現時点では dense / MoE 系を選ぶのが安全**。GDN/Mamba
  ハイブリッド（Qwen3.5 / Qwen3-Next）の KV 復元は、線形アテンションの再帰状態をブロック境界で
  退避・復元する正当性がこのビルドではまだ検証されておらず、scheduler と model の両方で明示的に塞がれている。
- これは vLLM の実装状況依存であり、恒久的なモデルの制約ではない。`supports_mamba_prefix_caching` の
  opt-in が GDN 系へ広がれば解消され得る（上流 issue #36780 / #38230）。

## 再現方法

| 実験 | 起動 | 実行 |
|---|---|---|
| RAG vs CAG | `docker/start_vllm.sh` | `src/rag_run.py` / `src/cag_run.py` → `src/judge_run.py` |
| fp8 KV | `docker/start_vllm_fp8kv.sh` | `src/cag_run.py` → `src/judge_cag_only.py`（容量は起動ログ） |
| CPU オフロード | `docker/start_vllm_offload.sh` | `src/serving/probe_offload.py`（`MODEL` / `NEVICT` 可変） |

パイプラインの前処理（チャンク・埋め込み・索引）とセットアップは [`README.md`](README.md) を参照。
