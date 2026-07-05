# src/serving — サービング基盤の計測プローブ

vLLM の KV キャッシュまわりを実測するためのスクリプト群。RAG/CAG ベンチ本体（`src/` 直下）とは独立した、
サービング基盤側の検証用です。結果の数値と考察は [`RESULTS.md`](../../RESULTS.md) にまとめています。

計測環境: vLLM `0.21.1rc1.dev243+ga5bbd81e2`（`vllm/vllm-openai:nightly`）/ V1 engine / RTX 4070 12GB。

## ファイル

| ファイル | 役割 |
|---|---|
| `probe_offload.py` | CPU オフロードの cold / GPU ヒット / evict / CPU 復元の TTFT と `/metrics` 出所メトリクスを実測 |
| `patch_route_a.py` | 「assert を外せば復元が通るか」の検証パッチ（→ デッドロック） |
| `patch_route_b.py` | 「フラグを opt-in すれば通るか」の検証パッチ（→ NotImplementedError） |

## 実験①: fp8 KV キャッシュ（常駐容量 1.82×）

`docker/start_vllm_fp8kv.sh` で起動し、`src/cag_run.py` → `src/judge_cag_only.py` で採点する。
GPU 総 KV 容量は起動ログ（`GPU KV cache size: ... tokens`）で確認できる。

## 実験②: CPU オフロード

```bash
# GDN ハイブリッド（既定）: GPU ヒットまで動くが CPU 復元は塞がれる
bash docker/start_vllm_offload.sh
.venv/bin/python src/serving/probe_offload.py

# dense 対照: CPU 復元まで動く
MODEL=RedHatAI/Qwen3-4B-FP8-dynamic bash docker/start_vllm_offload.sh
MODEL=RedHatAI/Qwen3-4B-FP8-dynamic NEVICT=16 .venv/bin/python src/serving/probe_offload.py
```

### 2 ルートの検証（GDN で復元が塞がれる箇所の特定）

パッチはコンテナ内のインストール済み vLLM に直接当て、vLLM を再起動してから `probe_offload.py` を回す。
対象の行構成は上記バージョン前提で、別バージョンでは各スクリプトが `... not found` で安全に停止する。

```bash
docker exec vllm-server python - < src/serving/patch_route_a.py   # or patch_route_b.py
bash docker/stop_vllm.sh && bash docker/start_vllm_offload.sh
.venv/bin/python src/serving/probe_offload.py
```
