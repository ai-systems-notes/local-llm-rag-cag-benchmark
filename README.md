# local-llm-rag-cag-benchmark

コンシューマ GPU（RTX 4070 12GB）+ vLLM だけで、ローカル LLM を題材ごとに **再現可能な形で実測する** プロジェクトです。数字そのものより **「どの設計判断が結果を動かすか」** を確かめることを主眼にしています。

## 収録している実験

| 実験 | 主題 | 場所 |
|---|---|---|
| **RAG vs CAG** | 同じ題材・同じ質問・同じ採点者で、知識の渡し方だけを変えて正答率・速度・トークンコストを比較 | このファイル以下 / `src/`・`data/` |
| **KV Cache 共有境界（cache_salt）** | ローカル LLM を複数人で共有すると Prefix Cache が「共有される内部状態」になることと、`cache_salt` による境界設計を実測 | [`kv-cache-sharing-security/`](kv-cache-sharing-security/) |

いずれも RTX 4070 + vLLM で git clone から再現できる形にしています。各実験の詳細と結果は、それぞれのセクション / フォルダの README を参照してください。

> RAG vs CAG の結果と考察は Qiita にまとめています。
> - [ローカルLLM を動かすなら RAG より速くて正確な選択肢がある — CAG の実装と設計（実装編）](https://qiita.com/Marron-chan/items/d5fba42cacc95540c884)
> - [ローカルLLMで CAG は RAG に勝てるか — 速度・精度を50問で実測（結果編）](https://qiita.com/Marron-chan/items/77d0892c4d19930bd455)

---

# 実験1: RAG vs CAG

RAG と CAG を **「同じ題材・同じ質問・同じ採点者」** で正面から比較する、再現可能な日本語ベンチマークです。自作の日本語小説への 50 問について **正答率・速度（TTFT）・トークンコスト** を実測します。比較を歪ませない条件づくり（リーク防止・前処理の作法・公平な採点）を主眼に置いています。

## 何を比較するか

| | RAG | CAG |
|---|---|---|
| 知識の渡し方 | 小説をチャンクに分割・埋め込み、質問ごとに上位 3 件を検索して注入 | 小説全文を system プロンプトに載せ、KV キャッシュを使い回す |
| LLM が見る範囲 | 当たった 3 チャンクのみ | 物語の全文 |
| 速さの鍵 | 検索を速くする | プレフィックスキャッシュ |

LLM・質問 50 問・採点者はすべて共通にし、**変えるのは「知識の渡し方」だけ**にしています。

---

## 設計上の判断（なぜそうしたか）

このベンチマークの肝は、結果の数字より **比較をフェアに保つための前提**です。主要な判断と理由を残しておきます。

- **題材は完全自作の小説**（『潮霧湾の門守り』約 2,450 トークン）。Wikipedia など既知のテキストだと、モデルが事前学習で答えを"知って"いてコンテキスト依存を測れない。**知識リークを断つ**ための自作です。
- **質問に `unknown`（本文に答えがない）型を混ぜる**。「知らないことを知らないと言えるか」は RAG と CAG の設計差が最も出る観点。50 問中 8 問を割り当てています。
- **チャンクは固定長でなく意味境界で切る**。隣接文のコサイン類似度が**相対的に**下位 25 パーセンタイルに落ちる点を切れ目にし（絶対閾値はテキスト依存で移植性が低いため）、1 チャンクに話題を混ぜない。
- **埋め込みは日本語特化の `ruri-v3-310m`、クエリ側にだけ `"クエリ: "` を付与**する非対称前処理。これを忘れると検索精度が露骨に落ち、RAG が実力より弱く見えて比較が歪む。
- **索引はあえて全探索（FAISS `IndexFlatIP`）**。32 チャンクの規模では近似最近傍は精度を犠牲にするだけで無意味。正規化済み埋め込みの内積＝コサイン類似度で、結果も完全再現。
- **12GB に載せるため FP8 + `--enforce-eager`**。BF16 も CUDA graph も即 OOM。CAG の全文コンテキスト用に `--max-model-len 32768`、`--enable-prefix-caching` を有効化。
- **採点はブラインド＆独立な LLM-as-a-Judge**。RAG/CAG どちらの回答かを採点者に伏せ、手法ごとに独立採点。完全一致では拾えない表現揺れ（「五年前」と「5年前」等）を吸収しつつ、手法バイアスを抜く。

---

## 再現環境

| 項目 | 値 |
|---|---|
| GPU / VRAM | NVIDIA RTX 4070 / 12 GB |
| OS / ドライバ | Ubuntu 24.04.4 LTS / NVIDIA driver 580.126.20 |
| Python | 3.12.3 |
| 推論基盤 | vLLM（`vllm/vllm-openai:nightly`, OpenAI 互換 API） |
| LLM | `RedHatAI/Qwen3.5-4B-FP8-dynamic`（FP8 / `--enforce-eager` / `--max-model-len 32768`） |
| 埋め込み | `cl-nagoya/ruri-v3-310m`（日本語特化, 768 次元） |
| 検索 | `faiss-cpu` 1.14.3（`IndexFlatIP` 内積＝コサイン類似度） |
| 主要ライブラリ | sentence-transformers 5.6.0 / torch 2.12.1 / numpy 2.4.6 / openai 2.43.0 |
| 採点 | LLM-as-a-Judge（Gemini `gemini-3.1-flash-lite`, `temperature=0.0`, 0/1/2 点） |

---

## セットアップ

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 採点に使う Gemini の API キーを設定
cp .env.example .env   # GEMINI_API_KEY に値を入れる

# 埋め込みモデルの初回ダウンロード（任意・初回のみ）
.venv/bin/python src/download_model.py

# 生成 LLM（vLLM）を起動 — http://localhost:8000
bash docker/start_vllm.sh
docker logs -f vllm-server   # 起動ログ確認
```

> FAISS は `faiss-cpu` を使います（GPU は vLLM が占有するため、埋め込み・検索は CPU）。numpy へのフォールバックは設計上持たないので、`index.faiss` が無い状態で検索を走らせるとエラーになります。

---

## パイプライン（実行順）

`data/` には**ソース**（`story.md` / `questions.jsonl`）だけを置いています。チャンク・埋め込み・索引・採点結果は**生成物**で、下記を順に走らせると再生成されます。

```bash
# 1. （任意）ソースを作り直す。story.md / questions.jsonl を上書き再生成
.venv/bin/python src/build_story_dataset.py

# 2. セマンティックチャンク分割 → data/chunks.jsonl
.venv/bin/python src/chunk_story.py

# 3. 埋め込み + FAISS 索引 → data/embeddings.npy, data/index.faiss
.venv/bin/python src/build_embeddings.py

# 4. 検索の単体確認（任意）
.venv/bin/python src/rag_search.py --query "アオイとセツの関係は？" --top-k 3

# 5. RAG / CAG で 50 問に回答 → results/*.jsonl
.venv/bin/python src/rag_run.py --top-k 3
.venv/bin/python src/cag_run.py --warmup     # warmup で全文をプレフィックスキャッシュへ

# 6. LLM-as-a-Judge で採点 → results/judge_results.jsonl
.venv/bin/python src/judge_run.py
```

ストーリーや質問を変えたら、必ず **2 → 3 以降を再実行**してください（生成物がソースと食い違うため）。

---

## リポジトリ構成

```text
local-llm-rag-cag-benchmark/
├── README.md
├── requirements.txt
├── .env.example
├── data/                             # 実験1: RAG vs CAG
│   ├── story.md          # 自作小説（ソース）
│   └── questions.jsonl   # 50問・6タイプ（ソース）
├── src/
│   ├── build_story_dataset.py   # story.md / questions.jsonl を生成
│   ├── chunk_story.py           # セマンティックチャンク分割 → chunks.jsonl
│   ├── build_embeddings.py      # 埋め込み + FAISS 索引 → embeddings.npy / index.faiss
│   ├── rag_search.py            # 検索の単体確認
│   ├── rag_run.py               # RAG で 50 問に回答
│   ├── cag_run.py               # CAG で 50 問に回答
│   ├── judge_run.py             # LLM-as-a-Judge 採点
│   └── download_model.py        # 埋め込みモデルの初回ダウンロード
├── docker/
│   ├── start_vllm.sh
│   └── stop_vllm.sh
└── kv-cache-sharing-security/        # 実験2: KV Cache 共有境界（cache_salt）
    ├── README.md                     #   再現手順と RTX 4070 実測結果
    ├── scripts/                      #   専用 vLLM 起動 + 計測スクリプト
    └── results/                      #   実測エビデンス（CSV / レポート）
```

`data/{chunks.jsonl, embeddings.npy, index.faiss}` とルート直下の `results/` は生成物のため追跡していません（上記パイプラインで再生成）。実験2 の `kv-cache-sharing-security/results/` は実測エビデンスとして追跡します。

---

## 出典

- Chan et al., *"Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks"*, [arXiv:2412.15605](https://arxiv.org/abs/2412.15605), ACM Web Conference 2025
- 埋め込み: [cl-nagoya/ruri-v3-310m](https://huggingface.co/cl-nagoya/ruri-v3-310m) ／ 量子化 LLM: [RedHatAI/Qwen3.5-4B-FP8-dynamic](https://huggingface.co/RedHatAI/Qwen3.5-4B-FP8-dynamic)
- [vLLM — Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html) ／ [FAISS](https://github.com/facebookresearch/faiss)
