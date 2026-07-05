#!/bin/bash
# 第3記事（サービング基盤編）実験①: fp8 KV キャッシュで常駐容量を伸ばす
# モデル: RedHatAI/Qwen3.5-4B-FP8-dynamic（重みは元から FP8、ここで KV も fp8 化）
#
# start_vllm.sh との差分:
#   + --kv-cache-dtype fp8      … KV を 8bit 化。GPU 総 KV 容量 70,284 → 127,622 tok（1.82×）
#   - --attention-backend flash_attn … flash_attn は fp8 KV 非対応。外して FLASHINFER 自動選択させる
#
# 注意: --calculate-kv-scales はこのハイブリッド GDN モデルでは無効（scale=1.0 固定・deprecated）。付けない。

MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

docker run -d \
  --name vllm-server \
  --gpus all \
  --restart unless-stopped \
  -p 8000:8000 \
  -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface \
  --shm-size 1g \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint bash \
  vllm/vllm-openai:nightly \
  -c "pip install pytest -q && vllm serve RedHatAI/Qwen3.5-4B-FP8-dynamic \
    --dtype auto \
    --kv-cache-dtype fp8 \
    --max-num-batched-tokens ${MAX_NUM_BATCHED_TOKENS} \
    --max-model-len ${MAX_MODEL_LEN} \
    --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
    --enforce-eager \
    --enable-prefix-caching"

echo "vLLM (fp8 KV) 起動中 → http://localhost:8000"
echo "ログ確認: docker logs -f vllm-server"
