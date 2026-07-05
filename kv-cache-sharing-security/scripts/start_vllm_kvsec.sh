#!/bin/bash
set -euo pipefail

# KV Cache共有・cache_salt検証専用のvLLM。
# 既存のRAG/CAG実験用 vllm-server:8000 とは分ける。

CONTAINER_NAME="${CONTAINER_NAME:-vllm-kvsec}"
PORT="${PORT:-8001}"
MODEL="${MODEL:-RedHatAI/Qwen3.5-4B-FP8-dynamic}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-kvsec-qwen35-4b}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "${CONTAINER_NAME} is already running."
  exit 0
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  docker rm "${CONTAINER_NAME}" >/dev/null
fi

docker run -d \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  -p "${PORT}:8000" \
  -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface \
  --shm-size 1g \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --entrypoint bash \
  vllm/vllm-openai:nightly \
  -c "pip install pytest -q && vllm serve ${MODEL} \
    --served-model-name ${SERVED_MODEL_NAME} \
    --dtype auto \
    --attention-backend flash_attn \
    --max-num-batched-tokens ${MAX_NUM_BATCHED_TOKENS} \
    --max-model-len ${MAX_MODEL_LEN} \
    --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
    --enforce-eager \
    --enable-prefix-caching"

echo "vLLM KV security server starting: http://127.0.0.1:${PORT}"
echo "container: ${CONTAINER_NAME}"
echo "model: ${SERVED_MODEL_NAME}"
echo "logs: docker logs -f ${CONTAINER_NAME}"
