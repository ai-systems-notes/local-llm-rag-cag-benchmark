#!/bin/bash
# 第3記事（サービング基盤編）実験②: KV キャッシュを CPU RAM にオフロードする
#
# start_vllm.sh との差分:
#   + --kv-transfer-config で SimpleCPUOffloadConnector を有効化（HMA 対応 connector）
#     cpu_bytes_to_use=8589934592（8GB）を CPU 側 KV プールに確保
#   - --attention-backend flash_attn / LMCACHE env / expandable_segments は付けない
#
# 何が起きるか（記事の主題）:
#   - デフォルトの GDN ハイブリッド（Qwen3.5-4B）: 起動・オフロード・GPU プレフィックスヒットまでは
#     動くが、CPU→GPU の「復元」は scheduler/model の 2 重ガードで塞がれ engine が落ちる。
#   - MODEL を dense（RedHatAI/Qwen3-4B-FP8-dynamic）に差し替えると CPU 復元まで動く（対照実験）。
#
# 使い方:
#   bash docker/start_vllm_offload.sh                                   # GDN（既定・復元は塞がれる）
#   MODEL=RedHatAI/Qwen3-4B-FP8-dynamic bash docker/start_vllm_offload.sh  # dense 対照（復元が動く）

MODEL="${MODEL:-RedHatAI/Qwen3.5-4B-FP8-dynamic}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
CPU_BYTES="${CPU_BYTES:-8589934592}"   # 8GB

KV_CFG="{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":${CPU_BYTES}}}"

docker run -d \
  --name vllm-server \
  --gpus all \
  --restart unless-stopped \
  -p 8000:8000 \
  -v /home/ubuntu/.cache/huggingface:/root/.cache/huggingface \
  --shm-size 1g \
  --entrypoint bash \
  vllm/vllm-openai:nightly \
  -c "pip install pytest -q && vllm serve ${MODEL} \
    --dtype auto \
    --max-model-len ${MAX_MODEL_LEN} \
    --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
    --enforce-eager \
    --enable-prefix-caching \
    --kv-transfer-config '${KV_CFG}'"

echo "vLLM (CPU offload) 起動中: ${MODEL} → http://localhost:8000"
echo "ログ確認: docker logs -f vllm-server"
