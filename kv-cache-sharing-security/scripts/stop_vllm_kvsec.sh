#!/bin/bash
set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-vllm-kvsec}"

if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  docker stop "${CONTAINER_NAME}" >/dev/null
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  docker rm "${CONTAINER_NAME}" >/dev/null
fi

echo "stopped and removed: ${CONTAINER_NAME}"
