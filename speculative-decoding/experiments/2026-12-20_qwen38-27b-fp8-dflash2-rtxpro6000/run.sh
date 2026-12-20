#!/usr/bin/env bash
# Reproducible stock vLLM 0.35.0 server launch for Qwen/Qwen3.8-27B-FP8 + DFlash2.
#
# Usage:
#   # Stock incoai/Qwen3.8-27B-DFlash2 (from HF cache):
#   HF_CACHE=/path/to/.cache/huggingface ./run.sh stock
#
#   # Custom domain-adapted DFlash2 checkpoint directory (contains model.safetensors + config.json):
#   HF_CACHE=/path/to/.cache/huggingface DRAFT_DIR=/path/to/ckpt ./run.sh custom
#
# Container digest used in this experiment:
#   vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56

set -euo pipefail

MODE="${1:-stock}"
HF_CACHE="${HF_CACHE:-${HOME}/.cache/huggingface}"
PORT="${PORT:-8000}"
TARGET_SNAPSHOT="/root/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/c3a462cc3d38cf351f3b26cbd763469eeb74ef81"
STOCK_DRAFT_SNAPSHOT="/root/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/015e795645c74b1a0eeef3b570031fb62e769bc5"

EXTRA_MOUNTS=()
if [[ "${MODE}" == "custom" ]]; then
  DRAFT_DIR="${DRAFT_DIR:?Set DRAFT_DIR to local DFlash2 checkpoint directory}"
  EXTRA_MOUNTS=(-v "${DRAFT_DIR}:/models/custom-dflash2:ro")
  DRAFT_PATH="/models/custom-dflash2"
  CONTAINER_NAME="vllm-qwen38-dflash2-custom"
else
  DRAFT_PATH="${STOCK_DRAFT_SNAPSHOT}"
  CONTAINER_NAME="vllm-qwen38-dflash2-stock"
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

exec docker run --rm \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --ipc=host \
  -p "127.0.0.1:${PORT}:8000" \
  -v "${HF_CACHE}:/root/.cache/huggingface:ro" \
  "${EXTRA_MOUNTS[@]}" \
  -e HF_HUB_OFFLINE=1 \
  vllm/vllm-openai:latest \
  "${TARGET_SNAPSHOT}" \
  --served-model-name /models/qwen38-27b-fp8 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 64000 \
  --max-num-seqs 64 \
  --kv-cache-dtype fp8_e4m3 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"${DRAFT_PATH}\",\"num_speculative_tokens\":7}"
