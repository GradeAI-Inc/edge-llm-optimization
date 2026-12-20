#!/usr/bin/env bash
# Reproducible vLLM 0.35.0 server launch for the Qwen/Qwen3.8-27B-FP8 MTP sweep.
# Usage:
#   MODEL_DIR=/path/to/Qwen3.8-27B-FP8 ./run.sh [0|2|3|5]
#
# Notes:
# - Model revision used in this experiment: c3a462cc3d38cf351f3b26cbd763469eeb74ef81
# - Container digest: vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
# - Private exam images/prompts are not redistributed in this repository; point your
#   benchmark client at http://127.0.0.1:${PORT}/v1 with temperature=0 and
#   chat_template_kwargs={"enable_thinking": false}.

set -euo pipefail

MTP_N="${1:-3}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to local Qwen/Qwen3.8-27B-FP8 snapshot directory}"
PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-vllm-qwen38-mtp-n${MTP_N}}"

SPEC_ARGS=()
if [[ "${MTP_N}" -gt 0 ]]; then
  SPEC_ARGS=(
    --speculative-config
    "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_N}}"
  )
fi

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

exec docker run --rm \
  --name "${CONTAINER_NAME}" \
  --gpus all \
  --ipc=host \
  -p "127.0.0.1:${PORT}:8000" \
  -v "${MODEL_DIR}:/models/qwen38-27b-fp8:ro" \
  vllm/vllm-openai:latest \
  /models/qwen38-27b-fp8 \
  --served-model-name /models/qwen38-27b-fp8 \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 64000 \
  --max-num-seqs 64 \
  --kv-cache-dtype fp8_e4m3 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  "${SPEC_ARGS[@]}"
