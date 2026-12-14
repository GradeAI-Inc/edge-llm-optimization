#!/usr/bin/env bash
# Qwen3.8-27B-FP8 + MTP with the original q27 serving flags, plus the mtpopt patch module
# (imported from vllm/__init__.py, so every vLLM process loads it, including the engine process this
# build starts with a scrubbed environment).
# Toggles are read from mtpopt/active.env, which run_mtp_exp.sh writes per experiment (see mtpopt/mtpopt_hook.py).
#   V2_RUNNER=0/1 (default 0: V1 runner, whose drafter sampling runs outside CUDA graphs)  MODEL=/models/...  SPEC='{"method":"mtp",...}'  EXTRA_ARGS='...'  MTPOPT_*=...
MODEL=${MODEL:-/models/qwen/Qwen3.8-27B-FP8}
SPEC=${SPEC:-'{"method":"mtp","num_speculative_tokens":3}'}
HERE=$(cd "$(dirname "$0")" && pwd)
docker rm -f bench-q27 >/dev/null 2>&1
docker run -d --name bench-q27 --gpus all --ipc host --network host --shm-size=16g --ulimit memlock=-1 --ulimit stack=67108864 -e VLLM_USE_V2_MODEL_RUNNER=${V2_RUNNER:-0} \
  -v /opt/models/source/hf:/models:ro -v $HOME/ext/models:/extmodels:ro -v "$HERE/mtpopt":/mtpopt \
  -v $HOME/.cache/vllm:/root/.cache/vllm -v $HOME/.cache/flashinfer:/root/.cache/flashinfer -v $HOME/.triton:/root/.triton \
  --entrypoint bash eugr/spark-vllm-b12x:latest -c 'printf "\nimport sys as _s; _s.path.insert(0, \"/mtpopt\"); import mtpopt_hook\n" >> /usr/local/lib/python3.12/dist-packages/vllm/__init__.py && exec vllm serve "$@"' _ "$MODEL" --served-model-name qwen27b --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 --max-num-seqs 32 --gpu-memory-utilization 0.8 --kv-cache-dtype fp8 --enable-prefix-caching \
  --speculative-config "$SPEC" \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":4,"video":0}' $EXTRA_ARGS
