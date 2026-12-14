#!/usr/bin/env bash
# Serve Qwen/Qwen3.8-Flash-Next-FP8 (185.5 GB) on one DGX Spark (121 GB) by keeping part of the
# routed experts in file-backed mmaps on NVMe (offload_patch/sitecustomize.py) and the PLE n-gram
# table on disk. Same serving settings as serve_next.sh except where FP8 or offload requires otherwise.
#   OFFLOAD_GROUP/OFFLOAD_IN_GROUP: offload the last IN_GROUP of every GROUP layers' routed experts
#   (5/2 = 18 of 48 layers, ~46 GB). Offloaded layers are re-read from NVMe with O_DIRECT every step.
HERE=$(cd "$(dirname "$0")" && pwd)
GROUP=${OFFLOAD_GROUP:-5}; IN_GROUP=${OFFLOAD_IN_GROUP:-2}
mkdir -p "$HERE/offload_store" && rm -f "$HERE"/offload_store/*.bin
docker rm -f bench-next-fp8 >/dev/null 2>&1
docker run -d --name bench-next-fp8 --gpus all --ipc host --network host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  -v /opt/models/source/hf:/models:ro -v "$HERE/offload_patch":/patch:ro -v "$HERE/offload_store":/store \
  -v $HOME/.cache/vllm:/root/.cache/vllm -v $HOME/.cache/flashinfer:/root/.cache/flashinfer \
  -v $HOME/.triton:/root/.triton -v $HOME/.cache/b12x:/root/.cache/b12x \
  -e PYTHONPATH=/patch -e BENCH_MMAP_OFFLOAD_DIR=/store -e VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 \
  -e VLLM_PLE_TABLE_MEMORY=disk -e B12X_DISK_BACKEND=io_uring -e CUTE_DSL_ARCH=sm_121a -e SAFETENSORS_FAST_GPU=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_SSM_CONV_STATE_LAYOUT=DS -e VLLM_USE_V2_MODEL_RUNNER=1 \
  -e B12X_POLICY_MODE=auto -e B12X_AUTOTUNE_EFFORT=off -e VLLM_MXFP8_LM_HEAD=1 \
  --entrypoint vllm eugr/spark-vllm-b12x:latest serve /models/qwen/Qwen3.8-Flash-Next-FP8 \
  --served-model-name qwen-next-fp8 --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 --mamba-cache-mode none --no-enable-prefix-caching --enable-chunked-prefill \
  --dtype bfloat16 --kv-cache-dtype fp8 --block-size 16 \
  --max-model-len 32768 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --gdn-decode-kernel b12x --linear-backend b12x --no-enable-flashinfer-autotune \
  --offload-backend prefetch --offload-group-size $GROUP --offload-num-in-group $IN_GROUP \
  --offload-prefetch-step 1 --offload-params experts --enforce-eager \
  --kv-cache-memory 8589934592 \
  --mm-encoder-tp-mode data --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":4,"video":0}'
