#!/usr/bin/env bash
# Serve nvidia/Qwen3.8-Flash-Next-FP4-Local on one DGX Spark (recipe from its model card).
docker rm -f bench-next >/dev/null 2>&1
docker run -d --name bench-next --gpus all --ipc host --network host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  -v /opt/models/source/hf:/models:ro \
  -v $HOME/.cache/vllm:/root/.cache/vllm -v $HOME/.cache/flashinfer:/root/.cache/flashinfer \
  -v $HOME/.triton:/root/.triton -v $HOME/.cache/b12x:/root/.cache/b12x \
  -e VLLM_PLE_TABLE_MEMORY=disk -e B12X_DISK_BACKEND=io_uring -e CUTE_DSL_ARCH=sm_121a -e SAFETENSORS_FAST_GPU=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_SSM_CONV_STATE_LAYOUT=DS -e VLLM_USE_AOT_COMPILE=1 \
  -e VLLM_USE_MEGA_AOT_ARTIFACT=1 -e VLLM_USE_V2_MODEL_RUNNER=1 -e B12X_POLICY_MODE=auto -e B12X_AUTOTUNE_EFFORT=off -e VLLM_MXFP8_LM_HEAD=1 \
  -e VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE=w13 -e VLLM_B12X_MOE_FP4_FORCE_A16=1 -e B12X_W4A16_A4_PREFILL=1 \
  --entrypoint vllm eugr/spark-vllm-b12x:latest serve /models/nvidia/Qwen3.8-Flash-Next-FP4-Local \
  --served-model-name qwen-next --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 --mamba-cache-mode align --enable-prefix-caching --enable-chunked-prefill \
  --dtype bfloat16 --kv-cache-dtype fp8 --quantization modelopt_mixed --block-size 16 --load-format b12x \
  --max-model-len 32768 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --gdn-decode-kernel b12x --linear-backend b12x --moe-backend b12x --no-enable-flashinfer-autotune \
  --mm-encoder-tp-mode data --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":4,"video":0}' \
  --compilation-config '{"pass_config":{"fuse_act_quant":true}}' --gpu-memory-utilization 0.8
