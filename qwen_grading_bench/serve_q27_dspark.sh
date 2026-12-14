#!/usr/bin/env bash
# Qwen3.8-27B-FP8 with the DSpark drafter (doopeworld/Qwen3.8-27B-DSpark-vLLM, k=7, probabilistic drafts)
# instead of MTP-3. Every other flag matches the original q27 run.
K=${DSPARK_K:-7}; SAMPLE=${DSPARK_SAMPLE:-probabilistic}; BT=${MAX_BATCHED_TOKENS:-2048}
docker rm -f bench-q27 >/dev/null 2>&1
docker run -d --name bench-q27 --gpus all --ipc host --network host --shm-size=16g --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /opt/models/source/hf:/models:ro -v $HOME/.cache/vllm:/root/.cache/vllm -v $HOME/.cache/flashinfer:/root/.cache/flashinfer -v $HOME/.triton:/root/.triton \
  --entrypoint vllm eugr/spark-vllm-b12x:latest serve /models/qwen/Qwen3.8-27B-FP8 --served-model-name qwen27b --host 0.0.0.0 --port 8000 \
  --max-model-len 32768 --max-num-seqs 32 --gpu-memory-utilization 0.8 --kv-cache-dtype fp8 --enable-prefix-caching --max-num-batched-tokens $BT \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"/models/doopeworld/Qwen3.8-27B-DSpark-vLLM\",\"num_speculative_tokens\":$K,\"draft_sample_method\":\"$SAMPLE\"}" \
  --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":4,"video":0}'
