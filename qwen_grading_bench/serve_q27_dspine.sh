#!/usr/bin/env bash
# Qwen3.8-27B-FP8 + DSpine drafter (tencent/Qwen3.8-27B-DSpine-b16) on SGLang 0.5.22, one DGX Spark.
# Follows the DSpine README recipe with changes for GB10 (sm_121): the draft uses FA4 instead of FA3 (Hopper-only),
# the hybrid-GDN target uses FlashInfer (SGLang's SM12x choice), and the plugin is the patched copy in
# ~/ext/dspine_gb10 (sampling kernels built for sm_121a, plain verify caps without ragged graphs, and a stream
# sync that fixes NaN target rows in the eager sampled-verify path). Context 32k as in the other runs.
MRR=${MAX_RUNNING:-8}
docker rm -f bench-q27-dspine >/dev/null 2>&1
docker run -d --name bench-q27-dspine --gpus all --ipc host --network host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /opt/models/source/hf:/models:ro -v $HOME/ext/dspine_gb10:/dspine \
  -v $HOME/ext/models/Qwen3.8-27B-DSpine-b16:/draft:ro \
  -v $HOME/.cache/torch_extensions_sgl:/root/.cache/torch_extensions -v $HOME/.cache/sglang:/root/.cache \
  --entrypoint bash lmsysorg/sglang:v0.5.22-cu130 -c "pip install -q --no-deps -e /dspine && exec sglang serve \
  --model-path /models/qwen/Qwen3.8-27B-FP8 --served-model-name qwen27b --host 0.0.0.0 --port 8000 \
  --speculative-algorithm DSPINE --speculative-draft-model-path /draft --speculative-num-draft-tokens 16 \
  --tp-size 1 --dtype bfloat16 --attention-backend ${TARGET_ATTN:-flashinfer} --speculative-draft-attention-backend fa4 \
  --linear-attn-backend triton --enable-linear-replayssm-spec --mamba-ssm-dtype float32 \
  --mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size 64 --mem-fraction-static 0.80 \
  --context-length 32768 --max-running-requests $MRR --cuda-graph-max-bs-decode $MRR --min-free-slots-delay 1 \
  --sampling-backend flashinfer --reasoning-parser qwen3 --trust-remote-code ${EXTRA_ARGS:-}"
