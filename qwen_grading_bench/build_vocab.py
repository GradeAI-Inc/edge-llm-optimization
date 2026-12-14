#!/usr/bin/env python3
"""Build the reduced draft vocabulary for experiment #1 (runs in the vLLM container for the tokenizer).

subset = tokens the 27B emitted in calibration traces (results_<cal_tag>.json)
       U tokens of every benchmark prompt (grading prompts + OCR prompt; known before serving)
       U lowest BPE ids (earliest merges ~ most frequent) until the subset reaches N
usage: build_vocab.py <cal_tag> <N> <out.npy> [results_*.json with transcripts ...]
"""
import json, sys

import numpy as np
from transformers import AutoTokenizer

import bench

tag, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tok = AutoTokenizer.from_pretrained("/models/qwen/Qwen3.8-27B-FP8")
qs = json.load(open(bench.RUBRIC))["content"]["questions"]

emitted = set()
for s in json.load(open(f"results_{tag}.json"))["students"].values():
    for run in s["runs"]:
        for r in run.values():
            for text in (r.get("reasoning"), r.get("content")):
                if text:
                    emitted.update(tok.encode(text, add_special_tokens=False))
prompt = set(tok.encode(bench.OCR_PROMPT, add_special_tokens=False))
# each run re-OCRs, so take the grading prompts built from every saved transcript variant
transcripts = {s["transcript"] for f in sys.argv[4:] or ["results_q27.json"]
               for s in json.load(open(f))["students"].values()}
for t in transcripts:
    s = {"transcript": t}
    for q in qs:
        msgs = [{"role": "user", "content": bench.build_grade_prompt(q, s["transcript"])}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        prompt.update(tok.encode(text, add_special_tokens=False))
special = set(tok.all_special_ids) | {tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>")}
subset = emitted | prompt | special
print(f"emitted {len(emitted)}, prompt {len(prompt)}, union {len(subset)}")
i = 0
while len(subset) < N:
    subset.add(i)
    i += 1
ids = np.array(sorted(t for t in subset if 0 <= t < 248320), dtype=np.int64)
np.save(out, ids)
print(f"saved {len(ids)} ids to {out} (filled with ids < {i})")
