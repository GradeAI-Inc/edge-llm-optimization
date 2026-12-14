#!/usr/bin/env python3
"""Offline copy-rate check for #3: at each answer token, would a >=MIN_N-gram match in the context
(prompt + answer so far) propose the next 3 tokens correctly? usage: copy_rate.py <tag> [min_n]"""
import json, sys
import numpy as np
from transformers import AutoTokenizer
from vllm.v1.spec_decode.ngram_proposer import _find_longest_matched_ngram_and_propose_tokens as match
import bench
tag = sys.argv[1]; MIN_N = int(sys.argv[2]) if len(sys.argv) > 2 else 4; K = 3
tok = AutoTokenizer.from_pretrained("/models/qwen/Qwen3.8-27B-FP8")
qs = {q["question_id"]: q for q in json.load(open(bench.RUBRIC))["content"]["questions"]}
pos = proposed = full = tok_acc = 0
for s in json.load(open(f"results_{tag}.json"))["students"].values():
    for run in s["runs"]:
        for qid, r in run.items():
            msgs = [{"role": "user", "content": bench.build_grade_prompt(qs[qid], s["transcript"])}]
            p = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
            a = tok.encode((r.get("reasoning") or "") + "\n</think>\n\n" + (r.get("content") or ""), add_special_tokens=False)
            seq = np.array(p + a, dtype=np.int32)
            for t in range(len(p), len(seq) - K, 2):  # every 2nd position keeps it fast
                cont = match(seq[:t], MIN_N, 8, 1 << 20, K)
                pos += 1
                if len(cont) == K:
                    proposed += 1
                    ok = 0
                    for j in range(K):
                        if cont[j] != seq[t + j]:
                            break
                        ok += 1
                    tok_acc += ok; full += ok == K
print(f"{tag}: copy draft available at {100*proposed/pos:.1f}% of answer positions; when available, "
      f"mean accepted copied tokens {tok_acc/max(proposed,1):.2f}/3, all 3 correct {100*full/max(proposed,1):.1f}%")
