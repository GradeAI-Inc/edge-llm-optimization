#!/usr/bin/env python3
"""Throughput probe: 64 real grading prompts (fixed transcripts + seeds), 32 in parallel.
usage: tput.py <label>   -> prints wall time, completion tokens and aggregate tok/s"""
import concurrent.futures as cf, json, os, sys, time
import bench
HERE = os.path.dirname(os.path.abspath(__file__))
qs = json.load(open(bench.RUBRIC))["content"]["questions"]
S = json.load(open(os.path.join(HERE, "results_q27.json")))["students"]
jobs = [(q, s["transcript"], 7 + 1000 * rep) for rep in range(1) for s in S.values() for q in qs][:64]
def one(j):
    q, t, seed = j
    r = bench.post("http://localhost:8000/v1", {"model": "qwen27b", "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed,
                   "max_tokens": 16000, "messages": [{"role": "user", "content": bench.build_grade_prompt(q, t)}]})
    return r["usage"]["completion_tokens"]
t0 = time.time()
with cf.ThreadPoolExecutor(32) as ex:
    toks = list(ex.map(one, jobs))
dt = time.time() - t0
line = f"{sys.argv[1]:28s} wall {dt:6.1f}s  tokens {sum(toks):6d}  {sum(toks)/dt:6.1f} tok/s"
print(line); open(os.path.join(HERE, "tput.log"), "a").write(line + "\n")
