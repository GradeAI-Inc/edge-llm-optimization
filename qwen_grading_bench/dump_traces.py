#!/usr/bin/env python3
"""Replay saved grading traces (prompt + the 27B's own reasoning and answer) through a server started with
MTPOPT_DUMP, as prefill-only requests, so the MTP proposer sees -- and the patch dumps -- the target hidden
states for every token. Requests go one at a time; meta.json records each sequence's prompt/total length.

usage: dump_traces.py <dump_dir> <split> <results_tag> [students=0,1,..] [reps=0,1,..]
Sequences are appended to <dump_dir>/meta.json in send order, each labelled with <split>.
"""
import json, os, sys, urllib.request

import bench

BASE = "http://localhost:8000"


def post(path, payload):
    req = urllib.request.Request(BASE + path, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def main():
    out, split, tag = sys.argv[1], sys.argv[2], sys.argv[3]
    students = {int(x) for x in sys.argv[4].split(",")} if len(sys.argv) > 4 else None
    reps = {int(x) for x in sys.argv[5].split(",")} if len(sys.argv) > 5 else None
    qs = {q["question_id"]: q for q in json.load(open(bench.RUBRIC))["content"]["questions"]}
    S = json.load(open(f"results_{tag}.json"))["students"]
    meta_path = os.path.join(out, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else []
    for si, (name, s) in enumerate(S.items()):
        if students is not None and si not in students:
            continue
        for ri, run in enumerate(s["runs"]):
            if reps is not None and ri not in reps:
                continue
            for qid, r in run.items():
                if not r.get("reasoning") and not r.get("content"):
                    continue
                msgs = [{"role": "user", "content": bench.build_grade_prompt(qs[qid], s["transcript"])}]
                prompt = post("/tokenize", {"model": "qwen27b", "messages": msgs, "add_generation_prompt": True})["tokens"]
                head = post("/detokenize", {"model": "qwen27b", "tokens": prompt[-4:]})["prompt"]
                think = "" if head.rstrip().endswith("<think>") else "<think>\n"
                answer = f"{think}{r.get('reasoning') or ''}\n</think>\n\n{r.get('content') or ''}"
                ans = post("/tokenize", {"model": "qwen27b", "prompt": answer, "add_special_tokens": False})["tokens"]
                post("/v1/completions", {"model": "qwen27b", "prompt": prompt + ans, "max_tokens": 1, "temperature": 0})
                meta.append({"split": split, "student": name, "rep": ri, "qid": qid, "prompt_len": len(prompt),
                             "total_len": len(prompt) + len(ans)})
                print(f"{len(meta):4d} {name[:10]} r{ri} {qid} prompt {len(prompt)} answer {len(ans)}", flush=True)
                json.dump(meta, open(meta_path, "w"), indent=1)


if __name__ == "__main__":
    main()
