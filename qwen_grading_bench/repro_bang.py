#!/usr/bin/env python3
"""Reproduce DSpine's stray-'!' corruption: replay the 7 corrupted grading requests (+ others to fill the batch)
with temperature sampling and logprobs, and report every '!' token with its logprob and context."""
import concurrent.futures as cf, json, sys, time, urllib.request
import bench
qs = {q["question_id"]: q for q in json.load(open(bench.RUBRIC))["content"]["questions"]}
S = json.load(open("results_q27_dspine.json"))["students"]
CASES = [("Alex Placeholderson", "q5", 1007), ("Jordan Testaccount", "q5", 7), ("Jordan Testaccount", "q5", 1007),
         ("Riley Fictional", "q5", 1007), ("Morgan Sandboxuser", "q5", 1007), ("Quinn Sampleonly", "q5", 7),
         ("Quinn Sampleonly", "q3", 1007), ("Riley Fictional", "q5", 7)]
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 1
temp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6

def one(c):
    n, q, seed = c
    body = {"model": "qwen27b", "temperature": temp, "top_p": 0.95, "top_k": 20, "seed": seed, "max_tokens": 16000,
            "messages": [{"role": "user", "content": bench.build_grade_prompt(qs[q], S[n]["transcript"])}]}
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=7200))
    m = r["choices"][0]["message"]
    text = (m.get("reasoning_content") or "") + "\n<<ANSWER>>\n" + (m.get("content") or "")
    bad = [(i, None, text[max(0, i - 40):i + 25].replace("\n", " ")) for i in range(len(text))
           if text[i] == "!" and text[i + 1:i + 2] != "="]
    return n.split()[0], q, seed, r["usage"]["completion_tokens"], bad

t0 = time.time()
with cf.ThreadPoolExecutor(32) as ex:
    res = list(ex.map(one, CASES * reps))
total = 0
for n, q, seed, ntok, bad in res:
    total += len(bad)
    print(f"{n:7s} {q} seed {seed:5d} tokens {ntok:5d} '!' tokens {len(bad)}", *[f"\n    @{i} lp={lp} {ctx!r}" for i, lp, ctx in bad[:6]])
print(f"TOTAL '!' tokens: {total} in {time.time()-t0:.0f}s")
