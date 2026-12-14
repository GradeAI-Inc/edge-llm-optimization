#!/usr/bin/env python3
"""Screening benchmark (~1/5 of the full run's generated tokens) for the MTP experiments.

One server; configurations are switched at runtime through mtpopt/active.env. Each round sends the same
32 grading requests at once (students 5-9 from results_mtp_base_a.json -- disjoint from the students used
to calibrate #1 and train #4 -- fixed seeds, max_tokens 1500, no OCR) and records wall time, generated
tokens and the server's spec-decode counters for that window. A warm-up round runs first so every
measured round sees the same prefix-cache state. Order is A B C ... then reversed, to cancel drift.

usage: screen.py <server_log> <out.json> <name=ENV1=v1,ENV2=v2 | name=> ...
"""
import concurrent.futures as cf, json, os, re, statistics as st, sys, time, urllib.request

import bench

N_REQ, MAX_TOKENS = 32, 1500
K = int(os.environ.get("SCREEN_K", "3"))  # num_speculative_tokens of the running server
ACC = re.compile(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens, Per-position acceptance rate: ([0-9., ]+)")


def requests():
    qs = json.load(open(bench.RUBRIC))["content"]["questions"]
    S = list(json.load(open("results_mtp_base_a.json"))["students"].values())[5:10]
    jobs = [(q, s["transcript"]) for s in S for q in qs][:N_REQ]
    return [{"model": "qwen27b", "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 7 + i,
             "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": bench.build_grade_prompt(q, t)}]}
            for i, (q, t) in enumerate(jobs)]


def post(body):
    req = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["usage"]["completion_tokens"]


def lines(log):
    return open(log, errors="replace").read().splitlines()


def acceptance(log_lines):
    acc = dra = 0; pos = [0.0] * K; steps = 0.0
    for line in log_lines:
        m = ACC.search(line)
        if m:
            a, d = int(m.group(1)), int(m.group(2))
            r = [float(x) for x in m.group(3).replace(" ", "").strip(",").split(",") if x][:K]
            acc += a; dra += d; steps += d / K
            pos = [p + x * d / K for p, x in zip(pos, r)]
    return {"accept_len": round(1 + acc / max(steps, 1), 3), "per_position": [round(p / max(steps, 1), 3) for p in pos],
            "request_steps": int(steps)}


def run_round(log, name, env, bodies):
    open("mtpopt/active.env", "w").write("".join(f"{k}={v}\n" for k, v in env.items()))
    time.sleep(3)
    start = len(lines(log))
    t0 = time.time()
    with cf.ThreadPoolExecutor(N_REQ) as ex:
        toks = list(ex.map(post, bodies))
    wall = time.time() - t0
    time.sleep(12)  # let the 10 s metrics interval covering the tail land in the log
    res = {"config": name, "wall_s": round(wall, 1), "tokens": sum(toks), "tok_per_s": round(sum(toks) / wall, 1),
           **acceptance(lines(log)[start:])}
    # approximate engine step time: all N_REQ requests run together for most of the round
    res["step_ms"] = round(1000 * wall / max(res["request_steps"] / N_REQ, 1), 1)
    print(json.dumps(res), flush=True)
    return res


def main():
    log, out = sys.argv[1], sys.argv[2]
    configs = []
    for spec in sys.argv[3:]:
        name, _, rest = spec.partition("=")
        configs.append((name, dict(kv.split("=", 1) for kv in rest.split(",") if kv)))
    bodies = requests()
    run_round(log, "warmup", {}, bodies)
    results = [run_round(log, n, e, bodies) for n, e in configs + configs[::-1]]
    open("mtpopt/active.env", "w").write("")
    base = [r["tok_per_s"] for r in results if r["config"] == configs[0][0]]
    print(f"\n{'config':16s} {'tok/s (each round)':24s} {'mean':>7s} {'vs ' + configs[0][0]:>12s} {'accept len':>11s}")
    summary = []
    for name, _ in configs:
        rs = [r for r in results if r["config"] == name]
        t = [r["tok_per_s"] for r in rs]
        row = {"config": name, "tok_per_s": t, "mean": round(st.mean(t), 1),
               "rel": round(st.mean(t) / st.mean(base) - 1, 4), "accept_len": round(st.mean(r["accept_len"] for r in rs), 3),
               "per_position": [round(st.mean(r["per_position"][i] for r in rs), 3) for i in range(K)]}
        summary.append(row)
        print(f"{name:16s} {str(t):24s} {row['mean']:7.1f} {100 * row['rel']:+11.1f}% {row['accept_len']:11.3f}")
    json.dump({"rounds": results, "summary": summary}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
