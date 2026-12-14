#!/usr/bin/env python3
"""Sum vLLM's periodic SpecDecoding counters in a server log (optionally from a line offset).
usage: spec_metrics.py <log> [start_line] [k]"""
import re, sys
log, start, k = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0, int(sys.argv[3]) if len(sys.argv) > 3 else 3
acc = dra = 0; pos = None; steps_w = 0.0
full_tput = []; full_steps = []; running = 0
run_pat = re.compile(r"Avg generation throughput: ([0-9.]+) tokens/s, Running: (\d+) reqs")
pat = re.compile(r"Accepted: (\d+) tokens, Drafted: (\d+) tokens, Per-position acceptance rate: ([0-9., ]+)")
for i, line in enumerate(open(log, errors="replace")):
    if i < start:
        continue
    r = run_pat.search(line)
    if r:
        running = int(r.group(2))
        if running >= 30:
            full_tput.append(float(r.group(1)))
        continue
    m = pat.search(line)
    if not m:
        continue
    if running >= 30:
        full_steps.append(int(m.group(2)) / k / running)  # engine steps in this 10 s interval
    a, d = int(m.group(1)), int(m.group(2))
    rates = [float(x) for x in m.group(3).replace(" ", "").strip(",").split(",") if x]
    steps = d / k if k else 0
    acc += a; dra += d; steps_w += steps
    pos = [p + r * steps for p, r in zip(pos, rates)] if pos else [r * steps for r in rates]
steps = dra / k if dra else 0
print(f"draft acceptance rate {acc / max(dra, 1):.3f}  mean acceptance length {1 + acc / max(steps, 1):.3f}  "
      f"per-position {[round(p / max(steps_w, 1), 3) for p in (pos or [])]}  verify steps {int(steps)}")
if full_tput:
    import statistics as st
    print(f"steady state (>=30 running, {len(full_tput)} x 10 s intervals): generation {st.mean(full_tput):.1f} tok/s "
          f"(sd {st.pstdev(full_tput):.1f}), decode step {1000 * 10 / st.mean(full_steps):.1f} ms")
