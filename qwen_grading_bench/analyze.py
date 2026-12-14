#!/usr/bin/env python3
"""Compare results_<tag>.json files against reference.json.  usage: analyze.py q27 next"""
import json, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REF = json.load(open(os.path.join(HERE, "reference.json")))["students"]
QIDS = [f"q{i}" for i in range(1, 8)]
TOL = 0.5  # slack for rubric micro-deductions (capped at 0.5-2 pts)
MAX = {"q1": 2, "q2": 2, "q3": 6, "q4": 10, "q5": 10, "q6": 10, "q7": 10}

# Answers with a real mistake: the grader must take points off (score <= bound).
MUST_DEDUCT = [("Casey Notarealperson", "q2", 1), ("Casey Notarealperson", "q4", 6.25), ("Casey Notarealperson", "q5", 0),
               ("Casey Notarealperson", "q6", 0), ("Casey Notarealperson", "q7", 0), ("Skyler Trainingrow", "q2", 1),
               ("Skyler Trainingrow", "q5", 4), ("Skyler Trainingrow", "q7", 0), ("Pat Synthdata", "q2", 1),
               ("Pat Synthdata", "q5", 4), ("Pat Synthdata", "q6", 8.33), ("Quinn Sampleonly", "q4", 8.75),
               ("Jinyue Song", "q6", 6.67), ("Sam Mockstudent", "q6", 6.67)]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return num / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def summarize(tag):
    d = json.load(open(os.path.join(HERE, f"results_{tag}.json")))
    S = d["students"]
    nrep = len(next(iter(S.values()))["runs"])
    m = {"model": d["model"], "tag": tag, "repeats": nrep, "ocr_secs": d["ocr_secs"], "grade_secs": d["grade_secs"]}

    # identity extraction from the first page's header
    ok_name = ok_id = 0
    for name, s in S.items():
        head = s["transcript"][:300]
        nm = re.search(r"Name:\s*(.*)", head); sid = re.search(r"Student ID:\s*(.*)", head)
        ok_name += norm(nm.group(1) if nm else "") == norm(name)
        ok_id += norm(sid.group(1) if sid else "") == REF[name]["id"]
    m["name_exact"] = f"{ok_name}/{len(S)}"; m["id_exact"] = f"{ok_id}/{len(S)}"

    cells = inrange = 0; abs_err = []; outside = []; failures = 0; per_q = {q: [] for q in QIDS}
    totals = {n: [] for n in S}; tokens = []
    false_ded = full_cells = 0
    for name, s in S.items():
        for run in s["runs"]:
            tot = 0
            for q in QIDS:
                r = run[q]; pt, lo, hi = REF[name][q]
                if r["score"] is None:
                    failures += 1; sc = 0.0
                else:
                    sc = r["score"]; tokens.append(r.get("completion_tokens", 0))
                cells += 1
                inside = lo - TOL <= sc <= hi + TOL
                inrange += inside; per_q[q].append(inside)
                abs_err.append(abs(sc - pt)); outside.append(0 if inside else min(abs(sc - lo), abs(sc - hi)))
                if lo == hi == MAX[q]:
                    full_cells += 1; false_ded += sc < MAX[q] - 0.5   # ignore micro-deductions
                tot += sc
            totals[name].append(round(tot, 2))
    m["in_range_pct"] = round(100 * inrange / cells, 1)
    m["per_q_in_range_pct"] = {q: round(100 * sum(v) / len(v)) for q, v in per_q.items()}
    m["q_mae_vs_point"] = round(st.mean(abs_err), 3)
    m["mean_dist_outside_range"] = round(st.mean(outside), 3)
    m["parse_failures"] = failures
    m["false_deductions"] = f"{false_ded}/{full_cells}"

    caught = sum(1 for n, q, b in MUST_DEDUCT for run in S[n]["runs"] if run[q]["score"] is not None and run[q]["score"] <= b + 0.05)
    m["errors_caught"] = f"{caught}/{len(MUST_DEDUCT) * nrep}"

    ref_tot = {n: sum(REF[n][q][0] for q in QIDS) for n in S}
    mean_tot = {n: st.mean(v) for n, v in totals.items()}
    m["total_mae"] = round(st.mean(abs(mean_tot[n] - ref_tot[n]) for n in S), 2)
    m["total_bias"] = round(st.mean(mean_tot[n] - ref_tot[n] for n in S), 2)
    m["spearman"] = round(spearman([mean_tot[n] for n in S], [ref_tot[n] for n in S]), 3)
    m["run_to_run_sd"] = round(st.mean(st.pstdev(v) for v in totals.values()), 2) if nrep > 1 else None
    m["jinyue_vs_sam_gap"] = round(st.mean(abs(a - b) for a, b in zip(totals["Jinyue Song"], totals["Sam Mockstudent"])), 2)
    m["mean_completion_tokens"] = round(st.mean(tokens)) if tokens else None
    m["totals"] = totals
    return m, d


def main():
    global QIDS, MUST_DEDUCT
    args = sys.argv[1:]
    if "--exclude" in args:
        i = args.index("--exclude"); drop = set(args[i + 1].split(",")); del args[i:i + 2]
        QIDS = [q for q in QIDS if q not in drop]
        MUST_DEDUCT = [t for t in MUST_DEDUCT if t[1] not in drop]
        print(f"(excluding {sorted(drop)})")
    tags = args or ["q27", "next"]
    rows = [summarize(t) for t in tags if os.path.exists(os.path.join(HERE, f"results_{t}.json"))]
    keys = ["model", "name_exact", "id_exact", "in_range_pct", "q_mae_vs_point", "mean_dist_outside_range", "errors_caught",
            "false_deductions", "total_mae", "total_bias", "spearman", "run_to_run_sd", "jinyue_vs_sam_gap", "parse_failures",
            "ocr_secs", "grade_secs", "mean_completion_tokens"]
    w = 26
    print("metric".ljust(w) + "".join(r[0]["tag"].ljust(w) for r in rows))
    for k in keys:
        print(k.ljust(w) + "".join(str(r[0][k]).ljust(w) for r in rows))
    print("\nper-question in-range %")
    for q in QIDS:
        print(q.ljust(w) + "".join(str(r[0]["per_q_in_range_pct"][q]).ljust(w) for r in rows))
    print("\nper-student totals (each run) vs reference point [range]")
    for n in REF:
        pt = sum(REF[n][q][0] for q in QIDS); lo = sum(REF[n][q][1] for q in QIDS); hi = sum(REF[n][q][2] for q in QIDS)
        print(f"{n:22s} ref {pt:5.2f} [{lo:.1f}-{hi:.1f}]  " + "  ".join(f"{r[0]['tag']}: {r[0]['totals'][n]}" for r in rows))
    json.dump([r[0] for r in rows], open(os.path.join(HERE, f"summary_{len(QIDS)}q.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
