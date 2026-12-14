#!/usr/bin/env python3
"""Experiment #5 projection: first-position branching (top-2 at draft depth 1, a 3-token chain from each),
built only from measured inputs. vLLM has no tree path for MTP on this GDN-hybrid model, so this is an
upper bound: it charges the extra verification tokens but not the per-branch GDN state handling.

Inputs
  live k=3 per-position acceptance p1..p3 and step time         screen_ref_results.json   (config "base")
  live k=6 step time (verifies 1+6 = 7 tokens/request)          screen_k6_results.json    (config "base_k6")
  offline depth-1 top-1 / top-2 probability coverage (held out) mtp_train_report.json     ("original")
  draft step cost d (lm_head 2.37 GiB + MTP layer 0.44 GiB)     measured lm_head time + MTP layer by bandwidth
"""
import json, statistics as st

ref = json.load(open("screen_ref_results.json"))["rounds"]
k6 = json.load(open("screen_k6_results.json"))["rounds"]
rep = json.load(open("/home/sawyer/ext/models/Qwen3.8-27B-FP8-mtpgrade/mtp_train_report.json"))["original"]

base = [r for r in ref if r["config"] == "base"]
p1, p2, p3 = (st.mean(r["per_position"][i] for r in base) for i in range(3))
t3 = st.mean(r["step_ms"] for r in base)
t6 = st.mean(r["step_ms"] for r in k6 if r["config"] == "base_k6")
cov1, cov2 = rep["expected_acceptance_d1"], rep["top2_coverage_d1"]
D = 12.2 + 2.3  # ms per draft step: measured BF16 lm_head (96 rows) + MTP layer at ~200 GB/s

r = (cov2 - cov1) / (1 - cov1)       # P(second candidate accepted | first rejected), offline
a2, a3 = p2 / p1, p3 / p2            # live conditional acceptance of draft positions 2 and 3
e_base = 1 + p1 + p2 + p3
extra = (1 - p1) * r * (1 + a2 + a2 * a3)
e_branch = e_base + extra
t_branch = t6 - 3 * D                # 7 verify tokens/request like k=6, but 3 draft steps (branches batched)
ratio = (e_branch / t_branch) / (e_base / t3)
print(json.dumps({
    "live_k3_per_position": [round(p1, 3), round(p2, 3), round(p3, 3)],
    "offline_depth1_top1": round(cov1, 3), "offline_depth1_top2": round(cov2, 3),
    "p_second_candidate_given_first_rejected": round(r, 3),
    "tokens_per_step_k3": round(e_base, 3), "tokens_per_step_branching": round(e_branch, 3),
    "step_ms_k3": round(t3, 1), "step_ms_k6": round(t6, 1), "step_ms_branching_est": round(t_branch, 1),
    "projected_throughput_vs_k3": f"{100 * (ratio - 1):+.1f}%",
}, indent=1))
