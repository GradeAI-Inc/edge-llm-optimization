#!/usr/bin/env python3
"""Two-stage grading benchmark (mirrors the GradeAI pipeline): VLM OCR of each
student's pages, then per-question rubric grading on the transcription.

usage: bench.py --model qwen27b --tag q27 [--repeats 3] [--base http://localhost:8000/v1]
"""
import argparse, base64, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
QUIZ = "/home/sawyer/demo_quiz1"
RUBRIC = os.path.join(QUIZ, "ECS20_Quiz_1_Solution_pdf_20260410_132250_rubric_855a2f4f.json")

OCR_PROMPT = """This is one page of a student's handwritten answers to a discrete math quiz. Transcribe it faithfully.

Rules:
- First line: `Name: <name as written>`; second line: `Student ID: <id as written>` (leave blank if not filled in).
- Then for each question on the page, write `## Q<n>` followed by exactly what the student wrote. Do NOT transcribe the printed question text, only the student's handwriting.
- Use Unicode for logic and math (¬ ∧ ∨ → ≡ ∀ ∃ ∈ ℤ ℝ ℕ, x², Σ with limits written as Σ_{i=0}^{3}).
- Reproduce truth tables as markdown tables with every cell, including the printed a/b columns.
- Mark crossed-out writing as ~~text~~. Write [blank] for a question with no answer.
- Never correct the student's mistakes, fill in missing parts, or guess what they meant."""

GRADE_PROMPT = """You are grading one question of a student's quiz against an instructor rubric.

## Question {qid} (max {max_score} points)
{question_text}

## Reference solution
{standard_answer}

## Scoring mode: {mode}
{mode_rules}

## Micro-deductions (each may be applied at most once; total capped at {micro_cap})
{micro_rules}

## Student's full transcribed submission (OCR of handwriting; the answer to {qid} is under ## Q{qnum})
{transcript}

Grade ONLY question {qid}. Equivalent notation and valid alternative methods deserve credit; judge the student's answer, not the OCR formatting.
Respond with a single JSON object and nothing else:
{json_shape}"""

DEDUCTIVE_SHAPE = '{"deductions": ["<rule id>", ...], "micro_deductions": ["<micro id>", ...], "rationale": "<one or two sentences>"}'
BANDED_SHAPE = '{"band": "<band id>", "micro_deductions": ["<micro id>", ...], "rationale": "<one or two sentences>"}'


TIMEOUT = 1800  # seconds per HTTP request; raise for slow (e.g. storage-offloaded) servers


def post(base, payload, timeout=None):
    timeout = timeout or TIMEOUT
    req = urllib.request.Request(base + "/chat/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def render_pages(outdir):
    os.makedirs(outdir, exist_ok=True)
    cache = {}
    for f in sorted(os.listdir(QUIZ)):
        if f.startswith("ECS20_Quiz_1_") and f.endswith(".pdf") and "empty" not in f:
            stem = os.path.join(outdir, f[:-4])
            if not os.path.exists(stem + "-1.png"):
                subprocess.run(["pdftoppm", "-r", "144", "-png", os.path.join(QUIZ, f), stem], check=True)
            cache[f] = stem
    return cache


def page_png(cache, ref):
    f, n = ref.split(":")
    stem = cache[f]
    for cand in (f"{stem}-{n}.png", f"{stem}-{int(n):02d}.png"):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(ref)


def ocr_page(base, model, png):
    b64 = base64.b64encode(open(png, "rb").read()).decode()
    t0 = time.time()
    r = post(base, {"model": model, "temperature": 0.0, "max_tokens": 3000,
                    "chat_template_kwargs": {"enable_thinking": False},
                    "messages": [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": OCR_PROMPT}]}]})
    return r["choices"][0]["message"]["content"], time.time() - t0, r["usage"]


def build_grade_prompt(q, transcript):
    mode = q["scoring_mode"]
    micro = "\n".join(f'- {m["id"]}: -{m["deduction"]} {m["description"]}' for m in q.get("micro_deduction_rules", [])) or "(none)"
    if mode == "banded":
        rules = "Pick the single band that best describes the answer:\n" + "\n".join(
            f'- {b["id"]}: {b["points"]} pts. {b["description"]}' for b in q["banded_criteria"])
        shape = BANDED_SHAPE
    else:
        rules = (f"Start from {q['max_score']} and subtract each deduction rule that applies (minimum 0):\n"
                 + "\n".join(f'- {d["id"]}: -{d["deduction"]} {d["description"]}' for d in q["deduction_rules"]))
        shape = DEDUCTIVE_SHAPE
    return GRADE_PROMPT.format(qid=q["question_id"], qnum=q["question_id"][1:], max_score=q["max_score"],
                               question_text=q["question_text"], standard_answer=q["standard_answer"],
                               mode=mode, mode_rules=rules, micro_cap=q.get("micro_deduction_cap", 0),
                               micro_rules=micro, transcript=transcript, json_shape=shape)


def score_from(q, obj):
    micro_ids = {m["id"]: m["deduction"] for m in q.get("micro_deduction_rules", [])}
    micro = min(sum(micro_ids.get(m, 0) for m in set(obj.get("micro_deductions") or [])), q.get("micro_deduction_cap", 0))
    if q["scoring_mode"] == "banded":
        bands = {b["id"]: b["points"] for b in q["banded_criteria"]}
        base = bands[obj["band"]]
    else:
        rules = {d["id"]: d["deduction"] for d in q["deduction_rules"]}
        base = q["max_score"] - sum(rules[d] for d in set(obj.get("deductions") or []) if d in rules)
    return round(max(0.0, min(q["max_score"], base - micro)), 2)


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    return json.loads(m.group(0)) if m else None


def grade_question(base, model, q, transcript, seed):
    prompt = build_grade_prompt(q, transcript)
    t0 = time.time()
    for attempt in range(3):
        r = post(base, {"model": model, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed + attempt * 1000,
                        "max_tokens": 16000, "messages": [{"role": "user", "content": prompt}]})
        msg = r["choices"][0]["message"]
        try:
            obj = parse_json(msg["content"])
            return {"score": score_from(q, obj), "raw": obj, "secs": round(time.time() - t0, 1),
                    "completion_tokens": r["usage"]["completion_tokens"], "attempts": attempt + 1,
                    "reasoning": msg.get("reasoning_content") or msg.get("reasoning"), "content": msg["content"]}
        except Exception as e:
            err = f"{type(e).__name__}: {e}; content={str(msg.get('content'))[:300]}"
    return {"score": None, "error": err, "secs": round(time.time() - t0, 1), "attempts": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="http://localhost:8000/v1")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=1800, help="per-request HTTP timeout (s)")
    ap.add_argument("--students", help="comma-separated student indices (0-based) to include; default all")
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every grading seed (calibration runs)")
    ap.add_argument("--transcripts-from", help="results_<tag>.json whose transcripts to grade instead of running OCR")
    a = ap.parse_args()
    global TIMEOUT
    TIMEOUT = a.timeout

    ref = json.load(open(os.path.join(HERE, "reference.json")))["students"]
    if a.students:
        keep = {int(i) for i in a.students.split(",")}
        ref = {n: s for i, (n, s) in enumerate(ref.items()) if i in keep}
    qs = json.load(open(RUBRIC))["content"]["questions"]
    cache = render_pages(os.path.join(HERE, "pages"))
    out = {"model": a.model, "tag": a.tag, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "students": {}}

    if a.transcripts_from:  # skip OCR; grade another run's transcripts (OCR-swap experiments)
        src = json.load(open(a.transcripts_from))["students"]
        out["transcripts_from"] = os.path.abspath(a.transcripts_from); out["ocr_secs"] = 0.0
        for name in ref:
            out["students"][name] = {"transcript": src[name]["transcript"], "ocr_page_secs": [], "runs": []}
        print(f"[{a.tag}] transcripts from {a.transcripts_from}", flush=True)
    else:
        ocr_stage(a, ref, cache, out)
    grade_stage(a, qs, out)


def ocr_stage(a, ref, cache, out):
    # Stage 1: OCR
    t_ocr = time.time()
    jobs = {(name, p): page_png(cache, p) for name, s in ref.items() for p in s["pages"]}
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(ocr_page, a.base, a.model, png): k for k, png in jobs.items()}
        ocr = {futs[f]: f.result() for f in cf.as_completed(futs)}
    out["ocr_secs"] = round(time.time() - t_ocr, 1)
    for name, s in ref.items():
        pages = [ocr[(name, p)] for p in s["pages"]]
        out["students"][name] = {"transcript": "\n\n".join(t for t, _, _ in pages),
                                 "ocr_page_secs": [round(x, 1) for _, x, _ in pages], "runs": []}
    print(f"[{a.tag}] OCR done in {out['ocr_secs']}s", flush=True)


def grade_stage(a, qs, out):
    # Stage 2: grading, `repeats` independent runs
    t_grade = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {}
        for rep in range(a.repeats):
            for name, s in out["students"].items():
                for q in qs:
                    futs[ex.submit(grade_question, a.base, a.model, q, s["transcript"], 1000 * rep + 7 + a.seed_offset)] = (rep, name, q["question_id"])
        res = {}
        for i, f in enumerate(cf.as_completed(futs), 1):
            res[futs[f]] = f.result()
            if i % 20 == 0:
                print(f"[{a.tag}] graded {i}/{len(futs)}", flush=True)
    out["grade_secs"] = round(time.time() - t_grade, 1)
    for rep in range(a.repeats):
        for name, s in out["students"].items():
            s["runs"].append({q["question_id"]: res[(rep, name, q["question_id"])] for q in qs})
    path = os.path.join(HERE, f"results_{a.tag}.json")
    json.dump(out, open(path, "w"), indent=1, ensure_ascii=False)
    print(f"[{a.tag}] grading done in {out['grade_secs']}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
