"""
Controlled experiment for the RETRY step only: old retry prompt (v1) vs new (v2).

Why not just re-run eval.py: the first attempt is unchanged by the fix and fails the
JSON format in 3 of 56 first attempts (~5%), so a 20-question re-run would show ~1 retry.
Instead, hold the failed first attempt fixed and sample only the retry:

  1. Take recorded failed first attempts from the hybrid checkpoint (q11, q12).
  2. Rebuild the exact base prompt (same hybrid retrieval, same settings as eval.py) and
     verify it: tokens(base) + tokens(v1 retry prompt) must equal the recorded
     prompt_tokens for that question. Abort if not (no LLM calls spent).
  3. For each sample, call the model with v1 and with v2, score like eval.py.

Run:  venv/bin/python eval_retry.py [--n 2] [--max-llm-calls 8]
Checkpoint: .cache/eval_retry.jsonl (append; rerun with a larger --n to add samples).
Writes eval_retry_results.json.
"""

import argparse
import json
import time
from collections import defaultdict

from eval import DATASET, keywords_present, with_retry, PDF
from utils.gemini_handler import (
    GeminiHandler, build_retry_prompt, build_retry_prompt_v1, parse_answer,
)
from utils.rag import load_or_build_index, retrieve

HYBRID_CKPT = ".cache/eval_progress_gemini-2.5-flash-lite_hybrid.jsonl"
OUT_CKPT = ".cache/eval_retry.jsonl"
CASES = ["q11", "q12"]  # hybrid questions whose first attempt failed the format


def load_jsonl(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f]
    except FileNotFoundError:
        return []


def build_cases(h: GeminiHandler, index) -> dict:
    recorded = {r["qid"]: r["rag"] for r in load_jsonl(HYBRID_CKPT)}
    items = {it.qid: it for it in DATASET}
    cases = {}
    for qid in CASES:
        rec, it = recorded[qid], items[qid]
        raw1 = rec["raw_outputs"][0]
        r = retrieve(index, it.question, mode="hybrid")
        blocks = [(x.chunk.page, x.chunk.text) for x in r.hits]
        allowed = [p for p, _ in blocks]
        try:
            parse_answer(raw1, allowed)
            raise SystemExit(f"{qid}: recorded first attempt parses fine; not a retry case")
        except ValueError as e:
            error = str(e)
        # Same settings as eval.py part_b: default level, quick_summary, no history.
        base = h.build_prompt(it.question, blocks, depth="quick_summary", use_history=False)
        v1 = build_retry_prompt_v1(base, raw1, error)
        rebuilt = with_retry(h.count_tokens, base) + with_retry(h.count_tokens, v1)
        if rebuilt != rec["prompt_tokens"]:
            raise SystemExit(f"{qid}: rebuilt prompt has {rebuilt} tokens, recorded "
                             f"{rec['prompt_tokens']}; context differs, aborting before LLM calls")
        cases[qid] = {"item": it, "allowed": allowed, "error": error,
                      "prompts": {"v1": v1, "v2": build_retry_prompt(base, error)}}
        print(f"{qid}: prompt rebuilt and verified ({rebuilt} tokens). Recorded error: {error[:80]}")
    return cases


def score(raw: str, case: dict) -> dict:
    it = case["item"]
    try:
        ans = parse_answer(raw, case["allowed"])
        return {"valid": True, "found": ans.found, "citations": ans.citations, "answer": ans.answer,
                "correct": ans.found and keywords_present(ans.answer, it.required)}
    except ValueError as e:
        return {"valid": False, "found": None, "citations": [], "answer": raw[:300],
                "correct": False, "error": str(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2, help="samples per case and variant (total)")
    ap.add_argument("--max-llm-calls", type=int, default=8)
    args = ap.parse_args()

    h = GeminiHandler()
    index = with_retry(load_or_build_index, PDF)
    cases = build_cases(h, index)

    done = load_jsonl(OUT_CKPT)
    have = defaultdict(int)
    for row in done:
        have[(row["qid"], row["variant"])] += 1

    calls = 0
    # Interleave cases and variants so a partial run stays balanced.
    for sample in range(args.n):
        for qid in CASES:
            for variant in ("v1", "v2"):
                if have[(qid, variant)] > sample:
                    continue
                if calls >= args.max_llm_calls:
                    print(f"Call cap {args.max_llm_calls} reached; rerun to continue.")
                    return summarize()
                raw = with_retry(lambda p: h.model.generate_content(
                    p, generation_config=h.generation_config).text, cases[qid]["prompts"][variant])
                calls += 1
                row = {"qid": qid, "variant": variant, "sample": sample + 1,
                       "run_date": time.strftime("%Y-%m-%d"), "raw": raw, **score(raw, cases[qid])}
                with open(OUT_CKPT, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"  {qid} {variant} #{sample + 1}: valid={row['valid']} correct={row['correct']} "
                      f"found={row['found']} cites={row['citations']}\n      {row['answer'][:150]}")
    print(f"LLM calls this run: {calls}")
    summarize()


def summarize():
    rows = load_jsonl(OUT_CKPT)
    table = defaultdict(lambda: {"n": 0, "valid": 0, "correct": 0})
    for r in rows:
        t = table[f"{r['qid']}/{r['variant']}"]
        t["n"] += 1
        t["valid"] += r["valid"]
        t["correct"] += r["correct"]
    print(f"\n  {'case/variant':<12}{'valid':>8}{'correct':>10}")
    for k in sorted(table):
        t = table[k]
        print(f"  {k:<12}{str(t['valid']) + '/' + str(t['n']):>8}{str(t['correct']) + '/' + str(t['n']):>10}")
    with open("eval_retry_results.json", "w") as f:
        json.dump({"summary": table, "rows": rows}, f, indent=2, ensure_ascii=False)
    print("Wrote eval_retry_results.json")


if __name__ == "__main__":
    main()
