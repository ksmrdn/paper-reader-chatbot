"""
A/B test of the prompt rules (v1 vs v2) on selected questions, full ask() path
(hybrid retrieval, first attempt + retry), several samples per variant.

v2 adds rule 7: report each statement, with its page, when excerpts disagree.
Target: q11 (the paper says "more than 0.4 N" in
section C and "≥ 1/10 reference" in the conclusion).

Scoring = eval.score (same keywords, found, citations). Extra diagnostic:
unsupported_numbers = numbers in the answer that appear nowhere in the context sent.
It cannot catch an inferred threshold built from a number that does appear (q11's
"0.5 N or more": 0.5 is a row of Table 3).

Run:  venv/bin/python eval_prompt_ab.py [--qids q11] [--n 3] [--max-llm-calls 6]
Checkpoint: .cache/eval_prompt_ab.jsonl (rerun with a larger --n to add samples).
Writes eval_prompt_ab_results.json. Regressions on the other questions are measured
with the full run:  eval.py --mode hybrid --prompt v2
"""

import argparse
import json
import re
import time
from collections import defaultdict

from eval import DATASET, PDF, score, with_retry
from utils.gemini_handler import GeminiHandler
from utils.rag import load_or_build_index

CKPT = ".cache/eval_prompt_ab.jsonl"
_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def numbers(text: str) -> set:
    return {n.replace(",", ".") for n in _NUM.findall(text)}


def load_jsonl(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f]
    except FileNotFoundError:
        return []


def summarize():
    rows = load_jsonl(CKPT)
    t = defaultdict(lambda: {"n": 0, "correct": 0, "valid": 0, "retries": 0,
                             "with_unsupported_numbers": 0})
    for r in rows:
        s = t[f"{r['qid']}/{r['variant']}"]
        s["n"] += 1
        s["correct"] += r["correct"]
        s["valid"] += r["valid"]
        s["retries"] += r["attempts"] > 1
        s["with_unsupported_numbers"] += bool(r["unsupported_numbers"])
    print(f"\n  {'case/variant':<12}{'correct':>9}{'valid':>8}{'retries':>9}{'unsupp.num':>12}")
    for k in sorted(t):
        s = t[k]
        n = s["n"]
        print(f"  {k:<12}{s['correct']}/{n:<7}{s['valid']}/{n:<6}{s['retries']}/{n:<7}"
              f"{s['with_unsupported_numbers']}/{n}")
    with open("eval_prompt_ab_results.json", "w") as f:
        json.dump({"summary": t, "rows": rows}, f, indent=2, ensure_ascii=False)
    print("Wrote eval_prompt_ab_results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qids", nargs="+", default=["q11"])
    ap.add_argument("--n", type=int, default=3, help="samples per question and variant (total)")
    ap.add_argument("--max-llm-calls", type=int, default=6)
    ap.add_argument("--mode", default="hybrid")
    args = ap.parse_args()

    h = GeminiHandler()
    index = with_retry(load_or_build_index, PDF)
    items = {it.qid: it for it in DATASET}
    have = defaultdict(int)
    for r in load_jsonl(CKPT):
        have[(r["qid"], r["variant"])] += 1

    calls = 0
    for sample in range(args.n):          # interleave so a partial run stays balanced
        for qid in args.qids:
            for variant in ("v1", "v2"):
                if have[(qid, variant)] > sample:
                    continue
                if calls + 2 > args.max_llm_calls:  # worst case: first attempt + retry
                    print(f"Call cap {args.max_llm_calls} reached ({calls} used); rerun to continue.")
                    return summarize()
                it = items[qid]
                res = with_retry(h.ask, index, it.question, depth="quick_summary",
                                 use_history=False, remember=False, mode=args.mode,
                                 prompt_version=variant)
                calls += res.attempts
                rec = score(it, res, h)
                ctx = " ".join(x.chunk.text for x in res.retrieval.hits)
                rec.update({
                    "variant": variant, "sample": sample + 1, "mode": args.mode,
                    "unsupported_numbers": sorted(numbers(rec["answer"]) - numbers(ctx)),
                })
                with open(CKPT, "a") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"  {qid} {variant} #{sample + 1}: correct={rec['correct']} found={rec['found']} "
                      f"cites={rec['citations']} attempts={rec['attempts']} "
                      f"unsupported={rec['unsupported_numbers']}\n      {rec['answer'][:200]}")
    print(f"LLM calls this run: {calls}")
    summarize()


if __name__ == "__main__":
    main()
