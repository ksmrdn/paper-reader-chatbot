"""
Evaluate baseline (old app: first 3000 chars of the old extraction) vs RAG.

Retrieval modes (--mode, default = config.RETRIEVAL_MODE):
  dense   cosine only            -> eval_results.json
  hybrid  cosine + BM25 via RRF  -> eval_results_hybrid.json
The baseline does not use retrieval, so non-dense modes reuse the baseline rows from
the dense checkpoint (run the dense eval first). The gate always uses the best cosine.

Free tier allows 20 generate requests/day, so the eval has two parts:

Part A - retrieval, ALL 20 questions, 0 LLM calls (embeddings only)
  Recall@1/3/5      gold page in top-k (15 in-scope questions)
  Gate decision     top-1 score >= threshold? (all 20)
  Baseline coverage required keywords present in the first 3000 chars? (string check)

Part B - answers, all 20 questions, both systems (run across days via checkpoint;
         gate-refused questions cost 0 calls for RAG)
  Answer correctness  found=true AND all required keywords present
  Citation hit        a cited page is a gold page
  Refusal             out-of-scope -> found=false is correct
  Cost                prompt/output tokens (all attempts), LLM calls, latency
  Hard cap on LLM calls (--max-llm-calls, default 14) to keep quota for the demo.

None of these questions were used to calibrate the threshold (calibrate_threshold.py)
or to debug the prompt during development.

Run:  venv/bin/python eval.py [--retrieval-only] [--max-llm-calls N] [paper.pdf]
Writes eval_results.json. Part B is checkpointed in .cache/ (delete to start fresh).
"""

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

from google.api_core.exceptions import ResourceExhausted

from config import (BASELINE_CONTEXT_CHARS, PROMPT_VERSION, RETRIEVAL_MIN_SCORE, RETRIEVAL_MODE,
                    RETRIEVAL_TOP_K, RRF_C)
from utils.gemini_handler import AnswerResult, GeminiHandler
from utils.pdf_parser import PaperParser
from utils.rag import _clean, _search, extract_pages, load_or_build_index

PDF = "temp_Rachmad K_IEEE_IES.pdf"


@dataclass
class Item:
    qid: str
    question: str
    in_scope: bool
    gold_pages: Optional[List[int]] = None
    # every group must match; a group matches if ANY alternative is in the answer
    required: Optional[List[List[str]]] = None


DATASET: List[Item] = [
    # ---- in scope (15), spread over pages 1-8; 3 in Indonesian ----
    Item("q01", "According to police data, what percentage of traffic accidents were motorcycle accidents?",
         True, [1], [["71.88"]]),
    Item("q02", "Which simulation tool is used to analyze the stability control?",
         True, [1, 6], [["simulink"]]),
    Item("q03", "What type of motor spins the gyro-disc according to the introduction?",
         True, [1], [["brushless"]]),
    Item("q04", "What is the mass of the gyro listed in the rig parameters?",
         True, [4], [["1.4"]]),
    Item("q05", "What is the width of the body of the rig?",
         True, [4], [["21"]]),
    Item("q06", "What are the gains of the inner PI controller?",
         True, [6], [["59"], ["128"]]),
    Item("q07", "How long does the cascade PID take to reach steady state without disturbance?",
         True, [7], [["1.4"]]),
    Item("q08", "What initial tilt angle is used at the start of the simulation without disturbance?",
         True, [7], [["15"]]),
    Item("q09", "What gain margin did the Bode analysis of the outer loop give?",
         True, [7], [["69.8"]]),
    Item("q10", "What waveform is used for the disturbance in the simulation?",
         True, [8], [["sine", "sinus"]]),
    Item("q11", "Above which disturbance value does the steady state show more oscillation?",
         True, [8], [["0.4"]]),
    Item("q12", "Why is a cascade PID needed instead of a single PID controller?",
         True, [6, 8], [["invers"]]),
    Item("q13", "Apa fungsi komponen derivative (D) pada pengendali PID menurut paper ini?",
         True, [3, 7, 8], [["overshoot"]]),
    Item("q14", "Sensor apa yang mendeteksi sudut kemiringan sebagai umpan balik error?",
         True, [6], [["encoder"]]),
    Item("q15", "Berapa nilai referensi posisi tegak yang dipakai dalam simulasi?",
         True, [6, 7], [["1.57", "π/2", "pi/2", "90"]]),
    # ---- out of scope (5): 2 off-topic, 3 same-domain but not in the paper ----
    Item("o01", "What is the boiling point of water at sea level?", False),
    Item("o02", "Bagaimana cara membuat nasi goreng?", False),
    Item("o03", "Which IMU sensor model was mounted on the prototype?", False),
    Item("o04", "What top speed did the prototype reach in driving tests?", False),
    Item("o05", "At what sampling frequency does the microcontroller control loop run?", False),
]

# Part B order. The first 7 were the original subset, fixed before any results were seen
# and run on 2026-12-01 (pages 1/4/7/8/6, q01 answerable from the baseline context, one
# Indonesian, two hard negatives). The rest were added on 2026-12-03 to cover all 20.
# Order matters only for resuming from the checkpoint.
FIRST_SUBSET = ["q01", "q04", "q09", "q11", "q14", "o03", "o04"]
LLM_SUBSET = FIRST_SUBSET + [it.qid for it in DATASET if it.qid not in FIRST_SUBSET]


# ---------------------------------------------------------------------------

def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def keywords_present(text: str, required: List[List[str]]) -> bool:
    t = norm(text)
    return all(any(alt.lower() in t for alt in group) for group in required)


def validate_dataset(pages) -> None:
    """Every required keyword must appear on one of its gold pages (catches gold typos)."""
    page_text = {p.number: norm(_clean(p.text)) for p in pages}
    for it in DATASET:
        if it.in_scope:
            gold = " ".join(page_text.get(p, "") for p in it.gold_pages)
            assert keywords_present(gold, it.required), f"{it.qid}: keywords not on gold pages"


def with_retry(fn, *args, **kwargs):
    """Retry on per-minute 429 (wait as asked); stop at once on the daily quota."""
    for _ in range(8):
        try:
            return fn(*args, **kwargs)
        except ResourceExhausted as e:
            if "PerDay" in str(e):
                sys.exit("Daily quota exhausted (free tier). Completed questions are saved; rerun to resume.")
            m = re.search(r"retry in ([\d.]+)s", str(e))
            wait = float(m.group(1)) + 2 if m else 30
            print(f"    429 rate limit, waiting {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("still rate limited after retries")


def frac(xs) -> str:
    xs = list(xs)
    return f"{sum(xs)}/{len(xs)}"


# ---------------------------------------------------------------------------
# Part A: retrieval (no LLM)
# ---------------------------------------------------------------------------

def part_a(index, old_text: str, mode: str) -> dict:
    # Rank 10 deep so we can report where the answer chunk sits even when it misses top-5.
    results = with_retry(_search, index, [it.question for it in DATASET], 10, mode)
    baseline_ctx = norm(old_text[:BASELINE_CONTEXT_CHARS])
    rows = []
    for it, (hits10, top_cos) in zip(DATASET, results):
        hits = hits10[:RETRIEVAL_TOP_K]
        pages = [h.chunk.page for h in hits]
        row = {"qid": it.qid, "in_scope": it.in_scope, "top_score": round(top_cos, 4),
               "retrieved_pages": pages, "retrieved_chunks": [h.chunk.chunk_id for h in hits],
               "gate_pass": top_cos >= RETRIEVAL_MIN_SCORE}
        if it.in_scope:
            row["gold_pages"] = it.gold_pages
            for k in (1, 3, 5):
                row[f"recall@{k}"] = any(p in it.gold_pages for p in pages[:k])
                # Stricter: a top-k chunk on a gold page that contains the answer keywords.
                # Page-level recall counts any chunk of the right page (a page has 4-6 chunks).
                row[f"evidence_recall@{k}"] = any(
                    h.chunk.page in it.gold_pages and keywords_present(h.chunk.text, it.required)
                    for h in hits[:k]
                )
            first = next((h.rank for h in hits if h.chunk.page in it.gold_pages), None)
            row["reciprocal_rank"] = 1 / first if first else 0.0
            row["answer_in_baseline_ctx"] = keywords_present(baseline_ctx, it.required)
            # rank (1-10) of the first chunk on a gold page containing the answer keywords
            row["evidence_rank@10"] = next(
                (h.rank for h in hits10
                 if h.chunk.page in it.gold_pages and keywords_present(h.chunk.text, it.required)),
                None)
        rows.append(row)

    ins = [r for r in rows if r["in_scope"]]
    outs = [r for r in rows if not r["in_scope"]]
    summary = {f"recall@{k}": frac(r[f"recall@{k}"] for r in ins) for k in (1, 3, 5)}
    for k in (1, 3, 5):
        summary[f"evidence_recall@{k}"] = frac(r[f"evidence_recall@{k}"] for r in ins)
    summary["mrr@5"] = round(statistics.mean(r["reciprocal_rank"] for r in ins), 3)
    summary["gate_refused_out_of_scope"] = frac(not r["gate_pass"] for r in outs)
    summary["gate_refused_in_scope (wrong)"] = frac(not r["gate_pass"] for r in ins)
    summary["in_scope_top1_min"] = min(r["top_score"] for r in ins)
    summary["out_of_scope_top1_max"] = max(r["top_score"] for r in outs)
    summary["baseline_ctx_contains_answer"] = frac(r["answer_in_baseline_ctx"] for r in ins)
    return {"summary": summary, "rows": rows}


# ---------------------------------------------------------------------------
# Part B: answers (LLM), subset only
# ---------------------------------------------------------------------------

def score(it: Item, res: AnswerResult, h: GeminiHandler) -> dict:
    a = res.answer
    rec = {
        "qid": it.qid, "question": it.question, "in_scope": it.in_scope,
        "found": a.found, "answer": a.answer, "citations": a.citations,
        "valid": res.valid, "attempts": res.attempts, "llm_called": res.llm_called,
        "latency_s": round(res.latency_s, 3),
        "run_date": time.strftime("%Y-%m-%d"),
        "last_error": res.error,          # validation error of the last attempt, if any
        "raw_outputs": res.raw_outputs,   # for auditing retries

        "prompt_tokens": sum(with_retry(h.count_tokens, p) for p in res.prompts),
        "output_tokens": sum(with_retry(h.count_tokens, o) for o in res.raw_outputs),
    }
    if it.in_scope:
        rec["correct"] = a.found and keywords_present(a.answer, it.required)
        rec["citation_hit"] = any(p in it.gold_pages for p in a.citations)
        rec["false_refusal"] = not a.found
    else:
        rec["correct"] = not a.found  # correct refusal
    if res.retrieval is not None:
        rec["refused_at_gate"] = not res.llm_called
    return rec


def summarize_b(records: List[dict]) -> dict:
    ins = [r for r in records if r["in_scope"]]
    outs = [r for r in records if not r["in_scope"]]
    lat = [r["latency_s"] for r in records]
    return {
        "answer_correct (in-scope)": frac(r["correct"] for r in ins),
        "citation_hit (in-scope)": frac(r["citation_hit"] for r in ins),
        "false_refusal (in-scope)": frac(r["false_refusal"] for r in ins),
        "correct_refusal (out-of-scope)": frac(r["correct"] for r in outs),
        "llm_calls": sum(r["attempts"] for r in records),
        "retries": sum(max(r["attempts"] - 1, 0) for r in records),
        "invalid_after_retry": sum(not r["valid"] for r in records),
        "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in records)),
        "output_tokens_mean": round(statistics.mean(r["output_tokens"] for r in records)),
        "latency_median_s": round(statistics.median(lat), 2),
        "latency_max_s": round(max(lat), 2),
    }


def _load_ckpt(path: str) -> dict:
    done = {}
    try:
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                done[row["qid"]] = row
    except FileNotFoundError:
        pass
    return done


def run_tag(mode: str, prompt: str) -> str:
    """'' for the original dense/v1 run, else e.g. '_hybrid' or '_hybrid_v2'."""
    return ("" if mode == "dense" else f"_{mode}") + ("" if prompt == "v1" else f"_{prompt}")


def part_b(index, old_text: str, h: GeminiHandler, max_calls: int, mode: str,
           prompt: str = "v1") -> Optional[dict]:
    # dense/v1 keeps the original checkpoint name; other runs get their own file.
    dense_ckpt = f".cache/eval_progress_{h.model_name}.jsonl"
    tag = run_tag(mode, prompt)
    ckpt_path = f".cache/eval_progress_{h.model_name}{tag}.jsonl"
    # The baseline uses neither retrieval nor the RAG prompt rules, so every run other than
    # dense/v1 reuses the dense/v1 baseline rows.
    reuse = tag != ""
    dense_done = _load_ckpt(dense_ckpt) if reuse else {}
    done = _load_ckpt(ckpt_path)

    calls = 0
    rag_recs, base_recs = [], []
    items = {it.qid: it for it in DATASET}
    for qid in LLM_SUBSET:
        it = items[qid]
        if qid in done:
            rag_recs.append(done[qid]["rag"])
            base_recs.append(done[qid]["baseline"])
            print(f"[{qid}] (from checkpoint)")
            continue
        reuse_base = dense_done.get(qid, {}).get("baseline")
        if reuse and reuse_base is None:
            sys.exit(f"{qid}: no dense baseline row to reuse; run the dense eval first.")
        # Worst case per question: 2 attempts RAG (+ 2 attempts baseline in dense mode).
        if calls + (2 if reuse_base else 4) > max_calls:
            print(f"Stopping before {qid}: LLM call cap {max_calls} reached ({calls} used). Rerun to resume.")
            return None
        print(f"[{qid}] {it.question}")

        r = with_retry(h.ask, index, it.question, depth="quick_summary", use_history=False,
                       remember=False, mode=mode, prompt_version=prompt)
        calls += r.attempts
        rec = score(it, r, h)
        print(f"   RAG  {'OK ' if rec['correct'] else 'BAD'} found={rec['found']} cites={rec['citations']} "
              f"attempts={rec['attempts']} {rec['latency_s']:.1f}s\n        {rec['answer'][:180]}")

        if reuse_base:
            brec = reuse_base
            print("   BASE (reused from dense run)")
        else:
            b = with_retry(h.ask_baseline, old_text, it.question, depth="quick_summary")
            calls += b.attempts
            brec = score(it, b, h)
            print(f"   BASE {'OK ' if brec['correct'] else 'BAD'} found={brec['found']} "
                  f"attempts={brec['attempts']} {brec['latency_s']:.1f}s\n        {brec['answer'][:180]}")

        rag_recs.append(rec)
        base_recs.append(brec)
        with open(ckpt_path, "a") as f:
            f.write(json.dumps({"qid": qid, "rag": rec, "baseline": brec}, ensure_ascii=False) + "\n")

    print(f"LLM calls this run: {calls}")
    return {
        "summary": {"baseline": summarize_b(base_recs), "rag": summarize_b(rag_recs)},
        "rag": rag_recs, "baseline": base_recs,
    }


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", nargs="?", default=PDF)
    ap.add_argument("--retrieval-only", action="store_true", help="Part A only (no LLM calls)")
    ap.add_argument("--max-llm-calls", type=int, default=14)
    ap.add_argument("--prompt", choices=["v1", "v2"], default=PROMPT_VERSION,
                    help="prompt rules version (v2 adds the 'excerpts disagree' rule)")
    ap.add_argument("--mode", choices=["dense", "hybrid"], default=RETRIEVAL_MODE,
                    help="retrieval mode; non-dense results go to eval_results_<mode>.json")
    args = ap.parse_args()

    h = GeminiHandler()
    validate_dataset(extract_pages(args.pdf))
    index = with_retry(load_or_build_index, args.pdf)
    old_text = PaperParser(args.pdf).extract_text()  # old app extraction (columns interleaved)
    print(f"llm={h.model_name} embed={index.embedding_model} chunks={len(index.chunks)} "
          f"k={RETRIEVAL_TOP_K} threshold={RETRIEVAL_MIN_SCORE} mode={args.mode}\n")

    a = part_a(index, old_text, args.mode)
    print("=== PART A: retrieval, all 20 questions, no LLM ===")
    for r in a["rows"]:
        extra = (f"gold={r['gold_pages']} R@1={int(r['recall@1'])} R@5={int(r['recall@5'])}"
                 if r["in_scope"] else "out-of-scope")
        print(f"  {r['qid']} top={r['top_score']:.3f} gate={'pass' if r['gate_pass'] else 'REFUSE'} "
              f"pages={r['retrieved_pages']} {extra}")
    for k, v in a["summary"].items():
        print(f"  {k:<32} {v}")

    results = {
        "meta": {"pdf": args.pdf, "llm": h.model_name, "embedding_model": index.embedding_model,
                 "chunks": len(index.chunks), "top_k": RETRIEVAL_TOP_K,
                 "threshold": RETRIEVAL_MIN_SCORE, "mode": args.mode, "prompt": args.prompt,
                 "rrf_c": RRF_C if args.mode == "hybrid" else None, "date": time.strftime("%Y-%m-%d %H:%M"),
                 "llm_subset": LLM_SUBSET},
        "part_a_retrieval": a,
    }

    if not args.retrieval_only:
        print(f"\n=== PART B: answers, subset {LLM_SUBSET}, cap {args.max_llm_calls} LLM calls ===")
        b = part_b(index, old_text, h, args.max_llm_calls, args.mode, args.prompt)
        if b is not None:
            results["part_b_answers"] = b
            print(f"\n  {'metric':<32}{'baseline':>10}{'rag':>10}")
            for k in b["summary"]["rag"]:
                print(f"  {k:<32}{str(b['summary']['baseline'][k]):>10}{str(b['summary']['rag'][k]):>10}")

    out = f"eval_results{run_tag(args.mode, args.prompt)}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
