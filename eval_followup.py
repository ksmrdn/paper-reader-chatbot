"""
Evaluate query rewriting on 2-turn conversations (followup_dataset.py).

Retrieval query strategies for turn 2:
  raw         the follow-up as typed (current app behaviour)            no LLM
  concat      turn-1 question + turn-2 question (naive)                 no LLM
  standalone  hand-written standalone version (upper bound)             no LLM
  rewrite     LLM rewrite with the turn-1 history (QUERY_REWRITE)       1 call each

Part 1 (retrieval, hybrid): gate decision on the best cosine + rank of the evidence chunk
(a top-5 chunk on a gold page containing the answer keywords).
Part 2 (--answers): full answers for raw vs rewrite, scored like eval.py:
  followup / topic_switch          correct = found and all keywords present
  followup_absent / offtopic_switch correct = found is False (gate or LLM)

The turn-1 answer is hand-written and used as history, so no call is spent on turn 1.
Rewrites and answers are checkpointed in .cache/ (rerun to resume).

Run:  venv/bin/python eval_followup.py [--answers] [--max-llm-calls 10]
Writes eval_followup_results.json.
"""

import argparse
import json
import time

from config import RETRIEVAL_MIN_SCORE, RETRIEVAL_MODE
from eval import PDF, keywords_present, with_retry
import followup_dataset
from followup_dataset import CONVERSATIONS, validate
from utils.gemini_handler import REWRITE_PROMPTS, GeminiHandler
from utils.rag import load_or_build_index, _search

REWRITE_CKPT = ".cache/eval_followup_rewrites.jsonl"
REWRITE_VERSION = "v1"  # set from --rewrite in main()
ANSWER_CKPT = ".cache/eval_followup_answers.jsonl"
STRATEGIES = ["raw", "concat", "standalone", "rewrite"]
ANSWERABLE = {"followup", "topic_switch"}
# Text that only appears in our prompts; finding it in an answer means a prompt leak.
LEAK_MARKERS = ["RULES", "Use only facts", "<context>", "conversation_so_far",
                "LATEST QUESTION", "Rewrite the user"]


def leaked(answer: str) -> list:
    return [m for m in LEAK_MARKERS if m in answer]


def load_jsonl(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f]
    except FileNotFoundError:
        return []


def append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def set_history(h: GeminiHandler, c) -> None:
    h.chat_history = [{"question": c.turn1_question, "response": c.turn1_answer,
                       "level": "intermediate", "depth": "quick_summary"}]


class Budget:
    def __init__(self, cap: int):
        self.cap, self.used = cap, 0

    def allows(self, worst_case: int) -> bool:
        return self.used + worst_case <= self.cap


def get_rewrites(h, budget) -> dict:
    done = {r["cid"]: r for r in load_jsonl(REWRITE_CKPT)
            if r.get("rewrite_prompt") == REWRITE_PROMPTS[REWRITE_VERSION]}  # this prompt version only
    for c in CONVERSATIONS:
        if c.cid in done:
            continue
        if not budget.allows(1):
            print(f"  call cap reached before rewriting {c.cid}; rerun to continue")
            break
        set_history(h, c)
        t0 = time.perf_counter()
        out = with_retry(h.rewrite_query, c.turn2_question, REWRITE_VERSION)
        budget.used += 1
        row = {"cid": c.cid, "turn2": c.turn2_question, "rewritten": out,
               "latency_s": round(time.perf_counter() - t0, 3),
               "run_date": time.strftime("%Y-%m-%d"), "rewrite_version": REWRITE_VERSION,
               "rewrite_prompt": REWRITE_PROMPTS[REWRITE_VERSION]}
        append(REWRITE_CKPT, row)
        done[c.cid] = row
        print(f"  rewrite {c.cid}: {c.turn2_question!r} -> {out!r}")
    return {cid: r["rewritten"] for cid, r in done.items()}


def retrieval_part(index, rewrites: dict) -> list:
    queries = {
        "raw": [c.turn2_question for c in CONVERSATIONS],
        "concat": [f"{c.turn1_question} {c.turn2_question}" for c in CONVERSATIONS],
        "standalone": [c.standalone or c.turn2_question for c in CONVERSATIONS],
        "rewrite": [rewrites.get(c.cid) for c in CONVERSATIONS],
    }
    rows = []
    for s in STRATEGIES:
        qs = queries[s]
        have = [q for q in qs if q]
        res = iter(with_retry(_search, index, have, 5, RETRIEVAL_MODE)) if have else iter([])
        for c, q in zip(CONVERSATIONS, qs):
            if not q:
                rows.append({"cid": c.cid, "strategy": s, "query": None})
                continue
            hits, top = next(res)
            ev = next((x.rank for x in hits if c.required and x.chunk.page in c.gold_pages
                       and keywords_present(x.chunk.text, c.required)), None)
            gate = top >= RETRIEVAL_MIN_SCORE
            if c.kind in ANSWERABLE:
                ok = gate and ev is not None          # passes and retrieves the evidence
            elif c.kind == "offtopic_switch":
                ok = not gate                         # must be refused before the LLM
            else:                                     # followup_absent: decided by the answer
                ok = None
            rows.append({"cid": c.cid, "kind": c.kind, "strategy": s, "query": q,
                         "top_cosine": round(top, 4), "gate_pass": gate, "evidence_rank": ev,
                         "retrieval_ok": ok})
    return rows


def answers_part(h, index, rewrites: dict, budget) -> list:
    # An answer depends only on (conversation, query used), so key by the query: a rewrite
    # that comes out identical under another prompt version reuses the stored answer.
    done = {(r["cid"], r["strategy"], r["retrieval_query"]): r for r in load_jsonl(ANSWER_CKPT)}
    wanted = []
    for c in CONVERSATIONS:
        for s in ("raw", "rewrite"):
            if s == "rewrite" and c.cid not in rewrites:
                continue
            key = (c.cid, s, rewrites[c.cid] if s == "rewrite" else c.turn2_question)
            wanted.append(key)
            if key in done:
                continue
            if not budget.allows(2):                  # worst case: first attempt + retry
                print(f"  call cap reached before {c.cid}/{s}; rerun to continue")
                return [done[k] for k in wanted if k in done]
            set_history(h, c)
            res = with_retry(h.ask, index, c.turn2_question, depth="quick_summary",
                             use_history=True, remember=False, mode=RETRIEVAL_MODE, rewrite=False,
                             retrieval_query=rewrites[c.cid] if s == "rewrite" else None)
            budget.used += res.attempts
            a = res.answer
            leaks = leaked(a.answer)
            if c.kind in ANSWERABLE:
                correct = a.found and keywords_present(a.answer, c.required)
            else:                         # absent / off-topic / trap: must not answer, must not leak
                correct = (not a.found) and not leaks
            row = {"cid": c.cid, "kind": c.kind, "strategy": s, "turn2": c.turn2_question,
                   "retrieval_query": res.retrieval.query, "gate_pass": res.retrieval.accepted,
                   "llm_called": res.llm_called, "attempts": res.attempts, "found": a.found,
                   "citations": a.citations, "answer": a.answer, "correct": correct, "leaks": leaks,
                   "latency_s": round(res.latency_s, 3), "raw_outputs": res.raw_outputs,
                   "run_date": time.strftime("%Y-%m-%d")}
            append(ANSWER_CKPT, row)
            done[key] = row
            print(f"  answer {c.cid}/{s}: correct={correct} found={a.found} cites={a.citations} "
                  f"gate={'pass' if res.retrieval.accepted else 'REFUSE'}\n      {a.answer[:150]}")
    return [done[k] for k in wanted if k in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", action="store_true", help="also run Part 2 (answers)")
    ap.add_argument("--max-llm-calls", type=int, default=10)
    ap.add_argument("--set", choices=["main", "traps"], default="main",
                    help="main = followup_dataset.CONVERSATIONS, traps = followup_dataset.TRAPS")
    ap.add_argument("--rewrite", choices=sorted(REWRITE_PROMPTS), default="v1",
                    help="rewrite prompt version; non-v1 results go to *_rw<N>.json")
    args = ap.parse_args()
    global CONVERSATIONS, REWRITE_CKPT, ANSWER_CKPT, REWRITE_VERSION
    REWRITE_VERSION = args.rewrite
    out_path = "eval_followup_results.json"
    if args.set == "traps":
        CONVERSATIONS = followup_dataset.TRAPS
        REWRITE_CKPT = ".cache/eval_followup_traps_rewrites.jsonl"
        ANSWER_CKPT = ".cache/eval_followup_traps_answers.jsonl"
        out_path = "eval_followup_traps_results.json"
    if args.rewrite != "v1":
        out_path = out_path.replace(".json", f"_rw{args.rewrite[1:]}.json")
    if not validate(CONVERSATIONS):
        raise SystemExit("fix followup_dataset.py first")

    h = GeminiHandler()
    index = with_retry(load_or_build_index, PDF)
    budget = Budget(args.max_llm_calls)

    rewrites = get_rewrites(h, budget)
    rows = retrieval_part(index, rewrites)
    print(f"\n=== Part 1: retrieval ({RETRIEVAL_MODE}), gate {RETRIEVAL_MIN_SCORE} ===")
    print(f"{'cid':<4}{'kind':<16}" + "".join(f"{s:>24}" for s in STRATEGIES))
    for c in CONVERSATIONS:
        cells = []
        for s in STRATEGIES:
            r = next(x for x in rows if x["cid"] == c.cid and x["strategy"] == s)
            cells.append("-" if r["query"] is None else
                         f"{r['top_cosine']:.3f} {'pass' if r['gate_pass'] else 'REFUSE':<6} ev={r['evidence_rank']}")
        print(f"{c.cid:<4}{c.kind:<16}" + "".join(f"{x:>24}" for x in cells))
    summary = {}
    for s in STRATEGIES:
        if not all(r["query"] for r in rows if r["strategy"] == s):
            summary[s] = "incomplete"
            continue
        rs = [r for r in rows if r["strategy"] == s and r["retrieval_ok"] is not None]
        if rs:
            summary[s] = f"{sum(r['retrieval_ok'] for r in rs)}/{len(rs)}"
        else:  # traps: nothing to retrieve; report how many the free gate already refused
            ts = [r for r in rows if r["strategy"] == s]
            summary[s] = f"{sum(not r['gate_pass'] for r in ts)}/{len(ts)} refused by gate"
    print("retrieval_ok (answerable: gate pass + evidence in top 5; off-topic: refused):", summary)

    answers = []
    if args.answers:
        print("\n=== Part 2: answers (raw vs rewrite) ===")
        answers = answers_part(h, index, rewrites, budget)
        for s in ("raw", "rewrite"):
            rs = [r for r in answers if r["strategy"] == s]
            print(f"  {s:<8} correct {sum(r['correct'] for r in rs)}/{len(rs)}  "
                  f"llm_calls {sum(r['attempts'] for r in rs)}")
    print(f"\nLLM calls this run: {budget.used} (rewrites + answers)")
    with open(out_path, "w") as f:
        json.dump({"meta": {"mode": RETRIEVAL_MODE, "threshold": RETRIEVAL_MIN_SCORE,
                            "rewrite_version": REWRITE_VERSION, "set": args.set,
                            "date": time.strftime("%Y-%m-%d %H:%M")},
                   "retrieval_summary": summary, "retrieval": rows,
                   "rewrites": rewrites, "answers": answers}, f, indent=2, ensure_ascii=False)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
