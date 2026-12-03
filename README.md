# 📄 AI Research Assistant for Academic Papers

A Streamlit chatbot that answers questions about one uploaded academic paper, with
page citations, and refuses when the paper does not contain the answer.

The first version sent only the first 3,000 characters of the paper to Gemini, so the
model could only see about two-thirds of page 1 (3,000 of its 4,584 characters). This version retrieves the relevant
passages from the whole paper (retrieval-augmented generation, RAG), returns a
validated JSON answer with page citations, and is measured against the old behaviour
with `eval.py`.

## Results

All numbers below come from `eval.py` against an 8-page IEEE paper
(`gemini-2.5-flash-lite`, `gemini-embedding-2`, k = 5, threshold 0.60). The answer part
ran in two sessions because of the free-tier quota: 7 questions on 2026-12-01 and 13 on
2026-12-03. Code, prompt, model and temperature were the same in both sessions. Each
record in `eval_results.json` carries its `run_date`.

**Part A: retrieval, all 20 questions, no LLM calls**

| Metric (15 in-scope questions unless noted) | @1 | @3 | @5 |
|---|---|---|---|
| Page recall: a top-k chunk is on a gold page | 10/15 | 15/15 | 15/15 |
| Evidence recall: a top-k chunk is on a gold page **and** contains the answer keywords | 6/15 | 12/15 | 15/15 |

| Metric | Result |
|---|---|
| MRR@5 (page level) | 0.822 |
| Off-topic questions refused by the score gate | 2/2 |
| Same-domain questions the paper can't answer, refused by the gate | 0/3 |
| In-scope questions wrongly refused by the gate | 0/15 |
| In-scope answers present in the baseline's first 3,000 chars | 3/15 |

**Part B: answers, all 20 questions, baseline vs RAG**

| Metric | Baseline (`[:3000]`) | RAG |
|---|---|---|
| Correct answer (15 in-scope) | 3/15 | **14/15** |
| Citation points to a gold page | 3/15 | 14/15 |
| Wrong "not in the paper" (in-scope) | 11/15 | 1/15 |
| Confident but wrong (`found=true`, wrong answer) | 1/15 | 0/15 |
| Correct refusal (5 out-of-scope) | 5/5 | 5/5 |
| LLM calls (20 questions) | 20 | 19 |
| Retries / invalid JSON after retry | 0 / 0 | 1 / 0 |
| Prompt tokens, total over 20 questions | 17,746 | 23,216 |
| Prompt tokens, mean per question that called the LLM | 887 (n = 20) | 1,290 (n = 18) |
| Latency, median / max | 0.66 s / 4.25 s | 1.44 s / 5.18 s |

How to read this:

- **The baseline answers correctly only when the answer is in its context.** Its 3
  correct answers (q01, q02, q03) are exactly the 3 questions whose answers appear in the
  first 3,000 characters.
- **The baseline wrongly refused 11 questions.** Their answers are in the paper, but
  the baseline only saw part of page 1, so "the paper does not state" is a false claim
  about the paper.
- **The baseline answered confidently but wrongly on the tilt-angle sensor question
  (q14).** It returned `found=true`, cited page 1, and named only "the sensor that reads
  the feedback system". The paper names a rotary encoder on page 6, and RAG answered that
  with a page-6 citation.
- **The citation check did not catch q14:** page 1 was in the baseline's context, so the
  citation was valid. The check only verifies that a cited page was in the context, not
  that the page supports the claim. Faithfulness is not measured here.
- **RAG's one miss (q12, "why is a cascade PID needed?") is a retrieval miss.**
  - The explicit sentence ("cascade PID control is needed for double dynamics invers",
    page 8) is in the chunk ranked 10th.
  - The top 5 only had a partial statement on page 6, and the model answered
    `found=false`.
  - Page recall counted q12 as a hit because another chunk of page 8 was retrieved, and
    evidence recall did too because the keyword `invers` also matches the partial page-6
    text.
  - Both retrieval metrics overstate q12. The answer key was not changed after seeing
    this.
- **Page recall was too lenient.** A page has 4-6 chunks, so "right page" is not "right
  passage". With evidence recall, k = 3 would miss the answer chunk for 3 questions (q02,
  q03, q10), which supports keeping k = 5.
- **Cost:** RAG uses +31% prompt tokens in total (+45% per LLM call), because each call
  carries ~5 chunks. Gate refusals partly offset this: 2 questions cost 0 LLM calls. RAG
  adds about +0.8 s median latency (query embedding plus a longer prompt). The maxima are
  single outliers: the baseline's 4.25 s came right after a rate-limit wait; RAG's 5.18 s
  (q06) has no recorded cause.
- **Limits of this evaluation:**
  - 15 in-scope questions, so one question moves a rate by about 7 points.
  - A single answer per question at temperature 0.2, run across two dates.
  - Correctness is keyword-based.
  - The baseline also uses the old, column-mixing text extraction, so the gap includes
    the extraction fix, not only retrieval.

## Architecture

```
INDEXING (once per uploaded PDF)
  PDF ──► text per page ──► sentence chunks ──► batch embedding ──► unit-norm matrix
          (2-column aware)   ≤1000 chars,        gemini-embedding-2   (n_chunks × 3072)
                             15% overlap,        retrieval_document   + page number
                             never cross a page                       + model name

QUERY (each question)
  question ──► embed (same model, retrieval_query) ──► scores = vectors · q ──► top-5
                                                                           │
                         top-1 score < 0.60 ? ── yes ──► refuse, no LLM call
                                                                           │ no
  prompt: rules + [page N] excerpts + last 3 turns + question ──► Gemini (T = 0.2)
                                                                           │
  parse JSON ──► Pydantic {answer, citations, found} ──► cited pages ⊆ context pages?
                     │ invalid: 1 retry with the error message, then a safe "not found"
                     ▼
              answer + page citations + retrieved chunks shown in the UI
```

The summary tab is deliberately **not** RAG. A summary needs the whole paper, and an
8-page paper (~33k characters) fits in Gemini's context, so all pages are sent (capped at
120k characters).

## Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Read left column, then right column; full-width title read first | `pdfplumber` reads IEEE two-column pages line by line across both columns, mixing sentences | Heuristic gutter detection; a figure caption spanning both columns mid-page is split |
| Chunks ≤ 1000 chars (~200-250 tokens), sentence boundaries, 15% overlap | ~4,200 chars per page → 4-6 chunks per page: precise page citations, one topic per vector | Below the common 300-800-token range; PDF line breaks hide paragraphs, so splitting is by sentence; equation blocks become noisy chunks |
| Chunks never cross a page | Every chunk has exactly one page number for citations and Recall@k | A sentence across a page break is split |
| Embedding model picked at runtime via `genai.list_models()` (`embedContent`) | No hard-coded model that may disappear; override with `EMBEDDING_MODEL` | Different model → different scores → the threshold must be re-calibrated |
| No vector DB: exact `numpy` dot product over unit vectors | 44 × 3072 vectors; exact search is instant and has 100% recall | Would need an ANN index (HNSW/IVF) for thousands of documents |
| k = 5 | Evidence recall@3 is 12/15 vs 15/15 at k = 5; context size similar to the old baseline | +31% prompt tokens in total vs baseline; q12's answer chunk was still at rank 10 |
| Score gate at 0.60, refuse before the LLM | Cheapest signal for off-topic questions; saves an LLM call | Cannot catch same-domain unanswerable questions (they score like real ones). Those rely on the LLM's `found=false` |
| Threshold set below the midpoint of the gap | A wrong refusal can't be recovered; a wrong pass can still be caught by `found=false` | More LLM calls on borderline questions |
| Threshold calibrated on a separate 16-question set | Tuning on the eval set would inflate refusal accuracy | Small set, only approximate |
| JSON via prompt + Pydantic + citation check + 1 retry | SDK 0.3.0 has no JSON mode; validation also catches invented page numbers | One extra LLM call when the output is invalid |
| `[page N]` labels only | With `[S1 \| page 7]` the model cited excerpt numbers instead of pages; the validator caught it during development | n/a |
| Retrieval uses the current question only; history is in the prompt | Appending earlier questions to the query would let off-topic questions pass the gate | Follow-ups like "what is it made of?" can be refused. Fix: LLM query rewriting (+1 call) |
| Temperature 0.2 | Keep answers close to the retrieved text | Less varied wording |
| Index cached in `.cache/` (key: PDF hash + model + chunk params) | Free tier counts each text in a batch as one embed request (100/min) | Disk cache must be cleared if the code changes chunking without changing params |

**Threshold calibration** (`calibrate_threshold.py`, 16 questions, none reused in `eval.py`):

- In-scope top-1 scores: 0.677-0.763.
- Off-topic top-1 scores: 0.514-0.553.
- Same-domain unanswerable top-1 scores: 0.607-0.736.

Off-topic questions separate cleanly. Same-domain unanswerable questions overlap with
real ones, which is why there are two layers of refusal (score gate + `found=false`).

## Evaluation method

```bash
venv/bin/python eval.py --retrieval-only   # Part A only, 0 LLM calls
venv/bin/python eval.py                    # Part A + Part B (cap: --max-llm-calls, default 14; checkpointed)
```

**Dataset:** 20 hand-written questions on my own paper (`eval.py: DATASET`):

- 15 in-scope, spread over pages 1-8, 3 of them in Indonesian.
- 5 out-of-scope: 2 off-topic, 3 same-domain but not in the paper.

**Metrics:**

- **Retriever:** page recall@k (a gold page appears in the top-k chunks), evidence
  recall@k (a top-k chunk on a gold page contains the answer keywords), and MRR. These
  are measured separately from the generator, so a wrong answer can be traced to
  retrieval or to generation. Both recall metrics are approximations: page recall
  ignores which passage was retrieved, and evidence recall depends on how specific the
  keywords are (see q12).
- **Answer correctness:** `found=true` and every required keyword (with alternatives,
  e.g. `1.57 | π/2`) appears in the answer. This is deterministic and needs no
  LLM-as-judge calls. Paraphrases can be marked wrong, so every answer is printed for
  manual review.
- **Gold-key check:** before running, `eval.py` asserts that each required keyword
  exists on its gold page, which catches typos in the answer key.
- **Refusal:** out-of-scope questions count as correct when `found=false`. In-scope
  questions with `found=false` count as wrong refusals.
- **Cost:** tokens from `countTokens` on the actual prompts and outputs (all attempts),
  plus wall-clock latency.

**Baseline:** the old app's extraction, then `[:3000]`, with the same prompt and JSON
schema. Only the context selection differs.

**Quota:** the free tier allowed 20 generate requests per day for
`gemini-2.5-flash-lite` (observed 2026-12-01; resets at midnight Pacific time). Part B
needs ~39 calls, so it runs with a hard call cap and a per-question checkpoint and was
finished across two quota windows. The first 7 questions were a subset fixed before any
results were seen; the remaining 13 were added later to cover all 20.

## Known limitations and next steps

- The citation check proves a cited page was in the context, not that it supports the
  answer (the baseline's q14 passed it with a wrong answer). Next step: a faithfulness
  check, i.e. whether each claim is supported by the cited excerpt.
- Same-domain unanswerable questions pass the score gate (0/3 refused). They are caught
  only by the LLM (`found=false`, 3/3 in Part B).
- Follow-up questions with pronouns can be refused (retrieval ignores history). Next
  step: query rewriting.
- Cross-language questions (Indonesian question, English paper) are a risk to watch:
  in calibration they had the two lowest in-scope scores (0.677, 0.709), but in the eval
  they scored 0.700-0.764 and the lowest in-scope score was an English question (0.693).
  Not enough data to say whether they are systematically lower.
- Scanned PDFs need OCR; image-only pages are skipped.
- Multi-sentence "why" answers can sit outside the top 5 (q12, rank 10). Next to try:
  reranking a larger candidate set, or hybrid BM25 + embedding retrieval. Measure both
  with evidence recall and with passage-level gold labels instead of keywords.
- Next to measure: repeated runs per question (variance), and a larger question set.

## Setup

Tested with Python 3.12.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add GEMINI_API_KEY
streamlit run app.py
```

Optional environment variables:

- `GEMINI_MODEL`: defaults to `gemini-2.5-flash-lite`.
- `EMBEDDING_MODEL`: must support `embedContent`. Re-run `calibrate_threshold.py` if
  you change it.

Other scripts:

```bash
venv/bin/python -m utils.rag paper.pdf        # index stats: chunks, sizes, norms
venv/bin/python calibrate_threshold.py        # score distribution for the threshold
venv/bin/python eval.py                       # evaluation (see above)
```

## Project structure

```
app.py                  Streamlit UI: upload → index, chat with citations, summary
config.py               models, chunking, k, threshold (with calibration notes), prompts
utils/rag.py            extraction, chunking, embedding, index cache, retrieval + gate
utils/gemini_handler.py prompt, JSON schema + validation + retry, baseline, summary
utils/pdf_parser.py     old extraction, kept only as the eval baseline
calibrate_threshold.py  threshold calibration (separate question set)
eval.py                 baseline vs RAG evaluation → eval_results.json
```
