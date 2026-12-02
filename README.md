# 📄 AI Research Assistant for Academic Papers

A Streamlit chatbot that answers questions about one uploaded academic paper, with
page citations, and refuses when the paper does not contain the answer.

The first version sent only the first 3,000 characters of the paper to Gemini, so the
model could only see about two-thirds of page 1 (3,000 of its 4,584 characters). This version retrieves the relevant
passages from the whole paper (retrieval-augmented generation, RAG), returns a
validated JSON answer with page citations, and is measured against the old behaviour
with `eval.py`.

## Results

All numbers below come from one run of `eval.py` on 2026-12-01 against an 8-page
IEEE paper (`gemini-2.5-flash-lite`, `gemini-embedding-2`, k = 5, threshold 0.60).
Raw per-question output is in `eval_results.json`.

**Part A: retrieval, all 20 questions, no LLM calls**

| Metric | Result |
|---|---|
| Recall@1 / @3 / @5 (gold page in top-k, 15 in-scope questions) | 10/15 · 15/15 · 15/15 |
| MRR@5 | 0.822 |
| Off-topic questions refused by the score gate | 2/2 |
| Same-domain questions the paper can't answer, refused by the gate | 0/3 |
| In-scope questions wrongly refused by the gate | 0/15 |
| In-scope answers present in the baseline's first 3,000 chars | 3/15 |

**Part B: answers, fixed 7-question subset, baseline vs RAG**

| Metric | Baseline (`[:3000]`) | RAG |
|---|---|---|
| Correct answer (5 in-scope) | 1/5 | **5/5** |
| Citation points to the gold page | 1/5 | 5/5 |
| Wrong "not in the paper" (in-scope) | 3/5 | 0/5 |
| Correct refusal (2 same-domain, unanswerable) | 2/2 | 2/2 |
| Retries / invalid JSON after retry | 0 / 0 | 0 / 0 |
| Prompt tokens, mean | 888 | 1,218 |
| Output tokens, mean | 32 | 44 |
| Latency, median / max | 0.98 s / 4.25 s | 1.48 s / 1.59 s |

How to read this:

- **The baseline mostly fails because the answer is not in its context.** Only 3 of 15
  answers appear in the first 3,000 characters. Its one correct answer (q01) is the subset
  question whose answer is on page 1.
- **The baseline wrongly refused three questions** (q04, q09, q11). Their answers are in
  the paper (pages 4, 7, 8). It said "the paper does not state" them only because it saw
  part of page 1. These are wrong refusals, not correct ones.
- **The baseline answered confidently but wrongly on the tilt-angle sensor question**
  (q14). It returned `found=true`, cited page 1, and named only "the sensor that reads the
  feedback system". The paper names a rotary encoder on page 6, and RAG answered that
  correctly with a page-6 citation.
- **The citation check did not catch q14:** page 1 was in the baseline's context, so
  the citation was valid. The check only verifies that a cited page was in the context,
  not that the page supports the claim. Faithfulness is not measured here.
- **RAG costs more:** +37% prompt tokens and about +0.5 s median latency (query embedding
  plus a longer prompt). The baseline's 4.25 s maximum was a call made right after a
  rate-limit wait.
- **Recall@3 is already 15/15 on this set.** k = 3 could cut context tokens, but answer
  accuracy at k = 3 was not measured, so k stays at 5.
- **Limits of this evaluation:**
  - Part B has only 7 questions because of the free-tier quota, so one question moves a
    rate by 20 points. Treat it as direction, not proof.
  - Single run at temperature 0.2.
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
| k = 5 | Similar context size to the old baseline (fair token comparison); margin over rank-3 misses | +37% prompt tokens; Recall@3 was already 15/15 |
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
venv/bin/python eval.py                    # Part A + Part B (≤14 LLM calls, checkpointed)
```

**Dataset:** 20 hand-written questions on my own paper (`eval.py: DATASET`):

- 15 in-scope, spread over pages 1-8, 3 of them in Indonesian.
- 5 out-of-scope: 2 off-topic, 3 same-domain but not in the paper.

**Metrics:**

- **Retriever:** Recall@k (a gold page appears in the top-k retrieved chunks) and MRR.
  These are measured separately from the generator, so a wrong answer can be traced to
  retrieval or to generation.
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
`gemini-2.5-flash-lite` (observed 2026-12-01; resets at midnight Pacific time). So the
LLM part runs on a 7-question subset fixed before any results were seen, with a hard
call cap and a checkpoint so a quota stop never wastes finished work.

## Known limitations and next steps

- The citation check proves a cited page was in the context, not that it supports the
  answer (the baseline's q14 passed it with a wrong answer). Next step: a faithfulness
  check, i.e. whether each claim is supported by the cited excerpt.
- Same-domain unanswerable questions pass the score gate (0/3 refused). They are caught
  only by the LLM (`found=false`, 2/2 in Part B).
- Follow-up questions with pronouns can be refused (retrieval ignores history). Next
  step: query rewriting.
- Cross-language questions (Indonesian question, English paper) are a risk to watch:
  in calibration they had the two lowest in-scope scores (0.677, 0.709), but in the eval
  they scored 0.700-0.764 and the lowest in-scope score was an English question (0.693).
  Not enough data to say whether they are systematically lower.
- Scanned PDFs need OCR; image-only pages are skipped.
- Next to measure: k = 3 vs 5 on answer accuracy; a larger Part B once quota allows;
  hybrid BM25 + embedding retrieval for exact numbers and symbols.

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
