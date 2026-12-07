# Setup Guide - Paper Reader Chatbot

For what the app does and how it is evaluated, see [README.md](README.md).

## 1. Get a Gemini API key

1. Open [Google AI Studio](https://aistudio.google.com/app/apikey) and sign in.
2. Create an API key and copy it.
3. Keep it private. If billing is enabled on its project, anyone holding the key can create charges.

**Free-tier limits matter for this project.** Observed on 2026-12-01:

| Model | Limit |
|---|---|
| `gemini-2.5-flash-lite` (generation) | 20 requests per day, reset at midnight Pacific time: 15:00 WIB in winter, 14:00 WIB during US daylight saving time (mid-March to early November) |
| `gemini-embedding-2` | 100 embed requests per minute; each text in a batch counts as one request |

What this means in practice:

- Indexing one paper uses about one embed request per chunk (44 for the 8-page test paper).
- Questions refused by the score gate cost no generation request.
- `eval.py` Part B needs ~39 generation requests for all 20 questions in dense mode (baseline + RAG). Hybrid mode needs ~20, because it reuses the dense baseline rows. It stops at `--max-llm-calls` (default 14) and is checkpointed, so it resumes in the next quota window.
- Check your current limits in AI Studio, since they can change.

## 2. Create the environment

Tested with Python 3.12.

```bash
git clone https://github.com/ksmrdn/paper-reader-chatbot.git
cd paper-reader-chatbot

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Dependencies: streamlit, google-generativeai 0.3.0, pdfplumber, python-dotenv, numpy, pydantic.
No vector database is needed.

## 3. Configure `.env`

```bash
cp .env.example .env
# edit .env: GEMINI_API_KEY=your_key_here   (no quotes)
```

Optional overrides:

- `GEMINI_MODEL`: defaults to `gemini-2.5-flash-lite`.
- `EMBEDDING_MODEL`: must support `embedContent`. If unset, the first available model
  from `config.EMBEDDING_MODEL_PREFERENCE` is chosen via `genai.list_models()`.

`.env` is git-ignored. Never commit it.

## 4. Check that the pipeline works

Run from the project root.

```bash
# Index a paper and print chunk stats (uses embed quota, no generation quota)
venv/bin/python -m utils.rag path/to/paper.pdf

# Retrieval-only evaluation on the test paper (0 generation requests)
venv/bin/python eval.py --retrieval-only               # mode from config.RETRIEVAL_MODE (hybrid)
venv/bin/python eval.py --retrieval-only --mode dense
```

## 5. Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

1. Upload a PDF in the sidebar. It is indexed once; uploading a different PDF resets the chat.
2. Ask a question in the Chat tab. Each answer shows:
   - its page citations, or "Not found in the paper", or "Refused before calling the LLM";
   - a "Retrieved chunks" panel with the score of each chunk;
   - for a follow-up question, the rewritten query it searched with ("Searched as: …").
     Query rewriting costs one extra generation request per follow-up.
3. The Summary tab sends the whole paper (not retrieval), so it is one generation request.

Uploaded PDFs are written to the system temp folder and deleted after indexing. Nothing is
saved in the project folder.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `GEMINI_API_KEY not found` | `.env` missing or not in the project root; format `GEMINI_API_KEY=...` without quotes |
| `429 ... PerDay` | Daily free-tier generation quota used up; wait for the reset (15:00 WIB) or enable billing |
| `429 ... per minute` on upload | Embedding rate limit; wait about a minute and upload again |
| `No model with embedContent is available` | The key cannot use any embedding model; check the key or project in AI Studio |
| `No extractable text in PDF` | Scanned or image-only PDF; it needs OCR, which is not supported |
| Every question is refused | A different embedding model gives a different score scale. Re-run `calibrate_threshold.py` and update `RETRIEVAL_MIN_SCORE` in `config.py` |
| Stale results after changing chunking code | Delete `.cache/` (index cache and eval checkpoints) |
