# Configuration for Paper Reader Chatbot

# Fixed Parameters
LANGUAGE_STYLE = "academic"
FOCUS_AREA = "all"  # Covers: methodology, findings, implications, limitations

# Interactive Parameters (User selects)
EXPLANATION_LEVELS = {
    "beginner": {
        "description": "Simple explanations with minimal jargon",
        "prompt_modifier": "Explain using simple words, avoid technical terms where possible"
    },
    "intermediate": {
        "description": "Balanced explanation with some technical terms",
        "prompt_modifier": "Explain with moderate technical depth, define key terms"
    },
    "expert": {
        "description": "In-depth analysis with technical details",
        "prompt_modifier": "Provide detailed technical analysis, assume knowledge of the field"
    }
}

DEPTH_LEVELS = {
    "quick_summary": {
        "description": "Brief overview in 2-3 sentences",
        "prompt_modifier": "Provide a concise answer in 2-3 sentences maximum"
    },
    "detailed_analysis": {
        "description": "Comprehensive analysis with examples",
        "prompt_modifier": "Provide a detailed, comprehensive analysis with examples and context"
    }
}

# Gemini API Configuration
GEMINI_MODEL = "gemini-2.5-flash-lite"
TEMPERATURE = 0.2  # low: answers should stay close to the retrieved context

# RAG: Embedding
# Preference order only; the actual model is verified at runtime with
# genai.list_models() (must support embedContent). Override with env EMBEDDING_MODEL.
EMBEDDING_MODEL_PREFERENCE = ["models/gemini-embedding-2", "models/gemini-embedding-001"]

# RAG: Chunking (characters, not tokens; ~1000 chars ≈ 200-250 English tokens)
CHUNK_MAX_CHARS = 1000
CHUNK_OVERLAP_RATIO = 0.15

# RAG: Retrieval
RETRIEVAL_TOP_K = 5
# "dense" = cosine only; "hybrid" = cosine + BM25 fused with Reciprocal Rank Fusion.
# Hybrid since 2026-12-04 (eval.py, 20 questions): answer accuracy tied with dense
# (14/15 each); better evidence recall @3 (15/15 vs 12/15), citations (15/15 vs 14/15),
# wrong refusals (0 vs 1), at +7% prompt tokens. The gate still uses cosine.
RETRIEVAL_MODE = "hybrid"
RRF_C = 60  # common RRF constant, not tuned

# Prompt rules version. "v2" adds rule 7: when excerpts disagree, report each
# statement with its page (targets q11: "more than 0.4 N" vs "≥ 1/10 reference").
# Tested 2026-12-04/05 (eval_prompt_ab.py, q11, 3 samples each): v2 reported both
# statements in 0/3, same as v1, so it was not adopted and the regression run was skipped.
PROMPT_VERSION = "v1"

# Query rewriting for follow-ups: with chat history, one extra LLM call turns
# "and how long is it?" into a standalone question used for retrieval and the gate.
# On since 2026-12-07 (eval_followup.py, 6 two-turn conversations): correct 6/6 vs 4/6
# without it; the off-topic follow-up was still refused by the gate. Cost: +1 LLM call
# (~0.8 s) for every question that has chat history, including off-topic ones.
QUERY_REWRITE = True
# Rewrite prompt version. "v2" adds a rule: only resolve references for questions about
# the paper's own content; return other requests unchanged, so the gate judges the
# original wording (targets traps t03-t05). Measured 2026-12-07, not adopted: the t03-t05
# rewrites were identical to v1, so gate refusals stayed 3/7 (README, "Mitigation tried").
REWRITE_VERSION = "v1"
# Refuse before calling the LLM if the best chunk scores below this.
# Calibrated with calibrate_threshold.py (separate from the eval set) for
# models/gemini-embedding-2 on the IEEE paper, 16 questions:
#   in-scope top1 min 0.677 | off-topic max 0.553 | same-domain unanswerable 0.607-0.736
# Set below the gap midpoint (0.615): a wrong refusal cannot be recovered, a wrong
# pass can still be caught by the LLM's found=false. Re-calibrate if the model changes.
RETRIEVAL_MIN_SCORE = 0.60

# Prompting
HISTORY_TURNS = 3              # past Q&A turns included in the prompt
SUMMARY_MAX_CHARS = 120_000    # summary sends the whole paper (not RAG), capped
BASELINE_CONTEXT_CHARS = 3000  # old behaviour (paper_content[:3000]), kept for eval
