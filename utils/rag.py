"""
RAG indexing for Paper Reader Chatbot.

Indexing path (runs once per uploaded PDF):
    PDF -> text per page (column-aware) -> sentence-based chunks with overlap
        -> batch embedding -> L2-normalised numpy matrix (cosine == dot product)

No vector DB: one paper is ~40 chunks, so an exact numpy dot product over all
chunks is fast and has 100% recall (no approximate index needed).
"""

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pdfplumber
import google.generativeai as genai

from config import (
    CHUNK_MAX_CHARS,
    CHUNK_OVERLAP_RATIO,
    EMBEDDING_MODEL_PREFERENCE,
    RETRIEVAL_MIN_SCORE,
    RETRIEVAL_MODE,
    RETRIEVAL_TOP_K,
    RRF_C,
)


# ---------------------------------------------------------------------------
# 1. Extraction: one string per page, reading order fixed for 2-column layouts
# ---------------------------------------------------------------------------

@dataclass
class Page:
    number: int  # 1-based, as printed in citations
    text: str


def _extract_page_text(page) -> str:
    """Extract text from a page, reading the left column before the right one.

    pdfplumber reads line by line across the full width, so on IEEE two-column
    pages it interleaves both columns ("...of motorbike been 89,400 traffic...").
    We detect the gutter: if (almost) no word crosses the vertical midline, the
    page is two-column. A full-width block at the top (title) is read first.
    """
    words = page.extract_words()
    if not words:
        return ""  # image-only page: extract_text() would return None

    mid = page.width / 2
    crossing = [w for w in words if w["x0"] < mid < w["x1"]]

    # Many words crossing the middle -> single-column page, read normally.
    if len(crossing) > 0.1 * len(words):
        return page.extract_text() or ""

    # Full-width header = crossing words in the top 40% of the page (title).
    header_bottom = max(
        (w["bottom"] for w in crossing if w["top"] < page.height * 0.4), default=0
    )
    # within_bbox keeps only characters fully inside the region; crop() would
    # also keep characters that straddle the header boundary (duplicated title).
    parts = []
    if header_bottom > 0:
        parts.append(page.within_bbox((0, 0, page.width, header_bottom)).extract_text() or "")
    parts.append(page.within_bbox((0, header_bottom, mid, page.height)).extract_text() or "")
    parts.append(page.within_bbox((mid, header_bottom, page.width, page.height)).extract_text() or "")
    return "\n".join(p for p in parts if p)


def extract_pages(pdf_path: str) -> List[Page]:
    """Return non-empty pages with their 1-based page numbers."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = _extract_page_text(page)
            if text.strip():
                pages.append(Page(number=i, text=text))
    return pages


# ---------------------------------------------------------------------------
# 2. Chunking: pack whole sentences up to max_chars, carry ~15% as overlap
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: int
    page: int
    text: str


# Sentence boundary: . ! ? followed by whitespace and an uppercase/digit/bracket.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def _clean(text: str) -> str:
    """Join PDF lines into one stream.

    'con-\\ntrol' -> 'control' (line-break hyphenation, next char lowercase),
    but 'Gyro-\\nDisc' keeps its hyphen.
    """
    text = re.sub(r"(\w)-\n(?=[a-z])", r"\1", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _hard_split(sentence: str, max_chars: int) -> List[str]:
    """Split an over-long 'sentence' (tables, equations) at word boundaries."""
    pieces, current = [], ""
    for word in sentence.split():
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        pieces.append(current)
    return pieces


def split_sentences(text: str, max_chars: int) -> List[str]:
    sentences = []
    for s in _SENTENCE_END.split(_clean(text)):
        s = s.strip()
        if not s:
            continue
        sentences.extend(_hard_split(s, max_chars) if len(s) > max_chars else [s])
    return sentences


def _overlap_tail(sentences: List[str], overlap_chars: int) -> List[str]:
    """Last sentences of the previous chunk whose total length <= overlap_chars.

    If even the last sentence is longer than the budget, take its last
    overlap_chars characters, starting at a word boundary.
    """
    tail, total = [], 0
    for s in reversed(sentences):
        if total + len(s) + 1 > overlap_chars:
            break
        tail.insert(0, s)
        total += len(s) + 1
    if not tail and sentences:
        cut = sentences[-1][-overlap_chars:]
        cut = cut.split(" ", 1)[1] if " " in cut else cut
        tail = [cut]
    return tail


def chunk_text(
    text: str,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_ratio: float = CHUNK_OVERLAP_RATIO,
) -> List[str]:
    overlap_chars = int(max_chars * overlap_ratio)
    chunks: List[str] = []
    current: List[str] = []

    def length(parts: List[str]) -> int:
        return len(" ".join(parts))

    for sentence in split_sentences(text, max_chars):
        if current and length(current + [sentence]) > max_chars:
            chunks.append(" ".join(current))
            current = _overlap_tail(current, overlap_chars)
            # Overlap must never push the chunk past max_chars.
            while current and length(current + [sentence]) > max_chars:
                current.pop(0)
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(
    pages: Sequence[Page],
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_ratio: float = CHUNK_OVERLAP_RATIO,
) -> List[Chunk]:
    """Chunk each page separately, so every chunk has exactly one page number."""
    chunks: List[Chunk] = []
    for page in pages:
        for text in chunk_text(page.text, max_chars, overlap_ratio):
            chunks.append(Chunk(chunk_id=len(chunks), page=page.number, text=text))
    return chunks


# ---------------------------------------------------------------------------
# 3. Embedding: model chosen at runtime from what the API key can actually use
# ---------------------------------------------------------------------------

def pick_embedding_model(preferred: Optional[Sequence[str]] = None) -> str:
    """Return the first preferred model that supports embedContent.

    Order: env EMBEDDING_MODEL, then config EMBEDDING_MODEL_PREFERENCE,
    then any available embedding model. Requires genai.configure() first.
    """
    available = [
        m.name for m in genai.list_models()
        if "embedContent" in m.supported_generation_methods
    ]
    if not available:
        raise RuntimeError("No model with embedContent is available for this API key")

    env_choice = os.getenv("EMBEDDING_MODEL")
    candidates = ([env_choice] if env_choice else []) + list(preferred or EMBEDDING_MODEL_PREFERENCE)
    for name in candidates:
        if name in available:
            return name
    return available[0]


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale rows to unit length so that cosine similarity == dot product."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def embed_texts(texts: Sequence[str], model: str, task_type: str) -> np.ndarray:
    """Embed a batch of texts; returns a (n, dim) float32 unit-norm matrix.

    task_type: "retrieval_document" for chunks, "retrieval_query" for questions.
    The SDK splits lists into batch_embed_contents calls of up to 100 texts.
    """
    response = genai.embed_content(model=model, content=list(texts), task_type=task_type)
    vectors = np.atleast_2d(np.asarray(response["embedding"], dtype=np.float32))
    return normalize(vectors)


# ---------------------------------------------------------------------------
# 4. The index: chunks + matrix + the model that produced it
# ---------------------------------------------------------------------------

@dataclass
class PaperIndex:
    chunks: List[Chunk]
    vectors: np.ndarray          # shape (n_chunks, dim), unit-norm rows
    embedding_model: str         # queries MUST use the same model
    num_pages: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1])


def build_index(
    pdf_path: str,
    embedding_model: Optional[str] = None,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_ratio: float = CHUNK_OVERLAP_RATIO,
) -> PaperIndex:
    return build_index_from_pages(extract_pages(pdf_path), embedding_model, max_chars, overlap_ratio)


def build_index_from_pages(
    pages: Sequence[Page],
    embedding_model: Optional[str] = None,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_ratio: float = CHUNK_OVERLAP_RATIO,
) -> PaperIndex:
    if not pages:
        raise ValueError("No extractable text in PDF (scanned PDF? needs OCR)")
    chunks = chunk_pages(pages, max_chars, overlap_ratio)
    model = embedding_model or pick_embedding_model()
    vectors = embed_texts([c.text for c in chunks], model, "retrieval_document")
    return PaperIndex(
        chunks=chunks,
        vectors=vectors,
        embedding_model=model,
        num_pages=max(p.number for p in pages),
        meta={"max_chars": max_chars, "overlap_ratio": overlap_ratio},
    )


def load_or_build_index(pdf_path: str, cache_dir: str = ".cache") -> PaperIndex:
    """Cache the index on disk so eval/debug runs don't re-embed the paper.

    Free tier counts every text in a batch as one embed request (100/min),
    and one index build is ~44 requests. Cache key = PDF bytes + model + chunk
    params, so changing any of them re-embeds.
    """
    import hashlib
    import json

    model = pick_embedding_model()
    with open(pdf_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:16]
    key = f"{digest}_{model.split('/')[-1]}_{CHUNK_MAX_CHARS}_{CHUNK_OVERLAP_RATIO}"
    path = os.path.join(cache_dir, f"{key}.npz")

    if os.path.exists(path):
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        chunks = [Chunk(**c) for c in meta["chunks"]]
        return PaperIndex(chunks=chunks, vectors=data["vectors"], embedding_model=meta["model"],
                          num_pages=meta["num_pages"], meta=meta["params"])

    index = build_index(pdf_path, embedding_model=model)
    os.makedirs(cache_dir, exist_ok=True)
    meta = {"model": index.embedding_model, "num_pages": index.num_pages, "params": index.meta,
            "chunks": [c.__dict__ for c in index.chunks]}
    np.savez(path, vectors=index.vectors, meta=json.dumps(meta))
    return index


# ---------------------------------------------------------------------------
# 5. Retrieval: dense (cosine) or hybrid (cosine + BM25 fused with RRF),
#    plus the refuse-before-LLM gate (always on the cosine score)
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")  # keeps decimals like 69.8 whole


def tokenize(text: str) -> List[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over the chunks. Default k1/b, not tuned on the eval set."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=np.float64)
        self.avgdl = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        # +1 inside the log keeps idf positive even for very common terms
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for t in tokenize(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                    out[i] += idf * f * (self.k1 + 1) / (f + norm)
        return out


def _bm25(index: "PaperIndex") -> BM25:
    if "_bm25" not in index.meta:  # built lazily, cheap (~44 chunks)
        index.meta["_bm25"] = BM25([c.text for c in index.chunks])
    return index.meta["_bm25"]


def rrf_fuse(rankings: Sequence[Sequence[int]], c: int = RRF_C) -> dict:
    """Reciprocal Rank Fusion: score(doc) = sum over lists of 1 / (c + rank)."""
    fused: dict = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (c + rank)
    return fused


@dataclass
class Hit:
    chunk: Chunk
    score: float                  # cosine similarity in [-1, 1] (shown in UI, used by the gate)
    rank: int                     # 1-based, in the final (dense or fused) order
    fused: Optional[float] = None  # RRF score in hybrid mode


@dataclass
class RetrievalResult:
    query: str
    hits: List[Hit]
    top_score: float  # best cosine over ALL chunks (not the fused #1)
    accepted: bool    # False -> refuse without calling the LLM

    @property
    def pages(self) -> List[int]:
        return [h.chunk.page for h in self.hits]


def search_many(
    index: PaperIndex,
    queries: Sequence[str],
    k: int = RETRIEVAL_TOP_K,
    mode: str = RETRIEVAL_MODE,
) -> List[List[Hit]]:
    """Top-k chunks for each query. One embedding call for all queries."""
    return [hits for hits, _ in _search(index, queries, k, mode)]


def _search(index: PaperIndex, queries: Sequence[str], k: int, mode: str):
    if mode not in ("dense", "hybrid"):
        raise ValueError(f"unknown retrieval mode {mode!r}")
    # Same model as indexing, query-side task type.
    q = embed_texts(queries, index.embedding_model, "retrieval_query")  # (n_q, dim)
    cos = q @ index.vectors.T                                             # (n_q, n_chunks)
    k = min(k, len(index.chunks))
    out = []
    for query, row in zip(queries, cos):
        dense_order = list(np.argsort(-row))
        fused = None
        if mode == "dense":
            order = dense_order
        else:
            bm = _bm25(index).scores(query)
            # Only chunks with a lexical match enter the BM25 list, so a query with no
            # shared words (e.g. Indonesian vs an English paper) mostly keeps the dense order.
            bm_order = [i for i in np.argsort(-bm) if bm[i] > 0]
            fused = rrf_fuse([dense_order, bm_order])
            order = sorted(fused, key=lambda i: -fused[i])
        hits = [
            Hit(chunk=index.chunks[i], score=float(row[i]), rank=r,
                fused=None if fused is None else round(fused[i], 5))
            for r, i in enumerate(order[:k], start=1)
        ]
        out.append((hits, float(row.max())))
    return out


def retrieve(
    index: PaperIndex,
    query: str,
    k: int = RETRIEVAL_TOP_K,
    min_score: float = RETRIEVAL_MIN_SCORE,
    mode: str = RETRIEVAL_MODE,
) -> RetrievalResult:
    hits, top = _search(index, [query], k, mode)[0]
    return RetrievalResult(query=query, hits=hits, top_score=top, accepted=top >= min_score)


# ---------------------------------------------------------------------------
# Manual check:  venv/bin/python -m utils.rag "temp_Rachmad K_IEEE_IES.pdf"
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import time
    from dotenv import load_dotenv

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    path = sys.argv[1] if len(sys.argv) > 1 else "temp_Rachmad K_IEEE_IES.pdf"

    t0 = time.perf_counter()
    index = build_index(path)
    elapsed = time.perf_counter() - t0

    lengths = [len(c.text) for c in index.chunks]
    print(f"model      : {index.embedding_model} (dim={index.dim})")
    print(f"pages      : {index.num_pages}")
    print(f"chunks     : {len(index.chunks)}  chars min/mean/max = "
          f"{min(lengths)}/{int(np.mean(lengths))}/{max(lengths)}")
    per_page = {}
    for c in index.chunks:
        per_page[c.page] = per_page.get(c.page, 0) + 1
    print(f"per page   : {per_page}")
    print(f"norms      : {np.linalg.norm(index.vectors, axis=1).min():.4f}"
          f"..{np.linalg.norm(index.vectors, axis=1).max():.4f}")
    print(f"build time : {elapsed:.1f}s")
    for c in index.chunks[:2]:
        print(f"\n--- chunk {c.chunk_id} (page {c.page}, {len(c.text)} chars) ---\n{c.text}")
