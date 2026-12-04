"""
Calibrate RETRIEVAL_MIN_SCORE on a small question set that is SEPARATE from
the evaluation set in eval.py (choosing the threshold on the eval set would
make the reported refusal accuracy optimistic, like tuning on a test set).

Run:  venv/bin/python calibrate_threshold.py ["path/to/paper.pdf"]
"""

import os
import sys

import google.generativeai as genai
from dotenv import load_dotenv

from utils.rag import load_or_build_index, search_many

# (question, page that contains the answer)
IN_SCOPE = [
    ("What are the dimensions of the gyro-disc?", 4),
    ("What material is the gyro-disc made of, and why?", 4),
    ("At what angle does the side cage limit the rig?", 4),
    ("Which two actuators drive the gyroscope system?", 2),
    ("Why is gyroscopic stabilization only meaningful up to about 75 degrees of precession?", 2),
    ("Which energies are combined in the Lagrangian to get the equations of motion?", 5),
    ("Berapa jumlah kendaraan bermotor di Indonesia pada tahun 2016?", 1),
    ("Apa rekomendasi penulis agar sistem lebih robust terhadap gangguan?", 8),
]

OUT_OF_SCOPE_EASY = [
    "What is the capital of France?",
    "How do I bake sourdough bread?",
    "Siapa presiden Indonesia saat ini?",
]

# Same domain, but the paper does not contain the answer.
OUT_OF_SCOPE_HARD = [
    "What LQR weighting matrices Q and R were used?",
    "What was the battery capacity of the prototype?",
    "How many hours did the physical prototype run in road tests?",
    "Which reinforcement learning algorithm was used to tune the PID gains?",
    "What was the total cost of building the prototype?",
]


def main() -> None:
    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    path = sys.argv[1] if len(sys.argv) > 1 else "temp_Rachmad K_IEEE_IES.pdf"
    index = load_or_build_index(path)
    print(f"model={index.embedding_model}  chunks={len(index.chunks)}\n")

    groups = [
        ("in", [q for q, _ in IN_SCOPE], [p for _, p in IN_SCOPE]),
        ("out-easy", OUT_OF_SCOPE_EASY, [None] * len(OUT_OF_SCOPE_EASY)),
        ("out-hard", OUT_OF_SCOPE_HARD, [None] * len(OUT_OF_SCOPE_HARD)),
    ]
    rows = []
    for label, questions, gold_pages in groups:
        # mode="dense": the gate is defined on cosine, so hits[0].score must be the best
        # cosine. In hybrid mode hits[0] is the fused #1, which may have a lower cosine.
        for q, gold, hits in zip(questions, gold_pages, search_many(index, questions, mode="dense")):
            pages = [h.chunk.page for h in hits]
            in_top5 = "" if gold is None else ("ok" if gold in pages else "MISS")
            rows.append((hits[0].score, label, q, pages, gold, in_top5))

    print(f"{'top1':>6}  {'group':<8}  {'top5 pages':<16} gold  q")
    for score, label, q, pages, gold, ok in sorted(rows, reverse=True):
        print(f"{score:6.3f}  {label:<8}  {str(pages):<16} {gold or '-':>4} {ok:<4} {q}")

    in_scores = [r[0] for r in rows if r[1] == "in"]
    easy = [r[0] for r in rows if r[1] == "out-easy"]
    hard = [r[0] for r in rows if r[1] == "out-hard"]
    print(f"\nin-scope  top1: min={min(in_scores):.3f}  max={max(in_scores):.3f}")
    print(f"out-easy  top1: min={min(easy):.3f}  max={max(easy):.3f}")
    print(f"out-hard  top1: min={min(hard):.3f}  max={max(hard):.3f}")


if __name__ == "__main__":
    main()
