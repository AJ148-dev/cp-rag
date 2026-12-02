"""Command-line demo.

Usage:
  python scripts/query.py "how do I find bridges in a graph?"
  python scripts/query.py "..." --method bm25 --k 3
  python scripts/query.py "..." --answer        # also generate an answer with Gemini
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cprag.retriever import METHODS, Retriever  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--method", choices=METHODS, default="rerank")
    ap.add_argument("--answer", action="store_true", help="generate an answer with Gemini")
    args = ap.parse_args()

    retriever = Retriever(ROOT / "index", use_reranker=args.method == "rerank")
    hits = retriever.search(args.question, k=args.k, method=args.method)
    for i, h in enumerate(hits, 1):
        d = h.to_dict()
        where = f"{d['title']} > {d['section']}" if d["section"] else d["title"]
        print(f"[{i}] {d['score']:.3f}  {where}\n    {d['url']}\n    {d['text'][:160]}...\n")

    if args.answer:
        from cprag.generate import answer
        print(answer(args.question, hits))
