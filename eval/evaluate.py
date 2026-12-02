"""Evaluate every retrieval method on the labeled question set.

Metrics are computed at article level: a question counts as answered if a
chunk from one of its relevant articles is retrieved.

Usage: python eval/evaluate.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cprag.retriever import METHODS, Retriever  # noqa: E402

KS = (1, 3, 5)
DEPTH = 10


def ranked_docs(hits) -> list[str]:
    seen: list[str] = []
    for h in hits:
        if h.chunk.doc not in seen:
            seen.append(h.chunk.doc)
    return seen


def evaluate(retriever: Retriever, queries: list[dict], method: str) -> dict:
    recalls = {k: [] for k in KS}
    rr, latencies = [], []
    for item in queries:
        t0 = time.perf_counter()
        hits = retriever.search(item["q"], k=30, method=method)
        latencies.append((time.perf_counter() - t0) * 1000)
        docs = ranked_docs(hits)[:DEPTH]
        rel = set(item["rel"])
        for k in KS:
            recalls[k].append(float(any(d in rel for d in docs[:k])))
        rank = next((i + 1 for i, d in enumerate(docs) if d in rel), None)
        rr.append(1.0 / rank if rank else 0.0)
    row = {f"Recall@{k}": statistics.mean(v) for k, v in recalls.items()}
    row["MRR@10"] = statistics.mean(rr)
    row["p50 ms"] = statistics.median(latencies)
    return row


if __name__ == "__main__":
    queries = [json.loads(line) for line in (ROOT / "eval" / "queries.jsonl").open()]
    retriever = Retriever(ROOT / "index")
    retriever.search("warm up", method="rerank")   # load models before timing

    results = {m: evaluate(retriever, queries, m) for m in METHODS}
    cols = list(next(iter(results.values())))
    print(f"\n{len(queries)} questions, article-level metrics\n")
    print(f"{'method':<8} " + " ".join(f"{c:>9}" for c in cols))
    for m, row in results.items():
        print(f"{m:<8} " + " ".join(
            f"{row[c]:>9.1f}" if c.endswith("ms") else f"{row[c]:>9.3f}" for c in cols))
    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=2))
