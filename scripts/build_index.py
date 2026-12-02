"""Chunk the corpus and build the dense index.

Usage: python scripts/build_index.py
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cprag.ingest import build_chunks, save_chunks  # noqa: E402
from cprag.retriever import build_index  # noqa: E402

CORPUS = ROOT / "data" / "corpus_repo" / "src"
INDEX = ROOT / "index"

if __name__ == "__main__":
    t0 = time.time()
    chunks = build_chunks(CORPUS)
    save_chunks(chunks, INDEX / "chunks.jsonl")
    docs = len({c.doc for c in chunks})
    print(f"{len(chunks)} chunks from {docs} articles")
    build_index(chunks, INDEX)
    print(f"index built in {time.time() - t0:.1f}s -> {INDEX}")
