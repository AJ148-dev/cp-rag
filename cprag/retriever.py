"""Retrieval: BM25 (sparse), dense embeddings with FAISS, hybrid fusion, and reranking."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from .ingest import Chunk, load_chunks

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
METHODS = ("bm25", "dense", "hybrid", "rerank")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def passage(c: Chunk) -> str:
    head = f"{c.title} > {c.section}" if c.section else c.title
    return f"{head}: {c.text}"


@dataclass
class Hit:
    chunk: Chunk
    score: float

    def to_dict(self) -> dict:
        c = self.chunk
        return {"id": c.id, "doc": c.doc, "title": c.title, "section": c.section,
                "url": f"https://cp-algorithms.com/{c.doc}.html",
                "score": round(float(self.score), 4), "text": c.text}


def build_index(chunks: list[Chunk], index_dir: Path, batch_size: int = 64) -> None:
    """Embed every chunk and write the FAISS index next to the chunk metadata."""
    index_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([passage(c) for c in chunks], batch_size=batch_size,
                       normalize_embeddings=True, show_progress_bar=True)
    index = faiss.IndexFlatIP(emb.shape[1])   # cosine similarity on normalized vectors
    index.add(np.asarray(emb, dtype="float32"))
    faiss.write_index(index, str(index_dir / "dense.faiss"))
    (index_dir / "meta.json").write_text(json.dumps({"embed_model": EMBED_MODEL, "n": len(chunks)}))


class Retriever:
    def __init__(self, index_dir: Path, use_reranker: bool = True):
        self.chunks = load_chunks(index_dir / "chunks.jsonl")
        self.bm25 = BM25Okapi([tokenize(passage(c)) for c in self.chunks])
        self.index = faiss.read_index(str(index_dir / "dense.faiss"))
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANK_MODEL) if use_reranker else None

    # --- individual retrievers -------------------------------------------
    def bm25_search(self, query: str, k: int) -> list[Hit]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], scores[i]) for i in top]

    def dense_search(self, query: str, k: int) -> list[Hit]:
        q = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [Hit(self.chunks[i], s) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def hybrid_search(self, query: str, k: int, pool: int = 50, rrf_k: int = 60) -> list[Hit]:
        """Reciprocal Rank Fusion of BM25 and dense rankings."""
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for hits in (self.bm25_search(query, pool), self.dense_search(query, pool)):
            for rank, h in enumerate(hits):
                fused[h.chunk.id] = fused.get(h.chunk.id, 0.0) + 1.0 / (rrf_k + rank + 1)
                by_id[h.chunk.id] = h.chunk
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(by_id[i], fused[i]) for i in best]

    def rerank_search(self, query: str, k: int, pool: int = 30) -> list[Hit]:
        """Hybrid candidates re-scored by a cross-encoder."""
        candidates = self.hybrid_search(query, pool)
        if self.reranker is None:
            return candidates[:k]
        scores = self.reranker.predict([(query, passage(h.chunk)) for h in candidates])
        order = np.argsort(-scores)[:k]
        return [Hit(candidates[i].chunk, scores[i]) for i in order]

    def search(self, query: str, k: int = 5, method: str = "rerank") -> list[Hit]:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        return getattr(self, f"{method}_search")(query, k)

    def explain(self, query: str, k: int = 5, method: str = "rerank",
                pool: int = 50, rerank_pool: int = 30) -> tuple[list[Hit], list[dict], list[dict]]:
        """Same results as search(), plus per-stage timings and each hit's BM25 / dense rank.

        Returns (hits, stages, ranks) where stages is [{"name", "ms"}] and ranks[i] is
        {"bm25": rank or None, "dense": rank or None} for hits[i] (1-based, within the top `pool`).
        """
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        stages: list[dict] = []

        def timed(name, fn):
            t0 = time.perf_counter()
            out = fn()
            stages.append({"name": name, "ms": round((time.perf_counter() - t0) * 1000, 1)})
            return out

        bm25 = timed("BM25", lambda: self.bm25_search(query, pool)) if method != "dense" else []
        dense = timed("Embeddings", lambda: self.dense_search(query, pool)) if method != "bm25" else []

        if method == "bm25":
            hits = bm25[:k]
        elif method == "dense":
            hits = dense[:k]
        else:
            def fuse(n):
                fused: dict[str, float] = {}
                by_id: dict[str, Chunk] = {}
                for ranked in (bm25, dense):
                    for r, h in enumerate(ranked):
                        fused[h.chunk.id] = fused.get(h.chunk.id, 0.0) + 1.0 / (60 + r + 1)
                        by_id[h.chunk.id] = h.chunk
                best = sorted(fused, key=fused.get, reverse=True)[:n]
                return [Hit(by_id[i], fused[i]) for i in best]

            fused = timed("Fusion (RRF)", lambda: fuse(rerank_pool if method == "rerank" else k))
            if method == "hybrid" or self.reranker is None:
                hits = fused[:k]
            else:
                def rerank():
                    scores = self.reranker.predict([(query, passage(h.chunk)) for h in fused])
                    order = np.argsort(-scores)[:k]
                    return [Hit(fused[i].chunk, scores[i]) for i in order]
                hits = timed("Reranker", rerank)

        bm25_rank = {h.chunk.id: r + 1 for r, h in enumerate(bm25)}
        dense_rank = {h.chunk.id: r + 1 for r, h in enumerate(dense)}
        ranks = [{"bm25": bm25_rank.get(h.chunk.id), "dense": dense_rank.get(h.chunk.id)} for h in hits]
        return hits, stages, ranks
