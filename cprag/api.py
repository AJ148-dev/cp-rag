"""FastAPI service: /search returns ranked chunks, /ask adds a Claude-generated answer.

Run: uvicorn cprag.api:app --port 8000
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Literal

import anthropic
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .generate import answer
from .retriever import Retriever

INDEX_DIR = Path(os.environ.get("CPRAG_INDEX", Path(__file__).resolve().parents[1] / "index"))

app = FastAPI(title="CP-Algorithms RAG", version="1.0")
retriever = Retriever(INDEX_DIR)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=5, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(retriever.chunks)}


@app.get("/search")
def search(q: str = Query(min_length=3, max_length=500),
           k: int = Query(default=5, ge=1, le=20),
           method: Literal["bm25", "dense", "hybrid", "rerank"] = "rerank"):
    t0 = time.perf_counter()
    hits = retriever.search(q, k=k, method=method)
    return {"query": q, "method": method,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "results": [h.to_dict() for h in hits]}


@app.post("/ask")
def ask(req: AskRequest):
    hits = retriever.search(req.question, k=req.k, method="rerank")
    sources = [h.to_dict() for h in hits]
    try:
        text = answer(req.question, hits)
    except TypeError as e:
        # Raised by the SDK when no API key, auth token or profile is configured.
        if "authentication" not in str(e):
            raise
        raise HTTPException(503, "No Anthropic credentials configured; use /search instead.")
    except anthropic.AuthenticationError:
        raise HTTPException(503, "Anthropic credentials were rejected; use /search instead.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Rate limited by the Anthropic API; retry shortly.")
    except anthropic.APIStatusError as e:
        raise HTTPException(502, f"Anthropic API error: {e.status_code}")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Could not reach the Anthropic API.")
    return {"question": req.question, "answer": text, "sources": sources}
