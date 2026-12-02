"""FastAPI service.

/search        ranked chunks, with per-stage timings and BM25 / dense ranks
/ask           Gemini-generated cited answer (single JSON response)
/ask/stream    the same, as server-sent events: sources first, then answer text as it is generated

Run: uvicorn cprag.api:app --port 8000
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .generate import DEFAULT_MODEL, GeminiError, answer, stream_answer
from .retriever import EMBED_MODEL, RERANK_MODEL, Retriever

INDEX_DIR = Path(os.environ.get("CPRAG_INDEX", Path(__file__).resolve().parents[1] / "index"))
STATIC = Path(__file__).resolve().parent / "static"
EVAL_RESULTS = Path(__file__).resolve().parents[1] / "eval" / "results.json"
Method = Literal["bm25", "dense", "hybrid", "rerank"]

from . import __version__

app = FastAPI(title="CP-Algorithms RAG", version=__version__)
retriever = Retriever(INDEX_DIR)


# Answers use the server owner's Gemini key, so cap how often one visitor can ask.
ASK_LIMIT = int(os.environ.get("ASK_LIMIT_PER_10_MIN", "20"))
_ask_log: dict[str, deque] = defaultdict(deque)
_ask_lock = threading.Lock()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    return forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "?")


def _check_rate_limit(request: Request) -> None:
    if ASK_LIMIT <= 0:
        return
    now, window = time.monotonic(), 600.0
    with _ask_lock:
        log = _ask_log[_client_ip(request)]
        while log and now - log[0] > window:
            log.popleft()
        if len(log) >= ASK_LIMIT:
            wait = int(window - (now - log[0])) + 1
            raise HTTPException(429, f"Answer limit reached ({ASK_LIMIT} per 10 minutes). "
                                     f"Try again in {wait // 60 + 1} min; search still works.")
        log.append(now)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=5, ge=1, le=10)
    method: Method = "rerank"


def _retrieve(q: str, k: int, method: str) -> tuple[list, dict]:
    t0 = time.perf_counter()
    hits, stages, ranks = retriever.explain(q, k=k, method=method)
    results = [{**h.to_dict(), "rank_bm25": r["bm25"], "rank_dense": r["dense"]}
               for h, r in zip(hits, ranks)]
    meta = {"query": q, "method": method, "stages": stages,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
    return hits, {**meta, "results": results}


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    evals = json.loads(EVAL_RESULTS.read_text()) if EVAL_RESULTS.exists() else {}
    return {"status": "ok", "chunks": len(retriever.chunks),
            "articles": len({c.doc for c in retriever.chunks}),
            "models": {"embedding": EMBED_MODEL, "reranker": RERANK_MODEL,
                       "llm": os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)},
            "eval": evals}


@app.get("/search")
def search(q: str = Query(min_length=3, max_length=500),
           k: int = Query(default=5, ge=1, le=20),
           method: Method = "rerank"):
    return _retrieve(q, k, method)[1]


@app.post("/ask")
def ask(req: AskRequest, request: Request):
    _check_rate_limit(request)
    hits, body = _retrieve(req.question, req.k, req.method)
    try:
        text = answer(req.question, hits)
    except GeminiError as e:
        raise HTTPException(e.status, str(e))
    return {"question": req.question, "answer": text, "sources": body["results"]}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/ask/stream")
def ask_stream(req: AskRequest, request: Request):
    _check_rate_limit(request)
    hits, body = _retrieve(req.question, req.k, req.method)

    def events():
        yield _sse("sources", body)
        t0 = time.perf_counter()
        try:
            for piece in stream_answer(req.question, hits):
                yield _sse("delta", {"text": piece})
        except GeminiError as e:
            yield _sse("error", {"status": e.status, "message": str(e)})
            return
        yield _sse("done", {"ms": round((time.perf_counter() - t0) * 1000, 1),
                            "model": os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
