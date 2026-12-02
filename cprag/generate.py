"""Answer generation with Google Gemini, grounded in retrieved chunks."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx
from dotenv import load_dotenv

from .retriever import Hit

load_dotenv()

API_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM = (
    "You answer competitive programming questions using only the numbered sources "
    "from cp-algorithms.com that are provided. Explain the idea and its time complexity "
    "concisely. Cite sources inline as [1], [2]. If the sources do not contain the "
    "answer, say so instead of guessing."
)


class GeminiError(RuntimeError):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        where = f"{c.title} > {c.section}" if c.section else c.title
        blocks.append(f"[{i}] {where}\n{c.text}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def _config() -> tuple[str, str]:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise GeminiError("GEMINI_API_KEY is not set (get one at https://aistudio.google.com/apikey)", 503)
    return api_key, os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)


def _payload(question: str, hits: list[Hit]) -> dict:
    return {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": build_prompt(question, hits)}]}],
        "generationConfig": {"temperature": 0.2},
    }


def _check_status(status: int, text: str) -> None:
    if status == 429:
        raise GeminiError("Gemini rate limit reached; retry shortly.", 429)
    if status in (400, 401, 403):
        raise GeminiError(f"Gemini rejected the request ({status}): {text[:200]}", 503)
    if status != 200:
        raise GeminiError(f"Gemini error {status}: {text[:200]}")


def stream_answer(question: str, hits: list[Hit], timeout: float = 60.0) -> Iterator[str]:
    """Yield the answer text in pieces as Gemini generates it."""
    api_key, model = _config()
    url = f"{API_URL}/models/{model}:streamGenerateContent?alt=sse"
    try:
        with httpx.stream("POST", url, json=_payload(question, hits),
                          headers={"x-goog-api-key": api_key}, timeout=timeout) as resp:
            if resp.status_code != 200:
                _check_status(resp.status_code, resp.read().decode(errors="replace"))
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                for cand in event.get("candidates", []):
                    for part in cand.get("content", {}).get("parts", []):
                        if part.get("text"):
                            yield part["text"]
    except httpx.HTTPError as e:
        raise GeminiError(f"Could not reach the Gemini API: {e}") from e


def answer(question: str, hits: list[Hit], timeout: float = 60.0) -> str:
    api_key, model = _config()
    payload = _payload(question, hits)
    try:
        resp = httpx.post(f"{API_URL}/models/{model}:generateContent", json=payload,
                          headers={"x-goog-api-key": api_key}, timeout=timeout)
    except httpx.HTTPError as e:
        raise GeminiError(f"Could not reach the Gemini API: {e}") from e

    _check_status(resp.status_code, resp.text)
    body = resp.json()
    try:
        parts = body["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError):
        reason = body.get("promptFeedback", {}).get("blockReason") or "no answer returned"
        raise GeminiError(f"Gemini returned no answer: {reason}")
    return "".join(p.get("text", "") for p in parts).strip()
