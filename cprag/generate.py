"""Answer generation with Claude, grounded in retrieved chunks."""
from __future__ import annotations

import anthropic

from .retriever import Hit

MODEL = "claude-opus-5-5"

SYSTEM = (
    "You answer competitive programming questions using only the numbered sources "
    "from cp-algorithms.com that are provided. Explain the idea and its time complexity "
    "concisely. Cite sources inline as [1], [2]. If the sources do not contain the "
    "answer, say so instead of guessing."
)


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        c = h.chunk
        where = f"{c.title} > {c.section}" if c.section else c.title
        blocks.append(f"[{i}] {where}\n{c.text}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question: str, hits: list[Hit], client: anthropic.Anthropic | None = None) -> str:
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content": build_prompt(question, hits)}],
    )
    if response.stop_reason == "refusal":
        return "The model declined to answer this question."
    return "".join(b.text for b in response.content if b.type == "text")
