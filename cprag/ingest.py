"""Parse CP-Algorithms Markdown articles into retrieval chunks.

Each article is split on its headings, and long sections are cut into
overlapping word windows. Every chunk carries its article title and section
path so it is understandable on its own.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

SKIP_FILES = {"index.md", "navigation.md", "contrib.md", "code_of_conduct.md", "preview.md"}
FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)
CODE_BLOCK = re.compile(r"```.*?```", re.S)
HEADING = re.compile(r"^(#{1,4})\s+(.*)$", re.M)


@dataclass
class Chunk:
    id: str
    doc: str        # e.g. "graph/bridge-searching"
    title: str      # article title
    section: str    # heading path inside the article
    text: str       # text that is indexed and shown


def _title(front: str, body: str, fallback: str) -> str:
    m = re.search(r"^title:\s*(.+)$", front, re.M)
    if m:
        return m.group(1).strip().strip('"')
    m = HEADING.search(body)
    return m.group(2).strip() if m else fallback


def _clean(text: str) -> str:
    text = CODE_BLOCK.sub(" [code omitted] ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)          # images
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)        # links -> label
    text = re.sub(r"<[^>]+>", " ", text)                         # html tags
    return re.sub(r"\s+", " ", text).strip()


def _windows(words: list[str], size: int, overlap: int):
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield " ".join(words[start:start + size])


def chunk_article(path: Path, root: Path, size: int = 220, overlap: int = 40) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    m = FRONT_MATTER.match(raw)
    front, body = (m.group(1), raw[m.end():]) if m else ("", raw)
    doc = str(path.relative_to(root).with_suffix(""))
    title = _title(front, body, doc)

    # Split body into (heading path, text) sections.
    sections: list[tuple[str, str]] = []
    stack: list[str] = []
    last, current = 0, ""
    for h in HEADING.finditer(body):
        sections.append((current, body[last:h.start()]))
        level, name = len(h.group(1)), _clean(h.group(2))
        stack = stack[: level - 1] + [name]
        current = " > ".join(stack[1:]) if len(stack) > 1 else ""
        last = h.end()
    sections.append((current, body[last:]))

    chunks: list[Chunk] = []
    for section, text in sections:
        words = _clean(text).split()
        if len(words) < 15:
            continue
        for piece in _windows(words, size, overlap):
            chunks.append(Chunk(f"{doc}#{len(chunks)}", doc, title, section, piece))
    return chunks


def build_chunks(corpus_root: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_root.rglob("*.md")):
        if path.name in SKIP_FILES or path.parent == corpus_root:
            continue
        chunks.extend(chunk_article(path, corpus_root))
    return chunks


def save_chunks(chunks: list[Chunk], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.open(encoding="utf-8")]
