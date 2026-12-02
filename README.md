# CP-Algorithms RAG

Semantic search and question answering over the 163 algorithm articles on
[cp-algorithms.com](https://cp-algorithms.com). Ask "which edges disconnect a graph if removed?"
and it finds the bridge-finding article, even though the question never says "bridge".

## How it works

```
Markdown articles ──► chunker ──► 1,611 chunks (title + section + ~220 words)
                                      │
                   ┌──────────────────┴──────────────────┐
                BM25 (keywords)               bge-small embeddings + FAISS
                   └──────────► Reciprocal Rank Fusion ◄──┘
                                      │
                         cross-encoder reranker (top 30)
                                      │
                     FastAPI  /search  ·  /ask (Gemini, cited answer)
```

- **Chunking:** articles are split on headings, then into 220-word windows with 40-word overlap.
  Code blocks are dropped from the indexed text.
- **Sparse retrieval:** BM25 (`rank-bm25`).
- **Dense retrieval:** `BAAI/bge-small-en-v1.5` sentence embeddings in a FAISS inner-product index.
- **Hybrid:** Reciprocal Rank Fusion of the two rankings.
- **Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores the top 30 hybrid candidates.
- **Generation:** Gemini (`gemini-3.5-flash-lite` by default) answers using only the retrieved sources and cites them as [1], [2].

## Results

58 hand-labelled natural-language questions (`eval/queries.jsonl`), each mapped to the
article(s) that answer it. Metrics are article-level; latency is retrieval only, on CPU (Apple Silicon).

| Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| BM25 | 0.603 | 0.862 | 0.897 | 0.738 | 1 ms |
| Dense (bge-small) | 0.724 | 0.845 | 0.862 | 0.788 | 6 ms |
| Hybrid (RRF) | 0.707 | 0.897 | 0.931 | 0.806 | 8 ms |
| **Hybrid + reranker** | **0.793** | **0.948** | **0.948** | **0.870** | 241 ms |

Reranking raises top-1 accuracy from 60% (BM25) to 79%, at the cost of about 240 ms per query.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/cp-algorithms/cp-algorithms.git data/corpus_repo

python scripts/build_index.py          # chunk + embed (about 30 s)
python eval/evaluate.py                # reproduce the table above
python scripts/query.py "shortest path when edges have weight 0 or 1"

uvicorn cprag.api:app --port 8000      # UI at http://localhost:8000, API docs at /docs
```

`/ask` needs a Gemini API key: `cp .env.example .env` and set `GEMINI_API_KEY`
(free at https://aistudio.google.com/apikey). Without it `/ask` returns HTTP 503 and `/search` still works.

### Web UI

Open http://localhost:8000 after starting the server.

- **Streaming answers:** Gemini's answer appears as it is generated, with clickable [1] citations that
  highlight the matching source.
- **Pipeline view:** each stage (BM25, embeddings, fusion, reranker, Gemini) with its latency.
- **Why each source was chosen:** every source card shows its BM25 rank and embedding rank, which makes it
  easy to see how hybrid retrieval and reranking change the order.
- Switch retrieval methods live, expand sources, copy the answer, recent searches, light and dark themes.

### API

| Endpoint | Description |
|---|---|
| `GET /search?q=...&k=5&method=rerank` | Ranked chunks with stage timings and BM25 / embedding ranks; `method` is `bm25`, `dense`, `hybrid` or `rerank` |
| `POST /ask` `{"question": "...", "k": 5, "method": "rerank"}` | Cited answer plus the source chunks |
| `POST /ask/stream` (same body) | Server-sent events: `sources`, then `delta` text pieces, then `done` |
| `GET /health` | Liveness and chunk count |

## Layout

```
cprag/ingest.py      Markdown parsing and chunking
cprag/retriever.py   BM25, dense, hybrid and reranked retrieval
cprag/generate.py    grounded answer generation with Gemini
cprag/api.py         FastAPI service
cprag/static/        single-page web UI
scripts/             index building and CLI demo
eval/                labelled questions, evaluation script, results
```

## Credits

Article content is from [cp-algorithms](https://github.com/cp-algorithms/cp-algorithms),
licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The corpus is
downloaded at setup time and not redistributed in this repository.
