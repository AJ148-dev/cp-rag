---
title: CP-Algorithms RAG
emoji: 🔎
colorFrom: indigo
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
short_description: Hybrid RAG search and Q&A over cp-algorithms.com
---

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

95 labelled natural-language questions (`eval/queries.jsonl`) covering 124 of the 163 articles, each
mapped to the article(s) that answer it. Most are phrased as problem descriptions rather than algorithm names
(e.g. "which two of n cities on a map are nearest to each other?"), so keyword overlap with article titles is
low. Metrics are article-level; latency is retrieval only, on CPU (Apple Silicon).

| Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| BM25 | 0.484 | 0.726 | 0.779 | 0.615 | 1 ms |
| Dense (bge-small) | 0.611 | 0.789 | 0.832 | 0.709 | 6 ms |
| Hybrid (RRF) | 0.568 | 0.821 | 0.884 | 0.708 | 8 ms |
| **Hybrid + reranker** | **0.758** | **0.863** | **0.884** | **0.813** | 237 ms |

Reranking raises top-1 accuracy from 48% (BM25) and 61% (embeddings) to 76%, at the cost of about 237 ms per query.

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

## Deploy (Hugging Face Spaces)

The app needs about 1.5 GB of RAM (PyTorch plus two small models), which fits the free CPU tier of
Hugging Face Spaces. The `Dockerfile` installs CPU-only PyTorch, downloads the articles, builds the index and
caches both models at build time; the YAML block at the top of this README is the Space configuration.

1. Create a Space at https://huggingface.co/new-space with **Docker** as the SDK (blank template).
2. In the Space's **Settings > Variables and secrets**, add a secret `GEMINI_API_KEY`.
   Optionally set `ASK_LIMIT_PER_10_MIN` (default 20 answers per visitor per 10 minutes; search is unlimited).
3. Push this repository to the Space:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/cp-rag
   git push space main     # username + a Hugging Face access token with write permission
   ```
The first build takes several minutes. The same image runs on any Docker host:
`docker build -t cp-rag . && docker run -p 7860:7860 -e GEMINI_API_KEY=... cp-rag`.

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
