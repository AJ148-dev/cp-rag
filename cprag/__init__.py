"""Hybrid retrieval-augmented QA over cp-algorithms.com.

ingest     Markdown parsing and heading-aware chunking
retriever  BM25, dense (bge-small + FAISS), RRF hybrid and cross-encoder reranking
generate   grounded, cited answers with Gemini
api        FastAPI service and web UI
"""

__version__ = "1.1.0"
