---
title: Nia Filing Intelligence
emoji: 🛰️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Nia — Neural Intelligence for Analysis

Grounded question-answering over SEC 10-K filings. Hybrid retrieval (dense + sparse) with reranking, every answer cited to its source.

**Stack:** FastAPI · Qdrant (embedded) · FastEmbed (bge-small) · BM25 · bge-reranker · Claude Sonnet
**Corpus:** Latest 10-K for NVDA, AMD, AVGO, PLTR, LITE — 1269 chunks
