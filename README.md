---
title: Nia Filing Intelligence
emoji: 🛰️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# NIA — Neural Intelligence for Analysis

Grounded question-answering over SEC 10-K filings. Hybrid retrieval (dense + sparse), every answer cited to its source. Built to retrieve in under 250ms and to be honest about what it does and does not know.

**Live demo:** deployed on Hugging Face Spaces (password-gated, access on request).

---

## What it does

You ask a question about a company's latest annual filing. NIA retrieves the most relevant passages from the 10-K, ranks them, and Claude answers using only that retrieved context. Every claim links back to the source chunk, so you can verify the answer against the filing.

**Corpus:** Latest 10-K for NVDA, AMD, AVGO, PLTR, LITE.

## Stack

FastAPI · Qdrant (embedded) · FastEmbed (bge-small, dense) · BM25 (sparse) · Reciprocal Rank Fusion · Claude Sonnet

## Architecture

```
Question
   │
   ├─ Dense retrieval   (FastEmbed bge-small → Qdrant)
   ├─ Sparse retrieval  (BM25)
   │
   └─ Reciprocal Rank Fusion → top-k context
                                   │
                          Claude Sonnet (answer + citations)
```

Ingestion parses each 10-K, chunks it, and indexes both dense vectors and a sparse BM25 representation into an embedded Qdrant store. At query time both retrievers run, results are merged with RRF, and the fused top-k is passed to Claude as grounded context.

## Performance

| Metric | Result |
|---|---|
| Retrieval latency (median) | ~238ms |
| recall@1 | 90% |
| recall@3 | 100% |

Measured against a hand-verified gold set of 10 questions (`eval/gold.jsonl`, `eval/run_eval.py`).

### The latency story

The first working version retrieved in ~13.7 seconds. Profiling per stage showed the cross-encoder reranker was 94% of that time (~5,308ms), while embedding (~70ms) and Qdrant search (~271ms) were fast.

The reranker added marginal ranking quality at a large latency cost. I put it behind a `USE_RERANKER` flag (default off) and switched to RRF-only ranking. Retrieval dropped from 13.7s to ~238ms, a ~57x improvement, with recall@3 holding at 100% on the gold set.

The lesson: profile before optimizing. The slowest stage was not where I expected, and the fix was a configuration flag, not a rewrite.

## Run locally

Requires Python 3.13 and [uv](https://github.com/astral-sh/uv).

```bash
git clone https://github.com/contactdheeraj/nia-filing-intelligence.git
cd nia-filing-intelligence
uv sync
export ANTHROPIC_API_KEY=your_key_here
uv run uvicorn app:app --host 0.0.0.0 --port 7860
```

Then open http://localhost:7860.

> Run uvicorn **without** `--reload`. The embedded Qdrant store holds a single file lock, and the reloader's second process will fail to acquire it.

## Evaluation

```bash
uv run python eval/run_eval.py
```

Runs the gold question set against the live retrieval path and reports recall and latency.

## Design decisions

Key engineering decisions and tradeoffs are recorded in [`docs/decisions.md`](docs/decisions.md).

## Notes

- Answers are grounded strictly in retrieved context. If the filing does not contain the answer, NIA says so rather than guessing.
- The embedded Qdrant store is committed for reproducibility; in production the index is rebuilt on boot.
- API keys and demo credentials are read from environment variables, never committed.
