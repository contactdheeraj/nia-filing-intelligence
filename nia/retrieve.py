"""Stage 5: Hybrid search (dense + sparse) with reranking over the Qdrant index."""

from fastembed import TextEmbedding, SparseTextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
import os
import time
import logging
from qdrant_client import QdrantClient, models

COLLECTION = "nia_filings"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "BAAI/bge-reranker-base"
_log = logging.getLogger("uvicorn.error")

# How many candidates hybrid search pulls before reranking.
CANDIDATES = 10
# How many final chunks we return after reranking.
TOP_N = 6


class Retriever:
    """Loads models once, then answers queries with hybrid search + rerank."""

    def __init__(self):
        self.dense = TextEmbedding(DENSE_MODEL)
        self.sparse = SparseTextEmbedding(SPARSE_MODEL)
        self.reranker = TextCrossEncoder(RERANK_MODEL)
        self.client = QdrantClient(path="./qdrant_data")
        self.use_reranker = os.getenv("USE_RERANKER", "true").lower() == "true"

    def search(self, query, ticker=None, top_n=TOP_N):
        """Return top_n reranked chunks for a query, optionally filtered by ticker."""
        # Embed the query into both vector types.
        _t = time.perf_counter()
        dense_q = list(self.dense.embed([query]))[0].tolist()
        sparse_q = list(self.sparse.embed([query]))[0]
        self.t_embed = time.perf_counter()-_t

        # Optional metadata filter, e.g. restrict to one company.
        q_filter = None
        if ticker:
            q_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="ticker",
                        match=models.MatchValue(value=ticker),
                    )
                ]
            )

        # Hybrid search: run both vectors as prefetch, fuse with RRF.
        _t = time.perf_counter()
        results = self.client.query_points(
            collection_name=COLLECTION,
            prefetch=[
                models.Prefetch(
                    query=dense_q,
                    using="dense",
                    limit=CANDIDATES,
                    filter=q_filter,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_q.indices.tolist(),
                        values=sparse_q.values.tolist(),
                    ),
                    using="sparse",
                    limit=CANDIDATES,
                    filter=q_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=CANDIDATES,
            with_payload=True,
        )

        self.t_qdrant = time.perf_counter()-_t
        candidates = results.points
        if not candidates:
            return []

        # Rerank if enabled, else keep RRF order from Qdrant.
        if self.use_reranker:
            docs = [p.payload["content"][:800] for p in candidates]
            _t = time.perf_counter()
            scores = list(self.reranker.rerank(query, docs))
            self.t_rerank = time.perf_counter()-_t
            ranked = sorted(
                zip(candidates, scores), key=lambda x: x[1], reverse=True
            )
        else:
            self.t_rerank = 0.0
            ranked = [(p, p.score) for p in candidates]

        # Build clean output with metadata for citations.
        out = []
        for point, score in ranked[:top_n]:
            p = point.payload
            out.append({
                "chunk_id": p["chunk_id"],
                "ticker": p["ticker"],
                "item": p["item"],
                "item_name": p["item_name"],
                "type": p["type"],
                "content": p["content"],
                "source_url": p["source_url"],
                "rerank_score": float(score),
            })
        return out


def main():
    """Quick manual test from the command line."""
    import sys
    query = sys.argv[1] if len(sys.argv) > 1 else "What are the main risk factors?"
    ticker = sys.argv[2] if len(sys.argv) > 2 else None

    r = Retriever()
    hits = r.search(query, ticker=ticker)

    print(f"\nQuery: {query}")
    if ticker:
        print(f"Filter: {ticker}")
    print(f"Top {len(hits)} results:\n")
    for h in hits:
        print(f"[{h['rerank_score']:.3f}] {h['ticker']} | Item {h['item']} {h['item_name']} | {h['type']}")
        print(f"  {h['content'][:160]}...")
        print()


if __name__ == "__main__":
    main()
