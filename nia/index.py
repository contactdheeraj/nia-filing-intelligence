"""Stage 4: Embed chunks (dense + sparse) and load into Qdrant for hybrid search."""

import json
from pathlib import Path

from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient, models

CHUNKS_PATH = Path("data/processed/chunks.json")
COLLECTION = "nia_filings"

# Dense model: bge-small, 384-dim, CPU-friendly.
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
DENSE_DIM = 384
# Sparse model: BM25 for keyword matching.
SPARSE_MODEL = "Qdrant/bm25"

# Batch size for embedding to keep memory steady on CPU.
BATCH = 64


def load_chunks():
    return json.loads(CHUNKS_PATH.read_text())


def make_collection(client):
    """Create the Qdrant collection with both dense and sparse vector slots."""
    # Drop and recreate so re-runs start clean.
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "dense": models.VectorParams(
                size=DENSE_DIM,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    print("Loading embedding models (first run downloads them)...")
    dense_model = TextEmbedding(DENSE_MODEL)
    sparse_model = SparseTextEmbedding(SPARSE_MODEL)

    client = QdrantClient(path="./qdrant_data")
    make_collection(client)
    print(f"Collection '{COLLECTION}' created.")

    texts = [c["content"] for c in chunks]

    print("Embedding dense vectors...")
    dense_vecs = list(dense_model.embed(texts, batch_size=BATCH))

    print("Embedding sparse vectors...")
    sparse_vecs = list(sparse_model.embed(texts, batch_size=BATCH))

    print("Uploading to Qdrant...")
    points = []
    for i, c in enumerate(chunks):
        sv = sparse_vecs[i]
        points.append(
            models.PointStruct(
                id=i,
                vector={
                    "dense": dense_vecs[i].tolist(),
                    "sparse": models.SparseVector(
                        indices=sv.indices.tolist(),
                        values=sv.values.tolist(),
                    ),
                },
                payload={
                    "chunk_id": c["chunk_id"],
                    "ticker": c["ticker"],
                    "item": c["item"],
                    "item_name": c["item_name"],
                    "type": c["type"],
                    "content": c["content"],
                    "source_url": c["source_url"],
                },
            )
        )

    # Upload in batches to keep the request size reasonable.
    for start in range(0, len(points), 128):
        client.upsert(
            collection_name=COLLECTION,
            points=points[start:start + 128],
        )

    count = client.count(COLLECTION).count
    print(f"Done. {count} points in '{COLLECTION}'.")


if __name__ == "__main__":
    main()
