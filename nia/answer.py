"""Stage 6: Generate a grounded, cited answer from retrieved chunks using Claude."""

import os

from anthropic import Anthropic
from dotenv import load_dotenv

from nia.retrieve import Retriever

load_dotenv()

MODEL = "claude-sonnet-4-6"
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

SYSTEM = """You are a financial-filing analyst. Answer the user's question using ONLY the provided excerpts from SEC 10-K filings.

Rules:
- Ground every claim in the excerpts. Do not use outside knowledge.
- Cite each claim with the source tag in brackets, e.g. [NVDA Item 1A].
- If the excerpts do not contain the answer, say so plainly. Do not guess.
- Be concise and specific. Quote figures exactly as they appear.
- When excerpts come from multiple companies, attribute clearly."""


def format_context(chunks):
    """Turn retrieved chunks into a labeled context block for the prompt."""
    parts = []
    for c in chunks:
        tag = f"{c['ticker']} Item {c['item']} {c['item_name']}"
        parts.append(f"[{tag}]\n{c['content']}")
    return "\n\n---\n\n".join(parts)


def answer(query, ticker=None, top_n=6):
    """Retrieve, then generate a grounded answer with citations."""
    retriever = Retriever()
    chunks = retriever.search(query, ticker=ticker, top_n=top_n)

    if not chunks:
        return {"answer": "No relevant filing content found.", "sources": []}

    context = format_context(chunks)
    user_msg = f"Question: {query}\n\nFiling excerpts:\n\n{context}"

    resp = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )

    answer_text = resp.content[0].text

    # Build a source list for display, deduped by chunk.
    sources = []
    seen = set()
    for c in chunks:
        key = c["chunk_id"]
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "tag": f"{c['ticker']} Item {c['item']} {c['item_name']}",
            "ticker": c["ticker"],
            "item": c["item"],
            "type": c["type"],
            "source_url": c["source_url"],
            "rerank_score": c["rerank_score"],
        })

    return {"answer": answer_text, "sources": sources}


def main():
    import sys
    query = sys.argv[1] if len(sys.argv) > 1 else "What are the main risk factors?"
    ticker = sys.argv[2] if len(sys.argv) > 2 else None

    result = answer(query, ticker=ticker)

    print(f"\nQ: {query}\n")
    print(result["answer"])
    print("\n--- Sources ---")
    for s in result["sources"]:
        print(f"  [{s['rerank_score']:.2f}] {s['tag']} ({s['type']})")


if __name__ == "__main__":
    main()
