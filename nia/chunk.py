"""Stage 3: Merge parsed blocks into clean, embeddable chunks with metadata.

Splits oversized text blocks and drops low-value front matter so the index
holds clean, retrievable content.
"""

import json
import re
from pathlib import Path

import tiktoken

PROCESSED_DIR = Path("data/processed")

TARGET_TOKENS = 600
MAX_TOKENS = 800

ITEM_NAMES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity", "2": "Properties", "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures", "5": "Market for Stock", "6": "Reserved",
    "7": "Management Discussion and Analysis", "7A": "Market Risk",
    "8": "Financial Statements", "9": "Changes and Disagreements",
    "9A": "Controls and Procedures", "9B": "Other Information",
    "10": "Directors and Governance", "11": "Executive Compensation",
    "12": "Security Ownership", "13": "Related Transactions",
    "14": "Accountant Fees", "15": "Exhibits", "16": "Form 10-K Summary",
}

ENC = tiktoken.get_encoding("cl100k_base")

# Phrases that mark low-value boilerplate we exclude from the index.
JUNK_MARKERS = [
    "forward-looking statements within the meaning",
    "table of contents",
    "annual report pursuant to section",
    "securities exchange act of 1934",
    "indicate by check mark",
    "page part i",
    "part i item 1. business",
]


def n_tokens(text):
    return len(ENC.encode(text))


def is_junk(text):
    """True if a text block is front-matter boilerplate not worth indexing."""
    low = text.lower()
    return any(m in low for m in JUNK_MARKERS)


def split_oversized(text):
    """Split a text block into pieces under MAX_TOKENS, breaking on sentences."""
    if n_tokens(text) <= MAX_TOKENS:
        return [text]
    # Split on sentence boundaries, then regroup up to TARGET_TOKENS.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pieces = []
    buf = []
    buf_tok = 0
    for s in sentences:
        st = n_tokens(s)
        if buf_tok + st > TARGET_TOKENS and buf:
            pieces.append(" ".join(buf))
            buf = []
            buf_tok = 0
        buf.append(s)
        buf_tok += st
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def dedupe_text_blocks(blocks):
    """Remove exact-duplicate text blocks while preserving order."""
    seen = set()
    out = []
    for b in blocks:
        if b["type"] == "text":
            key = b["content"].strip()
            if not key or key in seen:
                continue
            seen.add(key)
        out.append(b)
    return out


def chunk_blocks(blocks, ticker, source_url):
    """Group same-Item text into ~TARGET_TOKEN chunks; tables stay whole."""
    chunks = []
    buf = []
    buf_tokens = 0
    buf_item = None
    chunk_id = 0

    def flush():
        nonlocal buf, buf_tokens, buf_item, chunk_id
        if not buf:
            return
        text = " ".join(buf).strip()
        if text:
            chunks.append({
                "chunk_id": f"{ticker}-{chunk_id}",
                "ticker": ticker, "item": buf_item,
                "item_name": ITEM_NAMES.get(buf_item, "Unknown"),
                "type": "text", "content": text, "source_url": source_url,
            })
            chunk_id += 1
        buf = []
        buf_tokens = 0

    for b in blocks:
        if b["type"] == "table":
            flush()
            chunks.append({
                "chunk_id": f"{ticker}-{chunk_id}",
                "ticker": ticker, "item": b["item"],
                "item_name": ITEM_NAMES.get(b["item"], "Unknown"),
                "type": "table", "content": b["content"], "source_url": source_url,
            })
            chunk_id += 1
            continue

        # Drop junk front matter.
        if is_junk(b["content"]):
            continue

        item = b["item"]
        # Split oversized blocks before buffering.
        for piece in split_oversized(b["content"]):
            if buf and item != buf_item:
                flush()
            t = n_tokens(piece)
            if buf_tokens + t > MAX_TOKENS:
                flush()
            buf.append(piece)
            buf_tokens += t
            buf_item = item
            if buf_tokens >= TARGET_TOKENS:
                flush()

    flush()
    return chunks


def main():
    all_chunks = []
    for proc_file in sorted(PROCESSED_DIR.glob("*.json")):
        if proc_file.name == "chunks.json":
            continue
        data = json.loads(proc_file.read_text())
        ticker = data["ticker"]
        source_url = data["source_url"]

        blocks = dedupe_text_blocks(data["blocks"])
        chunks = chunk_blocks(blocks, ticker, source_url)
        chunks = [c for c in chunks if not is_junk(c['content'])]

        n_text = sum(1 for c in chunks if c["type"] == "text")
        n_table = sum(1 for c in chunks if c["type"] == "table")
        print(f"  {ticker}: {len(chunks)} chunks ({n_text} text, {n_table} table)")
        all_chunks.extend(chunks)

    out_path = PROCESSED_DIR / "chunks.json"
    out_path.write_text(json.dumps(all_chunks, indent=2))
    print(f"Total: {len(all_chunks)} chunks -> {out_path}")


if __name__ == "__main__":
    main()
