"""Stage 2: Parse 10-K HTML into clean text blocks and Markdown tables, tagged by Item.

Section tagging skips the table of contents by only tagging Items on their
second appearance. A 10-K lists every Item once in the TOC, then again as the
real section heading deeper in the document.
"""

import json
import re
from pathlib import Path

from selectolax.parser import HTMLParser

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

ITEM_PATTERN = re.compile(
    r"^\s*item\s+(\d{1,2}[a-c]?)\b[\.\:\s]",
    re.IGNORECASE,
)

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

MAX_HEADING_LEN = 120


def table_to_markdown(table_node):
    """Convert an HTML table node into a Markdown table string."""
    rows = []
    for tr in table_node.css("tr"):
        cells = tr.css("td, th")
        values = [re.sub(r"\s+", " ", c.text(strip=True)) for c in cells]
        if any(values):
            rows.append(values)

    if not rows:
        return None

    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    lines = []
    header = rows[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def heading_item(text):
    """Return the Item number if text is a short heading-like Item line, else None."""
    match = ITEM_PATTERN.match(text)
    if not match:
        return None
    if len(text) > MAX_HEADING_LEN:
        return None
    candidate = match.group(1).upper()
    if candidate not in ITEM_NAMES:
        return None
    return candidate


def parse_filing(html_path):
    """Walk a 10-K in document order, tagging Items past the table of contents."""
    html = html_path.read_text(encoding="utf-8", errors="ignore")
    tree = HTMLParser(html)

    # Mark nodes inside tables so we do not double-count their text.
    table_nodes = tree.css("table")
    inside_table = set()
    for t in table_nodes:
        for desc in t.css("*"):
            inside_table.add(id(desc))

    # Build an ordered list of (node, text_or_none, is_table) for one clean pass.
    seq = []
    for node in tree.css("*"):
        tag = node.tag
        if tag == "table":
            seq.append((node, None, True))
            continue
        if id(node) in inside_table:
            continue
        if tag in ("p", "span", "font"):
            text = re.sub(r"\s+", " ", node.text(strip=True))
            if text:
                seq.append((node, text, False))

    # Pass 1: find the index where the real body begins.
    # The TOC lists Item 1 first; the real Item 1 is its second heading-like hit.
    item1_hits = []
    for i, (node, text, is_table) in enumerate(seq):
        if not is_table and heading_item(text) == "1":
            item1_hits.append(i)
    # If we saw Item 1 at least twice, the body starts at the second hit.
    # Otherwise fall back to the first (some filings have no separate TOC entry).
    body_start = item1_hits[1] if len(item1_hits) >= 2 else (
        item1_hits[0] if item1_hits else 0
    )

    # Pass 2: build blocks, tagging Items only from body_start onward.
    blocks = []
    current_item = None
    for i, (node, text, is_table) in enumerate(seq):
        if is_table:
            md = table_to_markdown(node)
            if md:
                blocks.append(
                    {"type": "table", "item": current_item, "content": md}
                )
            continue

        if i >= body_start:
            h = heading_item(text)
            if h:
                current_item = h

        blocks.append(
            {"type": "text", "item": current_item, "content": text}
        )

    return blocks


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for ticker_dir in sorted(RAW_DIR.iterdir()):
        if not ticker_dir.is_dir():
            continue
        ticker = ticker_dir.name

        htm_files = list(ticker_dir.glob("*.htm"))
        if not htm_files:
            print(f"  {ticker}: no .htm file, skipping.")
            continue
        html_path = htm_files[0]

        meta = json.loads((ticker_dir / "metadata.json").read_text())
        blocks = parse_filing(html_path)

        out = {
            "ticker": ticker,
            "filing_date": meta["filing_date"],
            "source_url": meta["source_url"],
            "blocks": blocks,
        }
        out_path = PROCESSED_DIR / f"{ticker}.json"
        out_path.write_text(json.dumps(out, indent=2))

        n_text = sum(1 for b in blocks if b["type"] == "text")
        n_table = sum(1 for b in blocks if b["type"] == "table")
        print(f"  {ticker}: {n_text} text blocks, {n_table} tables -> {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
