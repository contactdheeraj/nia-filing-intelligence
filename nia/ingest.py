"""Stage 1: Pull the latest 10-K filing for each ticker from SEC EDGAR."""

import json
import time
from pathlib import Path

import requests

# EDGAR requires a User-Agent naming you and an email, or it blocks requests.
HEADERS = {"User-Agent": "Dee contactdheeraj@gmail.com"}

# Our 5 locked tickers.
TICKERS = ["NVDA", "AMD", "AVGO", "PLTR", "LITE"]

RAW_DIR = Path("data/raw")


def get_cik_map():
    """Download EDGAR's ticker-to-CIK mapping. CIK is SEC's company ID."""
    url = "https://www.sec.gov/files/company_tickers.json"
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()
    data = resp.json()
    # Build a dict: TICKER -> 10-digit zero-padded CIK.
    mapping = {}
    for entry in data.values():
        mapping[entry["ticker"]] = str(entry["cik_str"]).zfill(10)
    return mapping


def get_latest_10k(cik):
    """Find the most recent 10-K filing for a company by CIK."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()
    data = resp.json()

    recent = data["filings"]["recent"]
    # Walk filings until we hit the first 10-K (most recent first).
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            accession = recent["accessionNumber"][i].replace("-", "")
            primary_doc = recent["primaryDocument"][i]
            filing_date = recent["filingDate"][i]
            return accession, primary_doc, filing_date
    return None


def download_filing(cik, accession, primary_doc, ticker, filing_date):
    """Download the primary 10-K document and save it locally."""
    cik_int = int(cik)  # URL path uses CIK without leading zeros.
    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{cik_int}/{accession}/{primary_doc}"
    )
    resp = requests.get(url, headers=HEADERS)
    resp.raise_for_status()

    out_dir = RAW_DIR / ticker
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the filing document.
    doc_path = out_dir / primary_doc
    doc_path.write_bytes(resp.content)

    # Save metadata so later stages know the source.
    meta = {
        "ticker": ticker,
        "cik": cik,
        "accession": accession,
        "primary_doc": primary_doc,
        "filing_date": filing_date,
        "source_url": url,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return doc_path, url


def main():
    print("Loading CIK map from EDGAR...")
    cik_map = get_cik_map()

    for ticker in TICKERS:
        cik = cik_map.get(ticker)
        if not cik:
            print(f"  {ticker}: CIK not found, skipping.")
            continue

        result = get_latest_10k(cik)
        if not result:
            print(f"  {ticker}: no 10-K found, skipping.")
            continue

        accession, primary_doc, filing_date = result
        doc_path, url = download_filing(
            cik, accession, primary_doc, ticker, filing_date
        )
        print(f"  {ticker}: saved {filing_date} 10-K -> {doc_path}")

        # EDGAR fair-access: stay under 10 requests/sec. Be polite.
        time.sleep(0.5)

    print("Done.")


if __name__ == "__main__":
    main()
