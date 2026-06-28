"""Project 1 eval harness: recall@1 / recall@3 + retrieval vs end-to-end latency."""
import json
import statistics
import time
import urllib.request

SPACE_URL = "https://contactdheeraj-nia-filing-intelligence.hf.space/ask"
GOLD = "eval/gold.jsonl"
OUT = "eval/results.json"
TIMEOUT = 120


def load_gold():
    with open(GOLD) as f:
        return [json.loads(line) for line in f if line.strip()]


def ask(question, ticker):
    payload = json.dumps({"question": question, "ticker": ticker, "top_n": 6}).encode()
    req = urllib.request.Request(
        SPACE_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        data = json.loads(r.read())
    e2e_ms = round((time.perf_counter() - t0) * 1000)
    return data, e2e_ms


def rank_of_match(sources, ticker, items):
    """1-indexed rank of first source matching ticker and an acceptable item, else None."""
    for i, s in enumerate(sources, start=1):
        if s.get("ticker") == ticker and s.get("item") in items:
            return i
    return None


def main():
    gold = load_gold()
    rows = []
    for g in gold:
        data, e2e_ms = ask(g["question"], g["ticker"])
        sources = data.get("sources", [])
        retrieval_ms = data.get("retrieval_ms")
        rank = rank_of_match(sources, g["ticker"], g["items"])
        hit1 = rank == 1
        hit3 = rank is not None and rank <= 3
        rows.append({
            "id": g["id"],
            "ticker": g["ticker"],
            "expected_items": g["items"],
            "top_item": sources[0]["item"] if sources else "-",
            "match_rank": rank,
            "hit@1": hit1,
            "hit@3": hit3,
            "retrieval_ms": retrieval_ms,
            "e2e_ms": e2e_ms,
        })
        r = str(rank) if rank else "-"
        print(f"  Q{g['id']:>2} {g['ticker']:<5} expect {str(g['items']):<14} "
              f"top {sources[0]['item'] if sources else '-':<3} rank {r:<2} "
              f"retr {str(retrieval_ms)+'ms':<8} e2e {e2e_ms}ms")

    n = len(rows)
    r1 = sum(r["hit@1"] for r in rows)
    r3 = sum(r["hit@3"] for r in rows)
    retr = [r["retrieval_ms"] for r in rows if r["retrieval_ms"] is not None]
    e2e = [r["e2e_ms"] for r in rows]
    summary = {
        "total": n,
        "recall@1": round(r1 / n, 3),
        "recall@3": round(r3 / n, 3),
        "retrieval_median_ms": round(statistics.median(retr)) if retr else None,
        "retrieval_mean_ms": round(statistics.mean(retr)) if retr else None,
        "e2e_median_ms": round(statistics.median(e2e)),
        "e2e_mean_ms": round(statistics.mean(e2e)),
    }
    print("\n  --- SUMMARY ---")
    print(f"  recall@1: {r1}/{n} = {summary['recall@1']*100:.0f}%")
    print(f"  recall@3: {r3}/{n} = {summary['recall@3']*100:.0f}%")
    if retr:
        print(f"  retrieval latency: median {summary['retrieval_median_ms']}ms  mean {summary['retrieval_mean_ms']}ms")
    print(f"  end-to-end latency: median {summary['e2e_median_ms']}ms  mean {summary['e2e_mean_ms']}ms")

    with open(OUT, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    print(f"\n  Wrote {OUT}")


if __name__ == "__main__":
    main()
