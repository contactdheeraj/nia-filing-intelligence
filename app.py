"""FastAPI backend for Nia. Loads the pipeline once, serves grounded answers."""

import json
import os
import time

from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nia.retrieve import Retriever, CANDIDATES
from nia.answer import format_context, SYSTEM, MODEL

load_dotenv()

app = FastAPI(title="Nia")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

retriever = Retriever()
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
DEMO_PASSWORD = os.environ.get("DEMO_PASSWORD", "")

from fastapi import HTTPException
def check_pw(pw):
    if not DEMO_PASSWORD or pw != DEMO_PASSWORD:
        raise HTTPException(status_code=401, detail="Invalid or missing demo password")


class AskRequest(BaseModel):
    question: str
    ticker: str | None = None
    top_n: int = 6
    password: str | None = None

class AuthRequest(BaseModel):
    password: str


def build_sources(chunks):
    sources = []
    seen = set()
    for c in chunks:
        if c["chunk_id"] in seen:
            continue
        seen.add(c["chunk_id"])
        sources.append({
            "tag": f"{c['ticker']} Item {c['item']} {c['item_name']}",
            "ticker": c["ticker"],
            "item": c["item"],
            "item_name": c["item_name"],
            "type": c["type"],
            "source_url": c["source_url"],
            "rerank_score": round(c["rerank_score"], 3),
        })
    return sources


@app.post("/auth")
def auth(req: AuthRequest):
    check_pw(req.password)
    return {"ok": True}

@app.post("/ask")
def ask(req: AskRequest):
    check_pw(req.password)
    _t = time.perf_counter()
    chunks = retriever.search(req.question, ticker=req.ticker, top_n=req.top_n)
    retrieval_ms = round((time.perf_counter() - _t) * 1000)
    if not chunks:
        return {"answer": "No relevant filing content found.", "sources": []}
    context = format_context(chunks)
    user_msg = f"Question: {req.question}\n\nFiling excerpts:\n\n{context}"
    resp = client.messages.create(
        model=MODEL, max_tokens=1024, system=SYSTEM,
        messages=[{"role": "user", "content": user_msg}],
    )
    return {"answer": resp.content[0].text, "sources": build_sources(chunks), "retrieval_ms": retrieval_ms}


@app.post("/ask_stream")
def ask_stream(req: AskRequest):
    check_pw(req.password)
    # Time the retrieval stage for real telemetry.
    t0 = time.perf_counter()
    chunks = retriever.search(req.question, ticker=req.ticker, top_n=req.top_n)
    retrieval_ms = round((time.perf_counter() - t0) * 1000)

    def event_stream():
        if not chunks:
            yield "data: " + json.dumps({"type": "done", "sources": []}) + "\n\n"
            return

        sources = build_sources(chunks)
        top_score = max((s["rerank_score"] for s in sources), default=0)

        # Real pipeline stats for the HUD.
        stats = {
            "type": "stats",
            "retrieval_ms": retrieval_ms,
            "embed_ms": round(retriever.t_embed * 1000),
            "qdrant_ms": round(retriever.t_qdrant * 1000),
            "rerank_ms": round(retriever.t_rerank * 1000),
            "candidates": CANDIDATES,
            "returned": len(sources),
            "top_score": round(top_score, 2),
            "corpus": 1269,
            "scope": req.ticker or "ALL",
        }
        yield "data: " + json.dumps(stats) + "\n\n"
        yield "data: " + json.dumps({"type": "sources", "sources": sources}) + "\n\n"

        context = format_context(chunks)
        user_msg = f"Question: {req.question}\n\nFiling excerpts:\n\n{context}"

        with client.messages.stream(
            model=MODEL, max_tokens=1024, system=SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        ) as stream:
            for text in stream.text_stream:
                yield "data: " + json.dumps({"type": "token", "text": text}) + "\n\n"

        yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/tickers")
def tickers():
    return {"tickers": ["NVDA", "AMD", "AVGO", "PLTR", "LITE"]}


if os.path.isdir("static"):
    app.mount("/", StaticFiles(directory="static", html=True), name="static")
