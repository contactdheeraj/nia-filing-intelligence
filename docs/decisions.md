# Engineering Decisions

This log records the real design decisions made while building Nia, each as a problem, the decision taken, and the rationale. It is the reasoning behind the code, not a restatement of it.

## 1. Table extraction: simpler parser first, harden later

Problem. SEC 10-K filings are dense with financial tables. A table-aware system lives or dies on extraction quality, but heavy layout-model parsers need GPU, are slow, and are hard to deploy.

Decision. Start with fast HTML parsing via selectolax and convert tables to Markdown. Defer heavy table models, and make table accuracy a measured item in the evaluation harness rather than a guess.

Rationale. Shipping the full pipeline end to end first surfaces real failure modes faster than perfecting one stage in isolation. Table accuracy becomes a number to improve against, which is stronger engineering than an unmeasured claim of quality.

## 2. Tables stored as Markdown, not flattened text or JSON

Problem. The consumer of each chunk is an LLM doing retrieval-augmented answering. Tables can be stored as flattened text, structured rows, or Markdown.

Decision. Convert each table to a Markdown table, kept whole as a single chunk.

Rationale. Flattening detaches numbers from labels and destroys the table. Structured rows add value only for programmatic math, which this system does not do. Markdown is read well by both the embedding model and the answer model, and stays human-readable for debugging. The format matches the consumer.

## 3. Section tagging skips the table of contents

Problem. Useful citations require knowing which 10-K Item a chunk came from. But 10-K HTML has no clean Item tags, and the table of contents lists every Item near the top. A naive detector advances the section pointer to the last Item during the TOC, then cannot recover, mislabeling the entire body.

Decision. Detect Items on their second occurrence. The TOC lists each Item once; the real section heading appears again deeper in the document. Tag only past the point where Item 1 appears a second time.

Rationale. This is filer-agnostic. Every 10-K has a TOC followed by real sections, so the rule generalizes across companies and scales without per-filer tuning. Early attempts using length limits and forward-order enforcement failed because the TOC poisoned the section state; addressing the TOC directly fixed the root cause.

## 4. Hybrid search over dense-only

Problem. Pure semantic retrieval misses exact terms: a product name, a precise figure, a defined phrase. Pure keyword retrieval misses paraphrase and intent.

Decision. Run both dense bge-small and sparse BM25 retrieval, fused with Reciprocal Rank Fusion in Qdrant.

Rationale. Financial questions mix semantic intent with exact terms like H20, Blackwell, and dollar figures. Hybrid captures both. Qdrant supports both vector types in one collection, so fusion is native.

## 5. Reranker swapped from MiniLM to bge-reranker-base

Problem. Initial retrieval ranked a generic MD&A intro and the table of contents above the actual Risk Factors section for a risk question. The MiniLM cross-encoder scored surface phrasing over substance on long financial passages.

Decision. Swap the reranker to BAAI/bge-reranker-base.

Rationale. MiniLM is tuned for short passages and underperformed on multi-hundred-token financial text. After the swap, true Risk Factor chunks rose to the top with strong positive scores (4.62, 3.64) and boilerplate dropped to negative. The cost is small: reranking scores only about 20 candidates per query, not the whole corpus. This was the single highest-impact quality change in the build.

## 6. Oversized chunks split on sentence boundaries

Problem. Some parsed text blocks already exceeded the 800-token ceiling, shipping oversized chunks that diluted reranker scoring.

Decision. Split any block over the ceiling into pieces at sentence boundaries, regrouped up to the target size.

Rationale. Sentence-boundary splits keep chunks coherent, unlike fixed-character cuts that sever sentences. Consistent sizes give the reranker comparable units to score.

## 7. Front-matter boilerplate filtered at chunk level

Problem. The table of contents and forward-looking-statement boilerplate kept surfacing. A block-level junk filter missed the TOC because the text was assembled from several small blocks, so no single block held the full phrase.

Decision. Apply the junk filter to the final assembled chunk, not only to individual blocks.

Rationale. Filtering after assembly catches boilerplate that only becomes recognizable once merged. This removed the TOC chunk a block-level filter could not catch.

## 8. CPU-only stack via FastEmbed

Problem. The development machine has no GPU. Many embedding stacks pull in PyTorch and assume CUDA.

Decision. Use FastEmbed for both dense and sparse embedding, and a CPU-friendly dense model.

Rationale. FastEmbed runs ONNX inference on CPU without PyTorch overhead, keeping the embedding of about 1,300 chunks to a few minutes. The whole pipeline runs on CPU, matching the Linux deployment target.

## 9. Grounding enforced by instruction and verified by behavior

Problem. RAG systems can hallucinate by drawing on the model's prior knowledge instead of the retrieved excerpts.

Decision. Instruct the answer model to use only the provided excerpts, cite each claim by Item, and decline when the answer is absent.

Rationale. Verified in practice: asked about Palantir customer concentration, a disclosure not in the excerpts, the system reported the absence and named what would be needed rather than inventing a figure. Declining correctly separates a trustworthy financial tool from a demo.
