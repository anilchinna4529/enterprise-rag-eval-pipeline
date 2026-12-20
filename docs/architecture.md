# Architecture Notes

## Design Goals
1. **Zero Unauthorized Leakage:** Enforce `access_group` metadata filtering at vector retrieval time—never after generation.
2. **Pre-LLM Privacy:** Run deterministic PII redaction on both ingested documents and incoming user queries before any LLM call.
3. **Grounded Refusal:** Require low-temperature (`0.0`) generation, inline `[source p.page]` citations, and explicit refusal when cosine similarity drops below `MIN_RELEVANCE_SCORE`.
4. **CI-Gated Prompts:** Run `eval/run_eval.py` on every pull request so retrieval hit-rate and answer faithfulness regressions fail the build early.

## Swapping to Production Backends
- Set `LLM_PROVIDER=openai` or `azure` with credentials in `.env` (never committed).
- Implement/enable `faiss`, `chroma`, `pinecone`, or `azure_ai_search` adapters in `src/vectorstore.py`.
- Enable `LANGSMITH_TRACING=true` to trace prompt revisions and retrieval latency in LangSmith.
- Uncomment `tesseract-ocr` in `Dockerfile` to enable scanned-PDF OCR in container builds.
