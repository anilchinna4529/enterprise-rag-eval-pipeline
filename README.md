# Enterprise RAG Eval Pipeline

Multi-format enterprise policy Q&A service with OCR hooks, pre-LLM PII redaction, RBAC filtering, and CI-gated RAGAS/LangSmith evaluation.

![Status](https://img.shields.io/badge/status-active-brightgreen) ![License](https://img.shields.io/badge/license-MIT-blue) ![CI](https://github.com/kumarbetha/enterprise-rag-eval-pipeline/actions/workflows/ci.yml/badge.svg)

## Overview

Enterprise teams struggle to deploy Retrieval-Augmented Generation (RAG) safely because naive pipelines leak restricted documents, expose PII to external LLM APIs, and silently regress when prompts change. This service ingests PDF, Word, Excel, and Markdown policy documents, chunks by section with RBAC metadata, redacts PII before LLM invocation, enforces inline citations with explicit refusal, and blocks pull requests that fail ground-truth retrieval or faithfulness checks. All bundled sample data is synthetic.

## Live Demo & Screenshots

- **One-Click Cloud Deploy (FastAPI + Docker):** [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/kumarbetha/enterprise-rag-eval-pipeline) (uses `render.yaml` with `LLM_PROVIDER=mock`, health check `/health`, and Swagger UI at `/docs`).
- **Interactive API Docs (local/container):** `http://localhost:8000/docs` (FastAPI Swagger UI)
- **Sample Output & Architecture:**

```mermaid
flowchart LR
  Docs["Policy Docs (PDF / DOCX / XLSX / MD)"] --> OCR["Text Extraction + OCR Hook"]
  OCR --> Chunk["Section Chunker + Metadata (source, page, date, access_group)"]
  Chunk --> PII1["Pre-LLM PII Redaction"]
  PII1 --> VS["Vector Store (Memory / FAISS / Chroma / Pinecone / Azure AI Search)"]
  User["User Query + RBAC Groups"] --> PII2["Pre-LLM PII Redaction"]
  PII2 --> VS
  VS --> Filter["RBAC + Relevance Threshold Filter"]
  Filter -->|Context Sufficient| LLM["Low-Temp Grounded LLM + Citations"]
  Filter -->|Insufficient| Refusal["Explicit Refusal"]
  LLM --> Eval["eval/run_eval.py (CI Gate + RAGAS/LangSmith)"]
```

## Tech Stack

- **API & Runtime:** Python 3.11, FastAPI, Pydantic v2, Uvicorn
- **Ingestion & OCR:** `pypdf`, `python-docx`, `openpyxl`, `pytesseract` (optional OCR for scanned pages)
- **RAG & Vector Stores:** LangChain, OpenAI / Azure OpenAI (plus offline deterministic `mock` provider), pluggable interface for FAISS, ChromaDB, Pinecone, Azure AI Search
- **Evaluation & Observability:** Ground-truth JSONL regression suite, RAGAS & LangSmith integration hooks
- **DevOps & Quality:** Docker, Docker Compose, GitHub Actions CI, `pytest`, `ruff`

## Key Features & Engineering Decisions

- **Defense-in-Depth PII Redaction:** Deterministic masking (`EMAIL`, `SSN`, `CREDIT_CARD`, `PHONE`, `EMP_ID`) runs on both ingested chunks and incoming user queries before any LLM call (`src/pii.py`).
- **Pre-Generation RBAC Filtering:** `access_group` metadata filtering happens inside vector retrieval (`src/vectorstore.py`), preventing restricted policies (e.g., `finance`, `engineering`) from ever entering the LLM context window for unauthorized users.
- **Section-Aware Chunking:** Preserves heading structure and attaches `source`, `page`, `date`, `access_group`, and `section` metadata for reliable inline citations (`src/ingestion.py`).
- **Grounded Low-Temperature Answers & Refusal:** Enforces `temperature=0.0`, `[source p.page]` citations, and explicit refusal when top cosine similarity falls below `MIN_RELEVANCE_SCORE` (`src/rag_service.py`).
- **Zero-Key Offline Mode for CI:** Runs end-to-end with `LLM_PROVIDER=mock` and `VECTOR_STORE_BACKEND=local_memory` so every PR executes deterministic unit tests and regression checks without leaking API keys.

## Evaluation & Outcomes

The CI workflow runs `python -m eval.run_eval --min-hit-rate 0.80 --min-faithfulness 0.80` against [`eval/ground_truth.jsonl`](eval/ground_truth.jsonl), covering answerable policy queries, RBAC-blocked cross-group queries, and out-of-scope refusal checks:

| Metric | Target Gate | Methodology |
| :--- | :--- | :--- |
| **Retrieval Hit Rate** | >= 0.80 | Expected `source` present in top-k retrieved citations |
| **Answer Faithfulness** | >= 0.80 | Grounded answer contains all expected factual keywords without refusal |
| **Refusal Accuracy** | 1.00 | Out-of-scope and unauthorized RBAC queries explicitly refused |

Production deployments can enable `LANGSMITH_TRACING=true` and run RAGAS faithfulness/context-precision scoring on prompt revisions.

## Getting Started

For hosted model configuration and optional tracing, see the
[OpenAI and Azure OpenAI setup guide](docs/llm-providers.md).

### Local Run (No API Keys Required)
```bash
git clone https://github.com/kumarbetha/enterprise-rag-eval-pipeline.git
cd enterprise-rag-eval-pipeline
cp .env.example .env
pip install -r requirements.txt
pytest -v
python -m eval.run_eval
uvicorn src.api:app --reload
```

### Optional local Chroma store

Set `VECTOR_STORE_BACKEND=chroma` and choose a writable `CHROMA_PERSIST_DIR`
(default `./chroma_db`). Ingest the sample documents into the new store.
Chroma downloads its default embedding model on first use. Retrieval filters
by group before ranking and returns cosine similarities. Keep `local_memory`
for the offline evaluation.

### Docker Compose
```bash
cp .env.example .env
docker compose up --build
```
Then open `http://localhost:8000/docs` or query:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the home office stipend?", "user_groups": ["all_employees"]}'
```

## Project Structure

```text
enterprise-rag-eval-pipeline/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── workflows/ci.yml
│   └── pull_request_template.md
├── docs/architecture.md
├── eval/
│   ├── ground_truth.jsonl
│   └── run_eval.py
├── sample_data/
│   ├── finance_expense_policy.md
│   ├── hr_remote_work_policy.md
│   └── security_access_policy.md
├── src/
│   ├── api.py
│   ├── config.py
│   ├── ingestion.py
│   ├── pii.py
│   ├── rag_service.py
│   └── vectorstore.py
├── tests/test_rag_pipeline.py
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## What I Learned

- Enforcing RBAC at the retrieval query layer eliminates an entire class of post-generation leakage bugs compared to prompt-only access instructions.
- Separating retrieval hit-rate, answer faithfulness, and explicit refusal accuracy in CI catches regressions immediately whenever chunk size, overlap, or system prompts change.
- Providing a deterministic offline mode makes RAG repositories reliably testable in GitHub Actions without exposing paid API keys.

## Status & Roadmap

- **Status:** Active (`v0.1.0`) — CI-gated on every push and pull request.
- **Roadmap:** `v0.2` adds pluggable FAISS/Chroma adapters, live RAGAS faithfulness scoring, and CI latency budgets.

## Contributors

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and our [`good first issue`](https://github.com/kumarbetha/enterprise-rag-eval-pipeline/labels/good%20first%20issue) tasks. Contributors are credited here and in release notes upon merge.
