# Contributing to `enterprise-rag-eval-pipeline`

Thanks for helping improve this project! Every contribution—docs, synthetic datasets, evaluation cases, or vector store adapters—is welcome and credited in release notes and the README contributors list.

## Quick Start
1. Fork the repository and create a short-lived branch (`feat/...`, `docs/...`, or `test/...`).
2. Install dependencies inside a virtualenv and verify tests and evals pass:
   ```bash
   pip install -r requirements.txt
   pytest -v
   python -m eval.run_eval --min-hit-rate 0.80 --min-faithfulness 0.80
   ```
3. Keep all sample documents and ground-truth fixtures **100% synthetic**—never submit real PII, API keys, or proprietary policies.
4. Open a pull request using conventional commits (e.g., `feat(vectorstore): add FAISS adapter`).

## Recognition
Contributors are acknowledged in GitHub release notes and our `## Contributors` section upon merge.
