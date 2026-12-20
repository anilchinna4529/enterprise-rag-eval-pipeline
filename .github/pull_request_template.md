## Summary
- What changed and why?

## Engineering Checklist
- [ ] No secrets, `.env` files, or proprietary data added
- [ ] PII redaction and RBAC metadata filtering remain enforced
- [ ] Unit tests pass (`pytest -v`)
- [ ] Ground-truth RAG evaluation meets thresholds (`python -m eval.run_eval`)
- [ ] Prompt/config changes logged with LangSmith trace notes (if applicable)
