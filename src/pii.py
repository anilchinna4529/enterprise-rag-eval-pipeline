"""Pre-LLM PII redaction utilities using deterministic regex rules."""

from dataclasses import dataclass
import re

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[- ]?){3}\d{4}\b")),
    ("PHONE", re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")),
    ("EMP_ID", re.compile(r"\bEMP-\d{5,8}\b")),
    (
        "IPV4",
        re.compile(
            r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
        ),
    ),
]


@dataclass(frozen=True)
class RedactionResult:
    text: str
    redacted_counts: dict[str, int]


def redact_pii(text: str) -> RedactionResult:
    """Replace common PII entities with typed placeholders before LLM calls."""
    redacted_counts: dict[str, int] = {}
    cleaned = text
    for label, pattern in _PII_PATTERNS:
        cleaned, count = pattern.subn(f"[REDACTED_{label}]", cleaned)
        if count:
            redacted_counts[label] = count
    return RedactionResult(text=cleaned, redacted_counts=redacted_counts)
