"""Unit and API tests for PII redaction, RBAC filtering, grounding, and refusal."""

from fastapi.testclient import TestClient

from src.api import app
from src.pii import redact_pii


def test_pii_redaction_masks_sensitive_entities() -> None:
    raw = "Contact jane.doe@example.com or 555-123-4567 (EMP-123456) SSN 123-45-6789."
    result = redact_pii(raw)
    assert "jane.doe@example.com" not in result.text
    assert "555-123-4567" not in result.text
    assert "EMP-123456" not in result.text
    assert "123-45-6789" not in result.text
    assert result.redacted_counts["EMAIL"] == 1
    assert result.redacted_counts["PHONE"] == 1
    assert result.redacted_counts["EMP_ID"] == 1
    assert result.redacted_counts["SSN"] == 1


def test_health_endpoint_and_seeded_docs() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["indexed_documents"] >= 3


def test_rbac_blocks_unauthorized_policy_document() -> None:
    with TestClient(app) as client:
        denied = client.post(
            "/query",
            json={
                "question": "What is the daily meal per diem for business travel?",
                "user_groups": ["all_employees"],
            },
        )
        assert denied.status_code == 200
        assert denied.json()["refused"] is True

        allowed = client.post(
            "/query",
            json={
                "question": "What is the daily meal per diem for business travel?",
                "user_groups": ["finance"],
            },
        )
        assert allowed.status_code == 200
        payload = allowed.json()
        assert payload["refused"] is False
        assert any(c["source"] == "finance_expense_policy.md" for c in payload["citations"])
        assert "75" in payload["answer"]


def test_pii_redacted_before_rag_response() -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={
                "question": "My email is alice@example.com. What is the home office stipend?",
                "user_groups": ["all_employees"],
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["redacted_entities"].get("EMAIL") == 1
        assert "750" in data["answer"]


def test_pii_redaction_masks_ipv4_addresses() -> None:
    raw = "Client IP 192.168.1.10 connected (invalid 999.999.999.999 ignored)."
    result = redact_pii(raw)
    assert "192.168.1.10" not in result.text
    assert "[REDACTED_IPV4]" in result.text
    assert "999.999.999.999" in result.text
    assert result.redacted_counts["IPV4"] == 1
