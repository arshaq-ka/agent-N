"""Tests for validated leads and safe email delivery behavior."""

from email.message import EmailMessage
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.tools import Lead, send_lead_email


def make_settings(dry_run: bool) -> Settings:
    """Create settings suitable for isolated mailer tests."""
    return Settings(
        google_api_key="test-key",
        smtp_host="smtp.example.org",
        smtp_user="sender@example.org",
        smtp_password="test-password",
        lead_email_to="team@example.org",
        yti_contact_email="contact@example.org",
        dry_run=dry_run,
    )


def make_lead() -> Lead:
    """Create a valid lead with all required details."""
    return Lead(
        name="Ada Founder",
        email="ada@example.org",
        startup_summary="A diagnostic device startup.",
        stage="Prototype",
        needs="Clinical validation",
        recommended_programs=["BIRAC ETA"],
        recommended_facilities=["Clinical Trial Facility"],
        recommended_program_urls={
            "BIRAC ETA": "https://ytincubator.com/ETA.php"
        },
    )


def test_lead_rejects_invalid_email_and_missing_required_fields() -> None:
    """Require a valid email and all mandatory lead details."""
    with pytest.raises(ValidationError):
        Lead(name="Ada", email="not-an-email", startup_summary="Startup")
    with pytest.raises(ValidationError):
        Lead(name="Ada", email="ada@example.org")
    with pytest.raises(ValidationError):
        Lead(name="   ", email="ada@example.org", startup_summary="Startup")


def test_dry_run_writes_email_to_outbox_without_sending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist the formatted email locally when DRY_RUN is enabled."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.tools.get_settings", lambda: make_settings(dry_run=True))

    result = send_lead_email(make_lead())

    outbox_files = list((tmp_path / "data" / "outbox").glob("*.txt"))
    assert result.startswith("DRY_RUN: email written to")
    assert len(outbox_files) == 1
    content = outbox_files[0].read_text(encoding="utf-8")
    assert "To: team@example.org" in content
    assert "Name: Ada Founder" in content
    assert "Startup summary: A diagnostic device startup." in content
    assert "Subject: New founder inquiry: Ada Founder" in content
    assert "From: yti-agent@localhost" in content
    assert "https://ytincubator.com/ETA.php" in content


def test_non_dry_run_sends_to_configured_lead_recipient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use SMTP only when dry-run is disabled and address the configured inbox."""
    sent_messages: list[EmailMessage] = []

    class FakeSMTP:
        def __init__(self, host: str, port: int, timeout: int):
            assert host == "smtp.example.org"
            assert port == 587
            assert timeout == 20

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def starttls(self, context):
            return None

        def login(self, username: str, password: str):
            assert username == "sender@example.org"
            assert password == "test-password"

        def send_message(self, message: EmailMessage):
            sent_messages.append(message)

    monkeypatch.setattr("app.tools.get_settings", lambda: make_settings(dry_run=False))
    monkeypatch.setattr("app.tools.smtplib.SMTP", FakeSMTP)

    result = send_lead_email(make_lead())

    assert result == "Lead email sent successfully."
    assert len(sent_messages) == 1
    assert sent_messages[0]["To"] == "team@example.org"
    assert sent_messages[0]["Subject"] == "New founder inquiry: Ada Founder"
    assert sent_messages[0]["From"] == "sender@example.org"
