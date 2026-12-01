"""Tests for Gemini model configuration without remote API calls."""

from pathlib import Path

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import DEFAULT_GEMINI_MODEL, get_settings
from app.llm import get_llm


def _clear_settings_cache() -> None:
    """Clear cached settings between environment-based checks."""
    get_settings.cache_clear()


def test_get_llm_errors_clearly_when_google_api_key_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail before model creation when no Google AI Studio key is configured."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    _clear_settings_cache()
    try:
        with pytest.raises(
            ValueError,
            match=r"GOOGLE_API_KEY is missing in \.env",
        ):
            get_llm()
    finally:
        _clear_settings_cache()


def test_get_llm_returns_gemini_model_with_dummy_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construct the Gemini client locally without making an API request."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setenv("SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("SMTP_USER", "sender@example.org")
    monkeypatch.setenv("SMTP_PASSWORD", "test-password")
    monkeypatch.setenv("LEAD_EMAIL_TO", "team@example.org")
    monkeypatch.setenv("YTI_CONTACT_EMAIL", "contact@example.org")
    _clear_settings_cache()
    try:
        llm = get_llm()
    finally:
        _clear_settings_cache()

    assert isinstance(llm, ChatGoogleGenerativeAI)
    assert llm.model.endswith(DEFAULT_GEMINI_MODEL)
    assert llm.temperature == 0.2
