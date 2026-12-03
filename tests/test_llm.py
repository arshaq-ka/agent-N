"""Tests for switchable LLM configuration without remote API calls."""

from pathlib import Path

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.config import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    get_settings,
)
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
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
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
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-key")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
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
    assert llm.max_retries == 1


def test_unknown_provider_lists_allowed_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject provider names outside the supported Gemini and Groq options."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "other")
    _clear_settings_cache()
    try:
        with pytest.raises(ValueError, match=r"gemini.*groq"):
            get_llm()
    finally:
        _clear_settings_cache()


def test_get_llm_errors_when_groq_key_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Name GROQ_API_KEY when Groq is selected without a key."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    _clear_settings_cache()
    try:
        with pytest.raises(ValueError, match=r"GROQ_API_KEY is missing in \.env"):
            get_llm()
    finally:
        _clear_settings_cache()


def test_get_llm_returns_groq_model_with_dummy_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construct the Groq client locally without making an API request."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.config.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "dummy-groq-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.setenv("LEAD_EMAIL_TO", "team@example.org")
    monkeypatch.setenv("YTI_CONTACT_EMAIL", "contact@example.org")
    _clear_settings_cache()
    try:
        llm = get_llm()
    finally:
        _clear_settings_cache()

    assert isinstance(llm, ChatGroq)
    assert llm.model_name == DEFAULT_GROQ_MODEL
    assert llm.temperature == 0.2
