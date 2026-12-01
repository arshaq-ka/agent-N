"""Tests for environment-backed settings and safe email dry-run behavior."""

from app.config import get_settings


def test_settings_load_expected_environment_variables(monkeypatch):
    """Map the documented environment variables to application settings."""
    monkeypatch.setattr("app.config.load_dotenv", lambda: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setenv("SMTP_HOST", "smtp.example.org")
    monkeypatch.setenv("SMTP_USER", "sender@example.org")
    monkeypatch.setenv("SMTP_PASSWORD", "test-password")
    monkeypatch.setenv("LEAD_EMAIL_TO", "team@example.org")
    monkeypatch.setenv("YTI_CONTACT_EMAIL", "contact@example.org")
    monkeypatch.setenv("DRY_RUN", "true")
    get_settings.cache_clear()
    try:
        settings = get_settings()
    finally:
        get_settings.cache_clear()

    assert settings.dry_run is True
    assert settings.gemini_model == "gemini-test-model"
    assert settings.smtp_username == "sender@example.org"
    assert str(settings.yti_team_email) == "team@example.org"
