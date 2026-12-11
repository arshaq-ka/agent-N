"""Load and validate application settings from a local `.env` file."""

from functools import lru_cache
import os

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
ALLOWED_LLM_PROVIDERS = ("gemini", "groq")


def _environment_values() -> dict[str, str]:
    """Load recognized application settings from the project-root `.env`."""
    load_dotenv()
    env_to_field = {
        "LLM_PROVIDER": "llm_provider",
        "GOOGLE_API_KEY": "google_api_key",
        "GEMINI_MODEL": "gemini_model",
        "GROQ_API_KEY": "groq_api_key",
        "GROQ_MODEL": "groq_model",
        "SMTP_HOST": "smtp_host",
        "SMTP_USER": "smtp_user",
        "SMTP_PASSWORD": "smtp_password",
        "LEAD_EMAIL_TO": "lead_email_to",
        "DRY_RUN": "dry_run",
        "DEBUG": "debug",
        "SMTP_PORT": "smtp_port",
        "SMTP_USE_TLS": "smtp_use_tls",
        "YTI_CONTACT_EMAIL": "yti_contact_email",
        "CHROMA_DIR": "chroma_dir",
        "YTI_WEBSITE_URL": "website_url",
        "MAX_WEBSITE_PAGES": "max_website_pages",
    }
    return {
        field: value
        for env_name, field in env_to_field.items()
        if (value := os.getenv(env_name)) is not None
    }


class Settings(BaseModel):
    """Validated settings used by ingestion, the agent, and lead delivery."""

    model_config = ConfigDict(extra="ignore")

    llm_provider: str = "gemini"
    google_api_key: str = ""
    gemini_model: str = Field(default=DEFAULT_GEMINI_MODEL, min_length=1)
    groq_api_key: str = ""
    groq_model: str = Field(default=DEFAULT_GROQ_MODEL, min_length=1)
    smtp_host: str = ""
    smtp_user: str = ""
    smtp_password: str = ""
    lead_email_to: EmailStr
    dry_run: bool = True
    debug: bool = False
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_use_tls: bool = True
    yti_contact_email: EmailStr
    chroma_dir: str = "data/chroma"
    website_url: str = "https://ytincubator.com/"
    max_website_pages: int = Field(default=40, ge=1, le=200)

    def __init__(self, **data: object):
        """Read project environment values, with explicit arguments taking priority."""
        env_values = _environment_values()
        env_values.update(data)
        super().__init__(**env_values)

    @model_validator(mode="after")
    def require_selected_provider_key(self) -> "Settings":
        """Require an API key only for the currently selected provider."""
        provider = self.llm_provider.strip().lower()
        if provider not in ALLOWED_LLM_PROVIDERS:
            allowed = ", ".join(ALLOWED_LLM_PROVIDERS)
            raise ValueError(
                f"LLM_PROVIDER must be one of: {allowed}."
            )
        if provider == "gemini" and not self.google_api_key.strip():
            raise ValueError("GOOGLE_API_KEY is missing in .env")
        if provider == "groq" and not self.groq_api_key.strip():
            raise ValueError("GROQ_API_KEY is missing in .env")
        return self

    @model_validator(mode="after")
    def require_smtp_when_sending(self) -> "Settings":
        """Require complete SMTP configuration only for live email delivery."""
        if not self.dry_run:
            missing = [
                name
                for name, value in (
                    ("SMTP_HOST", self.smtp_host),
                    ("SMTP_USER", self.smtp_user),
                    ("SMTP_PASSWORD", self.smtp_password),
                )
                if not value.strip()
            ]
            if missing:
                raise ValueError(
                    f"{', '.join(missing)} required when DRY_RUN=false."
                )
        return self

    @property
    def smtp_username(self) -> str:
        """Return the SMTP account name expected by the email service."""
        return self.smtp_user

    @property
    def yti_team_email(self) -> EmailStr:
        """Return the configured recipient for founder lead summaries."""
        return self.lead_email_to


@lru_cache
def get_settings() -> Settings:
    """Load `.env` values and return the validated application configuration."""
    env_values = _environment_values()
    provider = str(env_values.get("llm_provider", "gemini")).strip().lower()
    if provider not in ALLOWED_LLM_PROVIDERS:
        raise ValueError(
            "LLM_PROVIDER must be one of: gemini, groq "
            "(allowed values: gemini, groq)."
        )
    if provider == "gemini" and not str(env_values.get("google_api_key", "")).strip():
        raise ValueError("GOOGLE_API_KEY is missing in .env")
    if provider == "groq" and not str(env_values.get("groq_api_key", "")).strip():
        raise ValueError("GROQ_API_KEY is missing in .env")
    return Settings(**env_values)
