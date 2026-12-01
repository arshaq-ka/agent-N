"""Validated founder leads and confirmed email delivery."""

from email.message import EmailMessage
import logging
from pathlib import Path
import smtplib
import ssl
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    ValidationError,
    field_validator,
)

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class Lead(BaseModel):
    """Founder-provided information for a YTI team inquiry."""

    model_config = ConfigDict(validate_assignment=True)

    name: str = Field(min_length=1)
    email: EmailStr
    startup_summary: str = Field(min_length=1)
    stage: str = ""
    needs: str = ""
    recommended_programs: list[str] = Field(default_factory=list)
    recommended_facilities: list[str] = Field(default_factory=list)

    @field_validator("name", "startup_summary")
    @classmethod
    def reject_blank_required_text(cls, value: str) -> str:
        """Reject whitespace-only required lead details."""
        value = value.strip()
        if not value:
            raise ValueError("This field must not be blank.")
        return value


def _format_lead(lead: Lead) -> str:
    """Format lead fields as a readable email body."""
    programs = ", ".join(lead.recommended_programs) or "Not specified"
    facilities = ", ".join(lead.recommended_facilities) or "Not specified"
    return (
        "New founder inquiry for Yenepoya Technology Incubator\n\n"
        f"Name: {lead.name}\n"
        f"Email: {lead.email}\n"
        f"Startup summary: {lead.startup_summary}\n"
        f"Stage: {lead.stage or 'Not specified'}\n"
        f"Needs: {lead.needs or 'Not specified'}\n"
        f"Recommended programs: {programs}\n"
        f"Recommended facilities: {facilities}\n"
    )


def _send_with_settings(lead: Lead, settings: Settings) -> str:
    """Write a dry-run message or deliver the lead through configured SMTP."""
    try:
        lead = Lead.model_validate(lead.model_dump())
    except ValidationError:
        return "Error sending lead email: lead details are missing or invalid."

    if (
        not lead.name.strip()
        or not str(lead.email).strip()
        or not lead.startup_summary.strip()
    ):
        return "Error sending lead email: name, email, and startup summary are required."

    message = EmailMessage()
    message["Subject"] = "New founder inquiry - Yenepoya Technology Incubator"
    message["From"] = settings.smtp_user
    message["To"] = str(settings.lead_email_to)
    message.set_content(_format_lead(lead))

    try:
        if settings.dry_run:
            outbox = Path("data/outbox")
            outbox.mkdir(parents=True, exist_ok=True)
            output_path = outbox / f"lead-{uuid4().hex}.txt"
            output_path.write_text(message.as_string(), encoding="utf-8")
            logger.info("DRY_RUN enabled; wrote lead email to %s.", output_path)
            return f"DRY_RUN: email written to {output_path} (not sent)."

        with smtplib.SMTP(
            settings.smtp_host,
            settings.smtp_port,
            timeout=20,
        ) as server:
            if settings.smtp_use_tls:
                server.starttls(context=ssl.create_default_context())
            server.login(settings.smtp_user, settings.smtp_password)
            server.send_message(message)
        return "Lead email sent successfully."
    except (OSError, smtplib.SMTPException) as exc:
        logger.exception("Unable to deliver the YTI lead email.")
        return f"Error sending lead email: {exc}"


def send_lead_email(lead: Lead) -> str:
    """Deliver a validated lead or save it locally when dry-run is enabled."""
    try:
        settings = get_settings()
    except ValidationError:
        return "Error sending lead email: application configuration is missing or invalid."
    return _send_with_settings(lead, settings)


class LeadMailer:
    """Adapter for the API's configured lead-email service."""

    def __init__(self, settings: Settings):
        self._settings = settings

    def send(self, lead: Lead) -> str:
        """Send or locally stage a confirmed lead using injected settings."""
        return _send_with_settings(lead, self._settings)
