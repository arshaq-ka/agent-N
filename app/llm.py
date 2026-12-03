"""Switchable Gemini and Groq model construction."""

from app.config import ALLOWED_LLM_PROVIDERS, get_settings
from typing import Any


def get_llm():
    """Create the selected provider's chat model without making an API call."""
    settings = get_settings()
    provider = settings.llm_provider.strip().lower()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=settings.google_api_key,
            temperature=0.2,
            max_retries=1,
        )
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=0.2,
            max_retries=1,
        )
    raise ValueError(
        "LLM_PROVIDER is invalid. Allowed values: "
        + ", ".join(ALLOWED_LLM_PROVIDERS)
        + "."
    )


def get_structured_output(model: Any, schema: type) -> Any:
    """Attach Pydantic structured output using the active provider method."""
    settings = get_settings()
    if settings.llm_provider.strip().lower() == "groq":
        return model.with_structured_output(schema, method="json_schema")
    return model.with_structured_output(schema)
