"""Google Gemini model construction."""

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings


def get_llm() -> ChatGoogleGenerativeAI:
    """Create the configured Gemini chat model without making an API call."""
    settings = get_settings()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0.2,
    )
