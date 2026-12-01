"""Pydantic models for API payloads and agent state."""

from pydantic import BaseModel, Field

from app.tools import Lead


class ChatRequest(BaseModel):
    """A message within a founder conversation."""

    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=8000)


class ChatResponse(BaseModel):
    """Agent reply and whether a lead is awaiting confirmation."""

    reply: str
    pending_confirmation: bool = False


class ConfirmationRequest(BaseModel):
    """Explicit approval or rejection for a prepared lead email."""

    session_id: str = Field(min_length=1, max_length=128)
    confirmed: bool


class ConfirmationResponse(BaseModel):
    """Result of the lead confirmation action."""

    sent: bool
    message: str


class AgentOutput(BaseModel):
    """Structured answer returned by the language model."""

    reply: str
    lead: Lead | None = None


class RetrievedDocument(BaseModel):
    """A website passage together with its source URL."""

    content: str
    source: str


class ConversationTurn(BaseModel):
    """A previous exchange included as model context."""

    user: str
    assistant: str
