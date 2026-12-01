"""FastAPI endpoints backed by the per-session LangGraph conversation."""

from fastapi import FastAPI, HTTPException

from app.agent import FounderAgent
from app.config import Settings, get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    ConfirmationRequest,
    ConfirmationResponse,
)
from app.tools import LeadMailer


def create_app(
    settings: Settings | None = None,
    agent: FounderAgent | None = None,
    mailer: LeadMailer | None = None,
) -> FastAPI:
    """Create the API with lazily configured services or injected test doubles."""
    app = FastAPI(title="YTI Founder Support Agent")
    app.state.settings = settings
    app.state.agent = agent
    app.state.mailer = mailer

    def configured_settings() -> Settings:
        """Load configuration only when an agent is first requested."""
        if app.state.settings is None:
            app.state.settings = get_settings()
        return app.state.settings

    def get_agent() -> FounderAgent:
        """Create a checkpointer-backed agent when needed."""
        if app.state.agent is None:
            send_fn = app.state.mailer.send if app.state.mailer is not None else None
            app.state.agent = FounderAgent(
                configured_settings(),
                send_fn=send_fn,
            )
        return app.state.agent

    @app.get("/health")
    def health() -> dict[str, str]:
        """Return a liveness response without requiring API credentials."""
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        """Run one user turn against the session's persistent graph state."""
        agent_instance = get_agent()
        reply = agent_instance.run_chat(request.session_id, request.message)
        state = agent_instance.get_session_state(request.session_id)
        pending = bool(state.get("confirmed") or state.get("awaiting_confirmation"))
        return ChatResponse(reply=reply, pending_confirmation=pending)

    @app.post("/leads/confirm", response_model=ConfirmationResponse)
    def confirm_lead(request: ConfirmationRequest) -> ConfirmationResponse:
        """Submit explicit consent or refusal through the conversation graph."""
        agent_instance = get_agent()
        state = agent_instance.get_session_state(request.session_id)
        if state.get("email_sent"):
            raise HTTPException(
                status_code=409,
                detail="The lead email has already been processed.",
            )
        if not state.get("lead"):
            raise HTTPException(
                status_code=404,
                detail="No founder lead is available for confirmation.",
            )

        message = (
            "Yes, I confirm that you may email my details."
            if request.confirmed
            else "No, do not send my details."
        )
        reply = agent_instance.run_chat(request.session_id, message)
        state = agent_instance.get_session_state(request.session_id)
        result = state.get("email_result")
        if isinstance(result, str) and result.startswith("Error sending lead email:"):
            raise HTTPException(status_code=502, detail=result)
        sent = result == "Lead email sent successfully."
        return ConfirmationResponse(sent=sent, message=result or reply)

    return app


app = create_app()
