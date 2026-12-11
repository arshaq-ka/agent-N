"""FastAPI endpoints backed by the per-session LangGraph conversation."""

import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent import SAFE_FALLBACK, FounderAgent, build_verified_safe_reply
from app.config import Settings, get_settings
from app.models import (
    ChatRequest,
    ChatResponse,
    ConfirmationRequest,
    ConfirmationResponse,
)
from app.tools import LeadMailer

logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)

ALLOWED_ORIGINS = ["http://localhost:5500"]


def create_app(
    settings: Settings | None = None,
    agent: FounderAgent | None = None,
    mailer: LeadMailer | None = None,
) -> FastAPI:
    """Create the API with lazily configured services or injected test doubles."""
    app = FastAPI(title="YTI Founder Support Agent")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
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
        try:
            agent_instance = get_agent()
            reply = agent_instance.run_chat(request.session_id, request.message)
            state = agent_instance.get_session_state(request.session_id)
            if not isinstance(reply, str) or not reply.strip():
                logger.warning("Empty /chat reply [reason=empty reply]")
                reply = build_verified_safe_reply(state.get("turn_chunks", []))
                if reply is None:
                    logger.warning(
                        "Empty /chat recovery used [path=generic fallback; "
                        "reason=built safe reply failed]"
                    )
                    reply = SAFE_FALLBACK
                else:
                    logger.warning(
                        "Empty /chat recovery used [path=built safe reply; "
                        "reason=empty reply]"
                    )
            pending = bool(
                state.get("awaiting_confirmation")
                or (state.get("consent_granted") and not state.get("email_sent"))
            )
            return ChatResponse(reply=reply, pending_confirmation=pending)
        except Exception as exc:
            text = str(exc).lower()
            if "429" in text or "rate limit" in text or "quota" in text:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit reached, please wait a minute and try again",
                ) from exc
            raise

    @app.post("/leads/confirm", response_model=ConfirmationResponse)
    def confirm_lead(request: ConfirmationRequest) -> ConfirmationResponse:
        """Submit explicit consent or refusal through the conversation graph."""
        try:
            agent_instance = get_agent()
            state = agent_instance.get_session_state(request.session_id)
        except Exception as exc:
            text = str(exc).lower()
            if "429" in text or "rate limit" in text or "quota" in text:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit reached, please wait a minute and try again",
                ) from exc
            raise
        if state.get("email_sent"):
            raise HTTPException(
                status_code=409,
                detail="The lead email has already been processed.",
            )
        message = (
            "Yes, I confirm that you may email my details."
            if request.confirmed
            else "No, do not send my details."
        )
        try:
            reply = agent_instance.run_chat(request.session_id, message)
        except Exception as exc:
            text = str(exc).lower()
            if "429" in text or "rate limit" in text or "quota" in text:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit reached, please wait a minute and try again",
                ) from exc
            raise
        state = agent_instance.get_session_state(request.session_id)
        result = state.get("email_result")
        if isinstance(result, str) and result.startswith("Error sending lead email:"):
            raise HTTPException(status_code=502, detail=result)
        sent = result == "Lead email sent successfully." or (
            isinstance(result, str) and result.startswith("DRY_RUN:")
        )
        return ConfirmationResponse(sent=sent, message=result or reply)

    return app


app = create_app()
