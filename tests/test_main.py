"""Tests for FastAPI delegation to session-backed agent conversations."""

from typing import Any

from fastapi.testclient import TestClient

from app.main import create_app
from app.tools import Lead

TEST_LEAD = Lead(
    name="Ada Founder",
    email="ada@example.org",
    startup_summary="A diagnostic device startup.",
)


class FakeAgent:
    """Provide deterministic stateful replies for endpoint tests."""

    def __init__(self):
        self.states: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str]] = []

    def run_chat(self, session_id: str, message: str) -> str:
        self.calls.append((session_id, message))
        state = self.states.setdefault(session_id, {})
        if message.startswith("Yes, I confirm"):
            state.update(
                {
                    "email_result": "Lead email sent successfully.",
                    "email_sent": True,
                    "confirmed": False,
                }
            )
            return "Lead email sent successfully."
        if message.startswith("No, do not"):
            state.update({"confirmed": False, "awaiting_confirmation": False})
            return "Understood; I will not send your details."
        state.update(
            {
                "lead": TEST_LEAD.model_dump(),
                "awaiting_confirmation": True,
                "confirmed": False,
            }
        )
        return "Would you like me to send your details?"

    def get_session_state(self, session_id: str) -> dict[str, Any]:
        return self.states.get(session_id, {})


class EmptyReplyAgent(FakeAgent):
    def run_chat(self, session_id: str, message: str) -> str:
        self.calls.append((session_id, message))
        return "  \n"


def test_chat_delegates_to_agent_with_session_id() -> None:
    agent = FakeAgent()
    client = TestClient(create_app(agent=agent))

    response = client.post(
        "/chat",
        json={"session_id": "founder-1", "message": "I want to learn about programs."},
    )

    assert response.status_code == 200
    assert response.json()["pending_confirmation"] is True
    assert agent.calls == [("founder-1", "I want to learn about programs.")]


def test_chat_replaces_an_empty_agent_reply() -> None:
    client = TestClient(create_app(agent=EmptyReplyAgent()))

    response = client.post(
        "/chat",
        json={"session_id": "empty-reply", "message": "Tell me about YTI."},
    )

    assert response.status_code == 200
    assert response.json()["reply"].strip()
    assert "YTI focuses on healthcare" in response.json()["reply"]
    assert "contact@ytincubator.com" in response.json()["reply"]


def test_confirm_endpoint_passes_clear_approval_to_agent() -> None:
    agent = FakeAgent()
    client = TestClient(create_app(agent=agent))
    client.post(
        "/chat",
        json={"session_id": "founder-2", "message": "Prepare an inquiry."},
    )

    response = client.post(
        "/leads/confirm",
        json={"session_id": "founder-2", "confirmed": True},
    )

    assert response.status_code == 200
    assert response.json()["sent"] is True
    assert agent.calls[-1] == (
        "founder-2",
        "Yes, I confirm that you may email my details.",
    )


def test_confirm_endpoint_passes_decline_without_sending() -> None:
    agent = FakeAgent()
    client = TestClient(create_app(agent=agent))
    client.post(
        "/chat",
        json={"session_id": "founder-3", "message": "Prepare an inquiry."},
    )

    response = client.post(
        "/leads/confirm",
        json={"session_id": "founder-3", "confirmed": False},
    )

    assert response.status_code == 200
    assert response.json()["sent"] is False
    assert agent.calls[-1] == ("founder-3", "No, do not send my details.")
