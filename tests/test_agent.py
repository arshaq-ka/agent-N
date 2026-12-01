"""Tests for LangGraph lead clarification, retrieval, and consent gating."""

from typing import Any

from app.agent import FounderAgent, LeadExtraction, RecommendationOutput
from app.config import Settings
from app.tools import Lead


def make_settings() -> Settings:
    """Provide safe in-memory configuration for graph tests."""
    return Settings(
        google_api_key="test-key",
        smtp_host="smtp.example.org",
        smtp_user="sender@example.org",
        smtp_password="test-password",
        lead_email_to="team@example.org",
        yti_contact_email="contact@example.org",
    )


class FakeExtractor:
    """Return scripted structured lead fields without calling Claude."""

    def __init__(self, outputs: dict[str, LeadExtraction]):
        self.outputs = outputs

    def invoke(self, messages: list[Any]) -> LeadExtraction:
        return self.outputs.get(messages[-1].content, LeadExtraction())


class FakeRecommender:
    """Return grounded recommendation output without calling Claude."""

    def invoke(self, messages: list[Any]) -> RecommendationOutput:
        return RecommendationOutput(
            answer="BIRAC ETA may fit the prototype; the clinical trial facility can support validation.",
            recommended_programs=["BIRAC ETA"],
            recommended_facilities=["Clinical Trial Facility"],
        )


def make_agent(
    extractor: FakeExtractor,
    send_calls: list[Lead] | None = None,
    search_calls: list[tuple[str, int]] | None = None,
) -> FounderAgent:
    """Build an agent with external model, search, and email calls replaced."""
    sends = send_calls if send_calls is not None else []
    searches = search_calls if search_calls is not None else []

    def fake_search(query: str, k: int) -> list[dict[str, str | float]]:
        searches.append((query, k))
        return [
            {
                "text": "BIRAC ETA supports early-stage healthcare ventures.",
                "source_url": "https://ytincubator.com/ETA.php",
                "distance": 0.1,
            },
            {
                "text": "Clinical Trial Facility supports clinical validation.",
                "source_url": "https://ytincubator.com/clinical-trial-facility.php",
                "distance": 0.2,
            },
        ]

    def fake_send(lead: Lead) -> str:
        sends.append(lead)
        return "Lead email sent successfully."

    return FounderAgent(
        make_settings(),
        extractor=extractor,
        recommender=FakeRecommender(),
        search_fn=fake_search,
        send_fn=fake_send,
    )


def test_clarify_asks_one_question_then_recommends_with_sources() -> None:
    """Ask for missing stage/needs, then cite retrieved page URLs."""
    extractor = FakeExtractor(
        {
            "I want to apply for incubator support.": LeadExtraction(
                lead_requested=True
            ),
            "Prototype stage; I need clinical validation.": LeadExtraction(
                stage="Prototype",
                needs="Clinical validation",
            ),
        }
    )
    searches: list[tuple[str, int]] = []
    agent = make_agent(extractor, search_calls=searches)

    clarification = agent.run_chat(
        "founder-clarify",
        "I want to apply for incubator support.",
    )
    assert clarification.count("?") == 1
    assert "stage" in clarification.lower()
    assert searches == []

    recommendation = agent.run_chat(
        "founder-clarify",
        "Prototype stage; I need clinical validation.",
    )

    assert "BIRAC ETA" in recommendation
    assert "Clinical Trial Facility" in recommendation
    assert "https://ytincubator.com/ETA.php" in recommendation
    assert "https://ytincubator.com/clinical-trial-facility.php" in recommendation
    assert "Would you like me to send your details" in recommendation
    assert searches and searches[0][1] == 4
    state = agent.get_session_state("founder-clarify")
    assert state["lead"]["stage"] == "Prototype"
    assert state["lead"]["needs"] == "Clinical validation"


def test_personalized_program_question_clarifies_missing_stage_and_needs() -> None:
    """Request startup stage and needs before making a personalized fit."""
    agent = make_agent(FakeExtractor({}))

    reply = agent.run_chat(
        "founder-fit",
        "Which program is right for my startup?",
    )

    assert reply == "What stage is your startup at, and what are its main needs?"


def test_direct_send_request_sends_only_when_required_fields_are_complete() -> None:
    """Send only after explicit request with name, valid email, and summary."""
    message = (
        "Please send my details to YTI. I am Ada Founder, ada@example.org, "
        "building a diagnostic device."
    )
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                name="Ada Founder",
                email="ada@example.org",
                startup_summary="Building a diagnostic device.",
                stage="Prototype",
                needs="Clinical validation",
                lead_requested=True,
            )
        }
    )
    sent: list[Lead] = []
    agent = make_agent(extractor, send_calls=sent)

    reply = agent.run_chat("founder-send", message)

    assert reply == "Lead email sent successfully."
    assert len(sent) == 1
    assert sent[0].name == "Ada Founder"
    assert sent[0].email == "ada@example.org"
    state = agent.get_session_state("founder-send")
    assert state["email_sent"] is True
    assert state["confirmed"] is False


def test_yes_after_recommendation_sends_once_and_remembers_consent() -> None:
    """A clear yes to the graph's consent question sends a complete lead once."""
    initial_message = "I am Ada, ada@example.org, building a diagnostic startup."
    extractor = FakeExtractor(
        {
            initial_message: LeadExtraction(
                name="Ada Founder",
                email="ada@example.org",
                startup_summary="A diagnostic device startup.",
                stage="Prototype",
                needs="Clinical validation",
            )
        }
    )
    sent: list[Lead] = []
    agent = make_agent(extractor, send_calls=sent)

    recommendation = agent.run_chat("founder-consent", initial_message)
    assert "Would you like me to send your details" in recommendation

    result = agent.run_chat("founder-consent", "Yes, I agree.")
    assert result == "Lead email sent successfully."
    assert len(sent) == 1

    agent.run_chat("founder-consent", "Please send my details.")
    assert len(sent) == 1


def test_confirmed_send_clarifies_missing_email_before_sending() -> None:
    """A clear send request cannot bypass required lead contact details."""
    message = (
        "Please send my details. I am Ada, building a diagnostic startup, "
        "at prototype stage and need clinical validation."
    )
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                name="Ada Founder",
                startup_summary="A diagnostic device startup.",
                stage="Prototype",
                needs="Clinical validation",
                lead_requested=True,
            )
        }
    )
    sent: list[Lead] = []
    agent = make_agent(extractor, send_calls=sent)

    reply = agent.run_chat("founder-missing-email", message)

    assert reply == "What valid email address can the YTI team use to contact you?"
    assert sent == []


def test_affirmative_without_a_pending_request_does_not_send() -> None:
    """An unprompted yes is not treated as consent to share founder data."""
    sent: list[Lead] = []
    agent = make_agent(FakeExtractor({}), send_calls=sent)

    reply = agent.run_chat("founder-no-consent", "Yes.")

    assert sent == []
    assert "Would you like me to send your details" in reply
    assert agent.get_session_state("founder-no-consent")["confirmed"] is False


def test_session_checkpointer_keeps_lead_fields_isolated() -> None:
    """Persist extracted lead data per thread without mixing sessions."""
    extractor = FakeExtractor(
        {
            "My name is Ada.": LeadExtraction(name="Ada"),
            "My name is Bao.": LeadExtraction(name="Bao"),
        }
    )
    agent = make_agent(extractor)

    agent.run_chat("session-a", "My name is Ada.")
    agent.run_chat("session-b", "My name is Bao.")

    assert agent.get_session_state("session-a")["lead"]["name"] == "Ada"
    assert agent.get_session_state("session-b")["lead"]["name"] == "Bao"
