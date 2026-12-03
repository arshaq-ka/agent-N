"""Tests for LangGraph lead clarification, retrieval, and consent gating."""

import re
from typing import Any

from app.agent import (
    FounderAgent,
    LeadExtraction,
    ProgramRecommendation,
    RecommendationOutput,
)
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
        content = str(messages[-1].content)
        for key, output in reversed(list(self.outputs.items())):
            if key in content:
                return output
        return LeadExtraction()


class FakeRecommender:
    """Return grounded recommendation output without calling Claude."""

    def invoke(self, messages: list[Any]) -> RecommendationOutput:
        latest = next(
            (
                str(message.content)
                for message in reversed(messages)
                if hasattr(message, "content")
            ),
            "",
        )
        wearable = bool(
            re.search(r"\b(wearable|ecg|electronic|electronics|pcb|sensor)\b", latest, re.I)
        )
        clinical = bool(
            re.search(r"\b(clinical|trial|testing|validation)\b", latest, re.I)
        )
        return RecommendationOutput(
            answer="BIRAC ETA may fit the prototype; MSME could be a good match.",
            recommended_programs=["BIRAC ETA", "MSME"],
            recommended_facilities=(
                ["Clinical Trial Facility"]
                if re.search(r"\b(clinical|trial|testing|validation)\b", latest, re.I)
                else ["Electronics Workbench", "PCB Manufacturing and Assembly"]
                if re.search(r"\b(wearable|ecg|electronic|electronics|pcb|sensor)\b", latest, re.I)
                else []
            ),
            program_recommendations=[
                ProgramRecommendation(
                    name="BIRAC ETA",
                    reason="This early-stage support may help with healthcare prototyping.",
                    source_url="https://ytincubator.com/ETA.php",
                ),
                ProgramRecommendation(
                    name="MSME Business Incubator",
                    reason="Its manufacturing support may fit a prototype-stage venture.",
                    source_url="https://ytincubator.com/msme.php",
                ),
            ],
            source_urls=[
                "https://ytincubator.com/ETA.php",
                "https://ytincubator.com/msme.php",
            ],
        )


def make_agent(
    extractor: FakeExtractor,
    send_calls: list[Lead] | None = None,
    search_calls: list[tuple[str, int]] | None = None,
    recommender: FakeRecommender | Any | None = None,
) -> FounderAgent:
    """Build an agent with external model, search, and email calls replaced."""
    sends = send_calls if send_calls is not None else []
    searches = search_calls if search_calls is not None else []

    def fake_search(query: str, k: int) -> list[dict[str, str | float]]:
        searches.append((query, k))
        return [
            {
                "text": "BIRAC ETA supports early-stage healthcare prototyping ventures.",
                "source_url": "https://ytincubator.com/ETA.php",
                "distance": 0.1,
            },
            {
                "text": "MSME supports eligible manufacturing and medtech enterprises.",
                "source_url": "https://ytincubator.com/msme.php",
                "distance": 0.15,
            },
            {
                "text": "Clinical Trial Facility supports clinical validation.",
                "source_url": "https://ytincubator.com/clinical-trial-facility.php",
                "distance": 0.2,
            },
            {
                "text": "The Electronics Workbench supports prototype hardware development.",
                "source_url": "https://ytincubator.com/electronics-workbench.php",
                "distance": 0.3,
            },
            {
                "text": "PCB Manufacturing and assembly supports electronic circuit boards.",
                "source_url": "https://ytincubator.com/pcb-manufacturing-assembly.php",
                "distance": 0.4,
            },
        ]

    def fake_send(lead: Lead) -> str:
        sends.append(lead)
        return "Lead email sent successfully."

    return FounderAgent(
        make_settings(),
        extractor=extractor,
        recommender=recommender or FakeRecommender(),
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
                user_has_shared_project=True,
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
    assert searches and searches[0][1] == 6
    state = agent.get_session_state("founder-clarify")
    assert state["lead"]["stage"] == "prototype"
    assert state["lead"]["needs"].casefold() == "clinical validation"


def test_personalized_program_question_clarifies_missing_stage_and_needs() -> None:
    """Request startup stage and needs before making a personalized fit."""
    agent = make_agent(FakeExtractor({}))

    reply = agent.run_chat(
        "founder-fit",
        "Which program is right for my startup?",
    )

    assert reply == "What stage is your startup at, and what are its main needs?"


def test_general_facility_question_has_no_personal_recommendation_lines() -> None:
    """Answer general information questions without personal fit or send prompts."""
    agent = make_agent(FakeExtractor({}))

    reply = agent.run_chat(
        "general-facility",
        "What manufacturing facilities do you have?",
    )

    assert "Relevant programs:" not in reply
    assert "Relevant facilities:" not in reply
    assert "Would you like me to send your details" not in reply
    assert "Tell me about your idea and I can suggest which program and facilities fit." in reply
    assert "Sources:" in reply
    assert "Eligibility and funding details are confirmed by the YTI team." in reply


def test_wearable_ecg_idea_is_marked_as_shared_project() -> None:
    """Offer program/facility guidance and consent only after an owned idea is shared."""
    message = "I have a wearable ECG idea."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A wearable ECG device.",
                user_has_shared_project=True,
            )
        }
    )
    agent = make_agent(extractor)

    reply = agent.run_chat("wearable-ecg", message)

    assert "Relevant programs:" in reply
    assert "Would you like me to send your details to the YTI team?" in reply
    assert agent.get_session_state("wearable-ecg")["user_has_shared_project"] is True


def test_cautious_wording_and_funding_eligibility_line_are_added() -> None:
    """Avoid strong certainty language and always confirm eligibility with YTI."""
    message = "I need funding for my wearable ECG startup."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A wearable ECG startup.",
                needs="Funding",
                user_has_shared_project=True,
            )
        }
    )
    agent = make_agent(extractor)

    reply = agent.run_chat("cautious-funding", message)
    lowered = reply.casefold()

    assert "great fit" not in lowered
    assert "you qualify" not in lowered
    assert "you will receive" not in lowered
    assert "may fit" in lowered or "could be a good match" in lowered
    assert "Eligibility and funding details are confirmed by the YTI team." in reply


def test_answer_has_no_truncation_and_matching_program_names() -> None:
    """Keep clean program prose and ensure the intro and bullets agree."""
    message = "I have a wearable ECG idea and need funding."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A wearable ECG device.",
                needs="Funding",
                user_has_shared_project=True,
            )
        }
    )
    agent = make_agent(extractor)

    reply = agent.run_chat("clean-program-answer", message)

    assert "..." not in reply
    assert "BIRAC ETA" in reply
    assert "MSME" in reply or "MSME Business Incubator" in reply
    intro = reply.split("\n\n", 1)[0]
    assert "BIRAC ETA" in intro
    assert "MSME" in intro


def test_tbi_is_not_recommended_and_described_need_phrase_is_absent() -> None:
    """Reject disallowed incubator funders and generic recommendation reasons."""
    message = "I have a seed-stage medical device startup and need funding."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A seed-stage medical device startup.",
                stage="Seed",
                needs="Funding",
                user_has_shared_project=True,
            )
        }
    )

    class DisallowedRecommender:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            return RecommendationOutput(
                answer="TBI 2.0 may support the incubator.",
                recommended_programs=["TBI 2.0", "SISFS"],
                program_recommendations=[
                    ProgramRecommendation(
                        name="TBI 2.0",
                        reason="It supports the incubator itself.",
                        source_url="https://ytincubator.com/about-us.php",
                    ),
                    ProgramRecommendation(
                        name="Startup India Seed Fund Scheme",
                        reason="The seed fund provides startup seed funding.",
                        source_url="https://ytincubator.com/sisfs.php",
                    ),
                ],
                source_urls=[
                    "https://ytincubator.com/about-us.php",
                    "https://ytincubator.com/sisfs.php",
                ],
            )

    def fake_search(query: str, k: int) -> list[dict[str, str | float]]:
        return [
            {
                "text": "Startup India Seed Fund Scheme provides seed funding for startups.",
                "source_url": "https://ytincubator.com/sisfs.php",
                "distance": 0.1,
            },
        ]

    agent = FounderAgent(
        make_settings(),
        extractor=extractor,
        recommender=DisallowedRecommender(),
        search_fn=fake_search,
        send_fn=lambda lead: "Lead email sent successfully.",
    )

    reply = agent.run_chat("allowlist-test", message)
    lowered = reply.casefold()

    assert "tbi 2.0" not in lowered
    assert "k-tech" not in lowered
    assert "startup karnataka" not in lowered
    assert "described need" not in lowered


def test_funding_question_merges_program_pages_and_returns_multiple_matches() -> None:
    """Search funding/eligibility pages and preserve multiple supported programs."""
    message = "I have a seed-stage medtech startup and need funding."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A seed-stage medical device startup.",
                stage="Seed",
                needs="Funding",
                user_has_shared_project=True,
            )
        }
    )
    searches: list[tuple[str, int]] = []

    def fake_search(query: str, k: int) -> list[dict[str, str | float]]:
        searches.append((query, k))
        if "funding programs eligibility" in query:
            return [
                {
                    "text": "SISFS provides a seed support mechanism for startups.",
                    "source_url": "https://ytincubator.com/sisfs.php",
                    "distance": 0.1,
                },
                {
                    "text": "MSME offers manufacturing support options for eligible medical enterprises.",
                    "source_url": "https://ytincubator.com/msme.php",
                    "distance": 0.2,
                },
            ]
        return [
            {
                "text": "MedTech incubation supports medical technology startups.",
                "source_url": "https://ytincubator.com/Medtech.php",
                "distance": 0.1,
            },
            {
                "text": "SISFS provides seed funding support.",
                "source_url": "https://ytincubator.com/sisfs.php",
                "distance": 0.2,
            },
        ]

    class FundingRecommender:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            return RecommendationOutput(
                answer="The retrieved pages indicate possible funding support.",
                recommended_programs=[
                    "Startup India Seed Fund Scheme",
                    "MSME Business Incubator",
                    "BIRAC-NBM MedTech Facility",
                ],
                program_recommendations=[
                    ProgramRecommendation(
                        name="Startup India Seed Fund Scheme",
                        reason="The seed fund provides seed funding for startup-stage applicants.",
                        source_url="https://ytincubator.com/sisfs.php",
                    ),
                    ProgramRecommendation(
                        name="MSME Business Incubator",
                        reason="MSME manufacturing support may fit an eligible medical startup.",
                        source_url="https://ytincubator.com/msme.php",
                    ),
                    ProgramRecommendation(
                        name="BIRAC-NBM MedTech Facility",
                        reason="Its medical technology incubation may support prototyping.",
                        source_url="https://ytincubator.com/Medtech.php",
                    ),
                ],
                source_urls=[
                    "https://ytincubator.com/sisfs.php",
                    "https://ytincubator.com/msme.php",
                    "https://ytincubator.com/Medtech.php",
                ],
            )

    agent = FounderAgent(
        make_settings(),
        extractor=extractor,
        recommender=FundingRecommender(),
        search_fn=fake_search,
        send_fn=lambda lead: "Lead email sent successfully.",
    )

    reply = agent.run_chat("funding-matches", message)

    assert len([call for call in searches if "funding programs eligibility" in call[0]]) == 1
    assert "Startup India Seed Fund Scheme" in reply
    assert "MSME Business Incubator" in reply
    assert "BIRAC-NBM MedTech Facility" in reply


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
    assert "Tell me about your idea" in reply
    assert "Would you like me to send your details" not in reply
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
