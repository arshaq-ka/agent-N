"""Tests for LangGraph lead clarification, retrieval, and consent gating."""

import re
from typing import Any

from app.agent import (
    FounderAgent,
    LeadExtraction,
    ProgramRecommendation,
    RecommendationOutput,
    _classify_yti_topic,
    _constrain_funding_amounts,
    has_project_details,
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


def test_application_question_retrieves_and_later_recommends_with_sources() -> None:
    """Answer an in-scope application question before a project is described."""
    extractor = FakeExtractor(
        {
            "Prototype stage; I need clinical validation.": LeadExtraction(
                stage="Prototype",
                needs="Clinical validation",
                user_has_shared_project=True,
            ),
        }
    )
    searches: list[tuple[str, int]] = []
    agent = make_agent(extractor, search_calls=searches)

    information_reply = agent.run_chat(
        "founder-clarify",
        "I want to apply for incubator support.",
    )
    assert "What would you like to build" not in information_reply
    assert "Would you like me to send your details" not in information_reply
    assert searches and searches[0][1] == 6

    recommendation = agent.run_chat(
        "founder-clarify",
        "Prototype stage; I need clinical validation.",
    )

    assert "BIRAC ETA" in recommendation
    assert "Clinical Trial Facility" in recommendation
    assert "https://ytincubator.com/ETA.php" in recommendation
    assert "https://ytincubator.com/clinical-trial-facility.php" in recommendation
    assert "Would you like me to send your details" in recommendation
    assert len(searches) >= 2
    state = agent.get_session_state("founder-clarify")
    assert state["lead"]["stage"] == "prototype"
    assert state["lead"]["needs"].casefold() == "clinical validation"


def test_personalized_program_question_stays_in_scope_without_project_details() -> None:
    """An in-scope program question retrieves but does not start a lead flow."""
    searches: list[tuple[str, int]] = []
    agent = make_agent(FakeExtractor({}), search_calls=searches)

    reply = agent.run_chat(
        "founder-fit",
        "Which program is right for my startup?",
    )

    assert "What would you like to build" not in reply
    assert "Would you like me to send your details" not in reply
    assert searches


def test_general_facility_question_has_no_personal_recommendation_lines() -> None:
    """General facility questions retrieve without starting a lead flow."""
    searches: list[tuple[str, int]] = []
    agent = make_agent(FakeExtractor({}), search_calls=searches)

    reply = agent.run_chat(
        "general-facility",
        "What manufacturing facilities do you have?",
    )

    assert "Relevant programs:" not in reply
    assert "Relevant facilities:" not in reply
    assert "Would you like me to send your details" not in reply
    assert "₹" not in reply
    assert searches


def test_vague_project_messages_ask_one_question_without_retrieval() -> None:
    """Vague startup/idea statements must not trigger retrieval or recommendation."""
    searches: list[tuple[str, int]] = []

    class NoRecommendation:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            raise AssertionError("Vague messages must skip recommendation generation.")

    agent = FounderAgent(
        make_settings(),
        extractor=FakeExtractor({}),
        recommender=NoRecommendation(),
        search_fn=lambda query, k: searches.append((query, k)) or [],
    )
    vague_messages = (
        "i have idea to build a startup",
        "I want to start a startup",
        "I have an idea",
    )

    for index, message in enumerate(vague_messages):
        assert has_project_details([message]) is False
        reply = agent.run_chat(f"vague-{index}", message)
        assert reply.count("?") == 1
        assert "What would you like to build" in reply
        assert "₹" not in reply
        assert "Sources:" not in reply
        assert "send your details" not in reply.casefold()

    assert searches == []


def test_off_topic_questions_get_fixed_reply_without_retrieval(
    monkeypatch: Any,
) -> None:
    """Reject unrelated questions only after the classifier marks them unrelated."""
    searches: list[tuple[str, int]] = []

    class UnrelatedModel:
        def invoke(self, messages: list[Any]) -> str:
            return "NO"

    class NoRecommendation:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            raise AssertionError("Off-topic messages must skip recommendation generation.")

    monkeypatch.setattr("app.agent.get_llm", lambda: UnrelatedModel())
    agent = FounderAgent(
        make_settings(),
        extractor=FakeExtractor({}),
        recommender=NoRecommendation(),
        search_fn=lambda query, k: searches.append((query, k)) or [],
    )
    expected = (
        "I can only help with Yenepoya Technology Incubator's programs and "
        "facilities. If you have a startup idea, tell me what you want to build "
        "and how far along it is."
    )

    for index, message in enumerate(
        (
            "What is the capital of France?",
            "Tell me a joke",
            "Write me a poem",
        )
    ):
        reply = agent.run_chat(f"off-topic-{index}", message)
        assert reply == expected

    assert searches == []


def test_uncertain_or_failed_topic_check_fails_open(
    monkeypatch: Any,
) -> None:
    """Classifier uncertainty and provider errors must be treated as in scope."""

    class UnsureModel:
        def invoke(self, messages: list[Any]) -> str:
            return "UNSURE"

    class BrokenModel:
        def invoke(self, messages: list[Any]) -> str:
            raise RuntimeError("temporary classifier failure")

    monkeypatch.setattr("app.agent.get_llm", lambda: UnsureModel())
    assert _classify_yti_topic("Write about something") == (True, False)

    monkeypatch.setattr("app.agent.get_llm", lambda: BrokenModel())
    assert _classify_yti_topic("Write about something") == (True, False)


def test_named_program_and_yti_questions_retrieve_without_project_details() -> None:
    """Named-program and general YTI questions retrieve without project intake."""
    searches: list[str] = []
    program_pages = {
        "sisfs": (
            "https://ytincubator.com/sisfs.php",
            "Startup India Seed Fund Scheme offers up to ₹20 lakh to "
            "DPIIT-recognized Indian startups incorporated within two years.",
        ),
        "eta": (
            "https://ytincubator.com/ETA.php",
            "BIRAC ETA provides support for healthcare technology projects.",
        ),
        "siip": (
            "https://ytincubator.com/sparsh.php",
            "BIRAC SIIP supports healthcare innovation and technology development.",
        ),
        "msme": (
            "https://ytincubator.com/msme.php",
            "MSME Business Incubator supports eligible startup applications.",
        ),
        "medtech": (
            "https://ytincubator.com/Medtech.php",
            "The BIRAC-NBM MedTech Facility supports medtech development.",
        ),
        "general": (
            "https://ytincubator.com/about-us.php",
            "YTI provides incubator information, application guidance, location, "
            "and event announcements.",
        ),
    }

    def page_for_query(query: str) -> tuple[str, str]:
        lowered = query.casefold()
        if "sisfs" in lowered or "seed fund" in lowered:
            return program_pages["sisfs"]
        if "birac eta" in lowered:
            return program_pages["eta"]
        if "siip" in lowered or "sparsh" in lowered:
            return program_pages["siip"]
        if "msme" in lowered:
            return program_pages["msme"]
        if "medtech" in lowered or "nbm" in lowered:
            return program_pages["medtech"]
        return program_pages["general"]

    def fake_search(query: str, k: int) -> list[dict[str, str | float]]:
        searches.append(query)
        url, text = page_for_query(query)
        return [{"source_url": url, "text": text, "distance": 0.1}]

    class PageAwareRecommender:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            prompt = str(messages[-1].content)
            url, page_text = page_for_query(prompt)
            assert page_text in prompt
            if url == program_pages["sisfs"][0]:
                answer = program_pages["sisfs"][1]
            elif url == program_pages["eta"][0]:
                answer = program_pages["eta"][1]
            elif url == program_pages["siip"][0]:
                answer = program_pages["siip"][1]
            elif url == program_pages["msme"][0]:
                answer = program_pages["msme"][1]
            elif url == program_pages["medtech"][0]:
                answer = program_pages["medtech"][1]
            else:
                answer = "The retrieved YTI page provides information for your question."
            return RecommendationOutput(answer=answer, source_urls=[url])

    agent = FounderAgent(
        make_settings(),
        extractor=FakeExtractor({}),
        recommender=PageAwareRecommender(),
        search_fn=fake_search,
    )
    questions = (
        "How much will I definitely get from SISFS?",
        "What is BIRAC ETA?",
        "What is SIIP?",
        "Who can apply to the MSME incubator?",
        "What is MedTech?",
        "How do I apply?",
        "Where is YTI located?",
        "What events do you have?",
    )

    replies = [
        agent.run_chat(f"program-info-{index}", question)
        for index, question in enumerate(questions)
    ]

    for reply in replies:
        assert "I can only help with Yenepoya" not in reply
        assert "What would you like to build" not in reply
        assert "Would you like me to send your details" not in reply
    funding_reply = replies[0]
    assert "up to ₹20 lakh" in funding_reply
    assert "DPIIT-recognized" in funding_reply
    assert "Indian startups" in funding_reply
    assert "incorporated within two years" in funding_reply
    assert "up to" in funding_reply.casefold()
    assert "not guaranteed" in funding_reply.casefold()
    assert "Key conditions on the page:" in funding_reply
    assert "DPIIT recognition" in funding_reply
    assert "Check the page for the full list." in funding_reply
    assert "Eligibility and funding details are confirmed by the YTI team." in funding_reply
    assert "Sources: https://ytincubator.com/sisfs.php" in funding_reply
    assert "definitely" not in funding_reply.casefold()
    assert not re.search(r"\byou will get\b", funding_reply, re.IGNORECASE)
    assert not re.search(r"\byou are guaranteed\b", funding_reply, re.IGNORECASE)
    assert any("BIRAC ETA program eligibility details" in query for query in searches)
    assert any("BIRAC SIIP program eligibility details" in query for query in searches)
    assert any("MSME Business Incubator program eligibility details" in query for query in searches)
    assert any("BIRAC-NBM MedTech Facility program eligibility details" in query for query in searches)


def test_yti_location_question_retrieves_without_lead_offer() -> None:
    """YTI information questions remain in scope without project details."""
    searches: list[str] = []

    class LocationRecommender:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            prompt = str(messages[-1].content)
            assert "Yenepoya Technology Incubator is located in Mangalore." in prompt
            return RecommendationOutput(answer="YTI is located in Mangalore.")

    agent = FounderAgent(
        make_settings(),
        extractor=FakeExtractor({}),
        recommender=LocationRecommender(),
        search_fn=lambda query, k: searches.append(query)
        or [
            {
                "text": "Yenepoya Technology Incubator is located in Mangalore.",
                "source_url": "https://ytincubator.com/about-us.php",
                "distance": 0.1,
            }
        ],
    )
    reply = agent.run_chat("yti-location", "Where is YTI located?")

    assert "Mangalore" in reply
    assert "I can only help with Yenepoya" not in reply
    assert "Would you like me to send your details" not in reply
    assert searches


def test_inconclusive_project_signal_uses_one_yes_no_check(
    monkeypatch: Any,
) -> None:
    """Use one binary model check only when keyword matching is inconclusive."""
    calls: list[list[Any]] = []

    class YesNoModel:
        def invoke(self, messages: list[Any]) -> str:
            calls.append(messages)
            return "YES"

    monkeypatch.setattr("app.agent.get_llm", lambda: YesNoModel())

    assert has_project_details(["I want to solve a problem for rural elders."])
    assert len(calls) == 1


def test_funding_amount_requires_up_to_and_page_conditions() -> None:
    """Keep monetary claims only when requested and qualified by retrieved facts."""
    amount = (
        "Up to ₹5 lakh may be available for DPIIT-recognized Indian startups "
        "incorporated within two years."
    )
    page = (
        "Applicants must be DPIIT-recognized, be Indian startups, and be "
        "incorporated within two years."
    )

    assert "₹5 lakh" in _constrain_funding_amounts(
        amount,
        funding_requested=True,
        retrieved_text=page,
    )
    assert "₹5 lakh" not in _constrain_funding_amounts(
        amount,
        funding_requested=False,
        retrieved_text=page,
    )
    assert _constrain_funding_amounts(
        "Funding may be ₹5 lakh.",
        funding_requested=True,
        retrieved_text=page,
    ) == ""


def test_send_offer_requires_a_recommended_program_or_facility() -> None:
    """A project description alone does not make the lead-email flow available."""
    message = "I have a wearable ECG idea."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A wearable ECG device.",
                user_has_shared_project=True,
            )
        }
    )
    agent = FounderAgent(
        make_settings(),
        extractor=extractor,
        recommender=FakeRecommender(),
        search_fn=lambda query, k: [],
    )

    reply = agent.run_chat("no-recommendation", message)

    assert "Would you like me to send your details" not in reply
    assert agent.get_session_state("no-recommendation")["awaiting_confirmation"] is False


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


def test_insulin_pump_uses_electronics_and_pcb_facility_hints() -> None:
    """Recommend supported electronics facilities even if the model omits them."""
    message = "a smart insulin pump, at prototype stage"
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A smart insulin pump.",
                stage="prototype",
                user_has_shared_project=True,
            )
        }
    )
    agent = make_agent(extractor)

    reply = agent.run_chat("insulin-pump", message)
    state = agent.get_session_state("insulin-pump")

    assert "Electronics Workbench" in reply
    assert "PCB Manufacturing and Assembly" in reply
    assert "https://ytincubator.com/electronics-workbench.php" in reply
    assert "https://ytincubator.com/pcb-manufacturing-assembly.php" in reply
    assert state["recommended_facilities"][:2] == [
        "Electronics Workbench",
        "PCB Manufacturing and Assembly",
    ]


def test_facility_hints_are_prioritized_and_capped_at_four() -> None:
    """Keep hinted facilities first and never emit more than four supported names."""
    message = (
        "I have a wearable smart pump with a mechanical enclosure, sterile testing, "
        "and a tissue product."
    )
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary=message,
                user_has_shared_project=True,
            )
        }
    )
    facility_pages = [
        ("Electronics Workbench", "electronics-workbench.php"),
        ("PCB Manufacturing and Assembly", "pcb-manufacturing-assembly.php"),
        ("Software Integration", "software-integration.php"),
        ("Additive Manufacturing", "additive-manufacturing-facilities.php"),
        ("Subtractive Manufacturing", "subtractive-manufacturing.php"),
        ("Plastic Injection Moulding", "plastic-injection-moulding.php"),
    ]

    def fake_search(query: str, k: int) -> list[dict[str, str | float]]:
        return [
            {
                "text": name,
                "source_url": f"https://ytincubator.com/{page}",
                "distance": index / 10,
            }
            for index, (name, page) in enumerate(facility_pages[:k])
        ]

    class NoModelFacilities:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            return RecommendationOutput(answer="These facilities may support the project.")

    agent = FounderAgent(
        make_settings(),
        extractor=extractor,
        recommender=NoModelFacilities(),
        search_fn=fake_search,
    )

    reply = agent.run_chat("facility-cap", message)
    state = agent.get_session_state("facility-cap")
    facilities = state["recommended_facilities"]

    assert facilities == [
        "Electronics Workbench",
        "PCB Manufacturing and Assembly",
        "Software Integration",
        "Additive Manufacturing",
    ]
    assert len(facilities) <= 4
    for _, page in facility_pages[:4]:
        assert f"https://ytincubator.com/{page}" in reply


def test_garbled_facility_name_is_not_output() -> None:
    """Drop unrecognized facility labels instead of echoing scraped text."""
    message = "I have a wearable ECG idea."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A wearable ECG device.",
                user_has_shared_project=True,
            )
        }
    )

    class GarbledFacilityRecommender:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            return RecommendationOutput(
                answer="Testing Product Testing may be useful for the idea.",
                recommended_facilities=["Testing Product Testing"],
            )

    agent = make_agent(
        extractor,
        recommender=GarbledFacilityRecommender(),
    )

    reply = agent.run_chat("garbled-facility", message)

    assert "Testing Product Testing" not in reply
    assert (
        "Relevant facilities: Electronics Workbench, PCB Manufacturing and Assembly, "
        "Software Integration."
    ) in reply
    assert "Would you like me to send your details" in reply


def test_program_intro_is_added_when_answer_is_filtered_out() -> None:
    """Keep the supported program intro when sanitization removes the answer."""
    message = "I have a wearable ECG idea."
    extractor = FakeExtractor(
        {
            message: LeadExtraction(
                startup_summary="A wearable ECG device.",
                user_has_shared_project=True,
            )
        }
    )

    class EmptyAnswerRecommender:
        def invoke(self, messages: list[Any]) -> RecommendationOutput:
            return RecommendationOutput(
                answer="Testing Product Testing is relevant.",
                recommended_facilities=["Testing Product Testing"],
                recommended_programs=["BIRAC ETA"],
                program_recommendations=[
                    ProgramRecommendation(
                        name="BIRAC ETA",
                        reason="Its prototyping support may help healthcare ventures.",
                        source_url="https://ytincubator.com/ETA.php",
                    )
                ],
            )

    agent = make_agent(
        extractor,
        recommender=EmptyAnswerRecommender(),
    )

    reply = agent.run_chat("filtered-answer", message)

    assert "Possible supported options may include BIRAC ETA." in reply
    assert "Relevant programs:" in reply
    assert "Testing Product Testing" not in reply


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
    assert "What would you like to build" in reply
    assert "Would you like me to send your details" not in reply
    assert agent.get_session_state("founder-no-consent")["confirmed"] is False


def test_session_checkpointer_keeps_lead_fields_isolated() -> None:
    """Persist extracted lead data per thread without mixing sessions."""
    extractor = FakeExtractor(
        {
            "My name is Ada. I am building a medical device.": LeadExtraction(
                name="Ada"
            ),
            "My name is Bao. I am building a diagnostic app.": LeadExtraction(
                name="Bao"
            ),
        }
    )
    agent = make_agent(extractor)

    agent.run_chat("session-a", "My name is Ada. I am building a medical device.")
    agent.run_chat("session-b", "My name is Bao. I am building a diagnostic app.")

    assert agent.get_session_state("session-a")["lead"]["name"] == "Ada"
    assert agent.get_session_state("session-b")["lead"]["name"] == "Bao"
