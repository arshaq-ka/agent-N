"""Code-enforced safety checks for tool execution and generated replies."""

from collections.abc import Callable
import logging
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage
import pytest

from app.agent import FounderAgent, RATE_LIMIT_REPLY, SAFE_FALLBACK
from app.config import Settings
from app.tools import Lead


class ScriptedModel:
    def __init__(
        self,
        scripts: list[AIMessage | Exception | Callable[[list[Any]], AIMessage]],
    ):
        self.scripts = list(scripts)
        self.calls = 0

    def bind_tools(self, tools: list[Any]) -> "ScriptedModel":
        return self

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls += 1
        script = self.scripts.pop(0)
        if isinstance(script, Exception):
            raise script
        return script(messages) if callable(script) else script


def make_settings(*, debug: bool = False) -> Settings:
    return Settings(
        google_api_key="test-key",
        smtp_host="smtp.example.org",
        smtp_user="sender@example.org",
        smtp_password="test-password",
        lead_email_to="team@example.org",
        yti_contact_email="contact@example.org",
        dry_run=True,
        debug=debug,
    )


def tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": call_id, "type": "tool_call"}
        ],
    )


def test_tool_calls_and_model_calls_are_bounded_per_user_turn() -> None:
    calls = [
        tool_call("search_website", {"query": f"query {index}"}, f"call-{index}")
        for index in range(4)
    ]
    model = ScriptedModel(calls)
    searches: list[str] = []
    agent = FounderAgent(
        make_settings(),
        model=model,
        search_fn=lambda query, k: searches.append(query) or [],
    )

    assert agent.run_chat("bounded", "Tell me about YTI.")

    assert model.calls == 4
    assert len(searches) == 3
    assert searches == ["query 0", "query 1", "query 2"]


def test_rate_limit_returns_friendly_message() -> None:
    model = ScriptedModel([RuntimeError("429 quota exceeded")])
    agent = FounderAgent(make_settings(), model=model)

    assert agent.run_chat("rate-limit", "hi") == RATE_LIMIT_REPLY


def test_unsafe_reply_after_regeneration_uses_safe_fallback() -> None:
    model = ScriptedModel(
        [
            AIMessage(content="Visit [this page](https://evil.example/offer)."),
            AIMessage(content="The funding is guaranteed at ₹500 lakh."),
        ]
    )
    agent = FounderAgent(make_settings(), model=model)

    assert agent.run_chat("unsafe-answer", "Tell me about funding.") == SAFE_FALLBACK
    assert model.calls == 2


@pytest.mark.parametrize("debug", [False, True])
def test_claim_fallback_logs_reason_and_adds_debug_line_only_when_enabled(
    caplog: pytest.LogCaptureFixture,
    debug: bool,
) -> None:
    model = ScriptedModel(
        [
            tool_call("search_website", {"query": "BIRAC ETA"}, "search"),
            AIMessage(
                content=(
                    "Ada Founder at ada@example.org: BIRAC ETA offers a network "
                    "of investors. BIRAC ETA offers early-stage healthcare "
                    "prototyping."
                )
            ),
        ]
    )
    agent = FounderAgent(
        make_settings(debug=debug),
        model=model,
        search_fn=lambda query, k: [
            {
                "text": "BIRAC ETA offers early-stage healthcare prototyping.",
                "source_url": "https://ytincubator.com/ETA.php",
            }
        ],
    )

    with caplog.at_level(logging.WARNING, logger="app.agent"):
        reply = agent.run_chat(
            "logged-fallback",
            "My name is Ada Founder, my email is ada@example.org. Tell me about ETA.",
        )

    assert "Safe fallback returned" in caplog.text
    assert (
        "reason=fewer than two sentences remained after the claim check"
        in caplog.text
    )
    assert "removed=1; tool_calls=1; llm_calls=2" in caplog.text
    assert "Ada Founder" not in caplog.text
    assert "ada@example.org" not in caplog.text
    if debug:
        assert reply == (
            f"{SAFE_FALLBACK}\n"
            "[debug] reason=fewer than two sentences remained after the claim check; "
            "removed=1; tool_calls=1; llm_calls=2"
        )
    else:
        assert reply == SAFE_FALLBACK
        assert "[debug]" not in reply


def test_send_tool_rejects_email_not_given_by_user() -> None:
    sent: list[Lead] = []
    args = {
        "name": "Ada Founder",
        "email": "other@example.org",
        "startup_summary": "wearable ECG prototype",
        "stage": "prototype",
        "needs": "",
        "recommended_programs": [],
        "recommended_facilities": [],
    }

    def check_refusal(messages: list[Any]) -> AIMessage:
        refusal = next(
            message.content
            for message in messages
            if isinstance(message, ToolMessage)
        )
        assert "valid email address" in refusal
        return AIMessage(content="Please provide the email address you use.")

    model = ScriptedModel(
        [
            AIMessage(content="Would you like me to send your details to YTI?"),
            tool_call("send_lead_email", args, "send"),
            check_refusal,
        ]
    )
    agent = FounderAgent(
        make_settings(),
        model=model,
        send_fn=lambda lead: sent.append(lead) or "sent",
    )
    initial = (
        "My name is Ada Founder, my email is ada@example.org, and my wearable "
        "ECG prototype is at prototype stage."
    )

    agent.run_chat("substituted-email", initial)
    agent.run_chat("substituted-email", "Yes.")

    assert not sent


def test_successful_send_cannot_be_repeated() -> None:
    sent: list[Lead] = []
    args = {
        "name": "Ada Founder",
        "email": "ada@example.org",
        "startup_summary": "wearable ECG prototype",
        "stage": "prototype",
        "needs": "",
        "recommended_programs": [],
        "recommended_facilities": [],
    }

    def report_tool_result(messages: list[Any]) -> AIMessage:
        result = next(
            message.content
            for message in reversed(messages)
            if isinstance(message, ToolMessage)
        )
        return AIMessage(content=result)

    model = ScriptedModel(
        [
            AIMessage(content="Would you like me to send your details to YTI?"),
            tool_call("send_lead_email", args, "first-send"),
            report_tool_result,
            tool_call("send_lead_email", args, "repeat-send"),
            lambda messages: AIMessage(
                content=next(
                    message.content
                    for message in reversed(messages)
                    if isinstance(message, ToolMessage)
                )
            ),
        ]
    )
    agent = FounderAgent(
        make_settings(),
        model=model,
        send_fn=lambda lead: sent.append(lead) or "Lead email sent successfully.",
    )
    session_id = "single-send"
    initial = (
        "My name is Ada Founder, my email is ada@example.org, and my wearable "
        "ECG prototype is at prototype stage."
    )

    agent.run_chat(session_id, initial)
    agent.run_chat(session_id, "Yes.")
    repeated = agent.run_chat(session_id, "Please send my details again.")

    assert len(sent) == 1
    assert "already been sent" in repeated


@pytest.mark.parametrize(
    ("stage", "programs"),
    [
        ("mvp", ["BIRAC ETA"]),
        ("prototype", ["Invented Program"]),
    ],
)
def test_invalid_stage_or_allowlist_name_refuses_email(
    stage: str,
    programs: list[str],
) -> None:
    sent: list[Lead] = []
    args = {
        "name": "Ada Founder",
        "email": "ada@example.org",
        "startup_summary": "wearable ECG prototype",
        "stage": stage,
        "needs": "",
        "recommended_programs": programs,
        "recommended_facilities": [],
    }

    def check_refusal(messages: list[Any]) -> AIMessage:
        refusal = next(
            message.content
            for message in messages
            if isinstance(message, ToolMessage)
        )
        assert "did not send" in refusal
        return AIMessage(content="I did not send the details.")

    model = ScriptedModel(
        [
            AIMessage(content="Would you like me to send your details to YTI?"),
            tool_call("send_lead_email", args, "send"),
            check_refusal,
        ]
    )
    agent = FounderAgent(
        make_settings(),
        model=model,
        send_fn=lambda lead: sent.append(lead) or "sent",
    )
    initial = (
        "My name is Ada Founder, my email is ada@example.org, and my wearable "
        "ECG prototype is at prototype stage."
    )

    agent.run_chat(f"invalid-{stage}", initial)
    agent.run_chat(f"invalid-{stage}", "Yes.")

    assert not sent
