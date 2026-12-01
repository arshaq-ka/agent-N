"""Memory-backed LangGraph conversation for YTI founders."""

from collections.abc import Callable
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, EmailStr, Field, TypeAdapter, ValidationError

from app import knowledge
from app.config import Settings
from app.llm import get_llm
from app.tools import Lead, send_lead_email


class LeadFields(TypedDict, total=False):
    """Fields collected so far; a complete Lead is not required yet."""

    name: str
    email: str
    startup_summary: str
    stage: str
    needs: str
    recommended_programs: list[str]
    recommended_facilities: list[str]


class AgentState(TypedDict):
    """Persistent graph state for one founder conversation."""

    messages: Annotated[list[AnyMessage], add_messages]
    lead: LeadFields
    retrieved_chunks: list[dict[str, Any]]
    confirmed: bool
    lead_requested: bool
    awaiting_confirmation: bool
    declined: bool
    email_sent: bool
    email_result: str | None


class LeadExtraction(BaseModel):
    """Lead details explicitly present in the latest founder message."""

    name: str | None = None
    email: str | None = None
    startup_summary: str | None = None
    stage: str | None = None
    needs: str | None = None
    lead_requested: bool = False


class RecommendationOutput(BaseModel):
    """Grounded recommendation content and relevant incubator options."""

    answer: str
    recommended_programs: list[str] = Field(default_factory=list)
    recommended_facilities: list[str] = Field(default_factory=list)


SearchFunction = Callable[[str, int], list[dict[str, str | float]]]
SendLeadFunction = Callable[[Lead], str]

_YES_PATTERN = re.compile(
    r"^\s*(?:yes|yeah|yep|sure|okay|ok|confirm|confirmed|go ahead|please do|"
    r"send it|email it|send my details|email my details|do that|i agree|i consent|"
    r"you have my permission|i authorize it|that is fine|that's fine)"
    r"(?:[\s,]+(?:please|i agree|i confirm|i consent|send it|email it|go ahead|"
    r"thank you|thanks))*[!.]*$",
    re.IGNORECASE,
)
_NO_PATTERN = re.compile(
    r"^\s*(?:(?:no|nope|not now|cancel|stop)(?:[\s,!.].*)?|"
    r"(?:do not|don't)\s+send\b.*)$",
    re.IGNORECASE,
)
_DIRECT_SEND_PATTERN = re.compile(
    r"\b(?:send|email|share|forward)\b.{0,50}\bmy\s+"
    r"(?:details|information|info|application|contact details)\b",
    re.IGNORECASE,
)
_PERSONAL_FIT_PATTERN = re.compile(
    r"\b(?:recommend(?:ation)?|best fit|right fit|right program|"
    r"right for (?:my startup|me|us)|best program for (?:my startup|me|us)|suitable|"
    r"which (?:program|scheme|facility) (?:should|would) (?:i|we|my startup|our startup))\b",
    re.IGNORECASE,
)
_EMAIL_ADAPTER = TypeAdapter(EmailStr)

_UNDERSTAND_PROMPT = (
    "Extract lead details only when explicitly stated in the latest user message. "
    "Do not infer or copy details from prior conversation. Mark lead_requested true "
    "only when the user asks to apply, contact the incubator, share their details, "
    "or requests a personalized program/facility recommendation for their startup."
)
_RECOMMEND_PROMPT = (
    "You are the founder-support assistant for Yenepoya Technology Incubator. "
    "Answer the founder's latest question using only the supplied retrieved website "
    "chunks. Do not use prior assistant messages as evidence. Do not guess or infer "
    "funding amounts, eligibility, or facts missing from the chunks. If the context "
    "does not cover the question, use the contact fallback exactly. Name only likely-fit "
    "programs and facilities supported by the chunks, and cite their source URLs. "
    "Do not invent founder details."
)


class FounderAgent:
    """Run clarification, grounded recommendations, and consent-gated delivery."""

    def __init__(
        self,
        settings: Settings,
        *,
        extractor: Any | None = None,
        recommender: Any | None = None,
        search_fn: SearchFunction | None = None,
        send_fn: SendLeadFunction | None = None,
        checkpointer: Any | None = None,
    ):
        self._extractor = extractor
        self._recommender = recommender
        if self._extractor is None or self._recommender is None:
            model = get_llm()
            if self._extractor is None:
                self._extractor = model.with_structured_output(LeadExtraction)
            if self._recommender is None:
                self._recommender = model.with_structured_output(
                    RecommendationOutput
                )
        self._search = search_fn or knowledge.search
        self._send_lead = send_fn or send_lead_email
        self._contact_email = str(settings.yti_contact_email)

        graph = StateGraph(AgentState)
        graph.add_node("understand", self._understand)
        graph.add_node("clarify", self._clarify)
        graph.add_node("recommend", self._recommend)
        graph.add_node("confirm_send", self._confirm_send)
        graph.add_edge(START, "understand")
        graph.add_conditional_edges(
            "understand",
            self._route_after_understand,
            {"clarify": "clarify", "recommend": "recommend"},
        )
        graph.add_edge("clarify", END)
        graph.add_conditional_edges(
            "recommend",
            self._route_after_recommend,
            {"confirm_send": "confirm_send", "end": END},
        )
        graph.add_edge("confirm_send", END)
        self._graph = graph.compile(checkpointer=checkpointer or MemorySaver())

    @staticmethod
    def _latest_user_message(messages: list[AnyMessage]) -> str:
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                if isinstance(message.content, str):
                    return message.content
                return str(message.content)
        return ""

    @staticmethod
    def _email_is_valid(value: Any) -> bool:
        if not isinstance(value, str) or not value.strip():
            return False
        try:
            _EMAIL_ADAPTER.validate_python(value)
        except ValidationError:
            return False
        return True

    @classmethod
    def _missing_required_fields(cls, lead: LeadFields) -> list[str]:
        missing: list[str] = []
        if not lead.get("name", "").strip():
            missing.append("name")
        if not cls._email_is_valid(lead.get("email")):
            missing.append("email")
        if not lead.get("startup_summary", "").strip():
            missing.append("startup_summary")
        return missing

    @staticmethod
    def _clear_yes(message: str) -> bool:
        return bool(_YES_PATTERN.fullmatch(message.strip()))

    @staticmethod
    def _clear_no(message: str) -> bool:
        return bool(_NO_PATTERN.fullmatch(message.strip()))

    @staticmethod
    def _direct_send_request(message: str) -> bool:
        return bool(_DIRECT_SEND_PATTERN.search(message))

    @staticmethod
    def _asks_personal_fit(message: str) -> bool:
        return bool(_PERSONAL_FIT_PATTERN.search(message))

    def _understand(self, state: AgentState) -> dict[str, Any]:
        """Extract only the latest message's lead fields and consent."""
        message = self._latest_user_message(state.get("messages", []))
        extracted = self._extractor.invoke(
            [
                SystemMessage(content=_UNDERSTAND_PROMPT),
                HumanMessage(content=message),
            ]
        )
        if not isinstance(extracted, LeadExtraction):
            extracted = LeadExtraction.model_validate(extracted)

        lead = dict(state.get("lead", {}))
        for field in ("name", "email", "startup_summary", "stage", "needs"):
            value = getattr(extracted, field)
            if isinstance(value, str) and value.strip():
                lead[field] = value.strip()

        previous_confirmed = state.get("confirmed", False)
        awaiting_confirmation = state.get("awaiting_confirmation", False)
        declined = state.get("declined", False)
        confirmed = previous_confirmed
        clear_yes = self._clear_yes(message)
        clear_no = self._clear_no(message)
        direct_request = self._direct_send_request(message)

        if clear_no:
            confirmed = False
            declined = True
        elif direct_request or (awaiting_confirmation and clear_yes):
            confirmed = True
            declined = False

        lead_requested = (
            state.get("lead_requested", False)
            or extracted.lead_requested
            or direct_request
            or self._asks_personal_fit(message)
            or (awaiting_confirmation and clear_yes)
        )
        return {
            "lead": lead,
            "confirmed": confirmed,
            "lead_requested": lead_requested,
            "awaiting_confirmation": False,
            "declined": declined,
            "email_sent": state.get("email_sent", False),
            "email_result": None,
        }

    def _route_after_understand(self, state: AgentState) -> str:
        """Choose clarification for incomplete consent/intake, else retrieval."""
        if state.get("email_sent"):
            return "recommend"
        lead = state.get("lead", {})
        if state.get("confirmed") and self._missing_required_fields(lead):
            return "clarify"
        if state.get("lead_requested") and (
            not lead.get("stage", "").strip() or not lead.get("needs", "").strip()
        ):
            return "clarify"
        return "recommend"

    def _clarify(self, state: AgentState) -> dict[str, Any]:
        """Ask one concise question for the next missing lead detail."""
        lead = state.get("lead", {})
        if state.get("confirmed"):
            missing = self._missing_required_fields(lead)
            questions = {
                "name": "What name should I include for the YTI team?",
                "email": "What valid email address can the YTI team use to contact you?",
                "startup_summary": "What is your startup's core idea or product?",
            }
            if missing:
                question = questions[missing[0]]
            else:
                question = "What stage is your startup at, and what are its main needs?"
        else:
            stage_missing = not lead.get("stage", "").strip()
            needs_missing = not lead.get("needs", "").strip()
            if stage_missing and needs_missing:
                question = "What stage is your startup at, and what are its main needs?"
            elif stage_missing:
                question = "What stage is your startup at?"
            else:
                question = "What are your startup's main needs?"

        return {
            "messages": [AIMessage(content=question)],
            "retrieved_chunks": [],
        }

    def _recommend(self, state: AgentState) -> dict[str, Any]:
        """Retrieve relevant pages and generate a cited, grounded answer."""
        messages = state.get("messages", [])
        latest_message = self._latest_user_message(messages)
        lead = dict(state.get("lead", {}))
        search_query = " ".join(
            value
            for value in (
                latest_message,
                lead.get("startup_summary", ""),
                lead.get("stage", ""),
                lead.get("needs", ""),
            )
            if value
        )
        chunks = self._search(search_query, 4)
        chunk_text = "\n\n".join(
            f"Source URL: {chunk.get('source_url', '')}\n"
            f"Content: {chunk.get('text', '')}"
            for chunk in chunks
        )
        if chunks:
            prior_messages = "\n".join(
                f"{'Founder' if isinstance(message, HumanMessage) else 'Assistant'}: "
                f"{message.content}"
                for message in messages[:-1][-8:]
            )
            output = self._recommender.invoke(
                [
                    SystemMessage(
                        content=(
                            f"{_RECOMMEND_PROMPT} If unsupported, say exactly: "
                            f"please contact the team at {self._contact_email}."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Retrieved website chunks:\n{chunk_text}\n\n"
                            f"Earlier conversation:\n{prior_messages or '(none)'}\n\n"
                            f"Latest founder question:\n{latest_message}"
                        )
                    ),
                ]
            )
            if not isinstance(output, RecommendationOutput):
                output = RecommendationOutput.model_validate(output)
            answer = output.answer.strip()
            programs = self._supported_items(
                output.recommended_programs, chunk_text
            )
            facilities = self._supported_items(
                output.recommended_facilities, chunk_text
            )
        else:
            answer = f"please contact the team at {self._contact_email}"
            programs = []
            facilities = []

        lines = [answer] if answer else []
        if programs:
            lines.append(f"Likely-fit programs: {', '.join(programs)}.")
        if facilities:
            lines.append(f"Relevant facilities: {', '.join(facilities)}.")
        source_urls = list(
            dict.fromkeys(
                str(chunk.get("source_url", ""))
                for chunk in chunks
                if chunk.get("source_url")
            )
        )
        if source_urls:
            lines.append(f"Sources: {', '.join(source_urls)}")

        if state.get("email_sent"):
            lines.append(
                "Your details have already been sent; I will not send them again."
            )
            awaiting_confirmation = False
        elif state.get("confirmed"):
            lines.append("You already confirmed; I will send your details now.")
            awaiting_confirmation = False
        elif state.get("declined"):
            lines.append("Understood; I will not send your details.")
            awaiting_confirmation = False
        else:
            lines.append("Would you like me to send your details to the YTI team?")
            awaiting_confirmation = True

        lead["recommended_programs"] = programs
        lead["recommended_facilities"] = facilities
        return {
            "lead": lead,
            "retrieved_chunks": chunks,
            "awaiting_confirmation": awaiting_confirmation,
            "messages": [AIMessage(content="\n\n".join(lines))],
        }

    @staticmethod
    def _supported_items(items: list[str], context: str) -> list[str]:
        """Keep recommended names only when the retrieved text contains them."""
        context_lower = context.casefold()
        return list(
            dict.fromkeys(
                item.strip()
                for item in items
                if item.strip() and item.strip().casefold() in context_lower
            )
        )

    def _route_after_recommend(self, state: AgentState) -> str:
        """Send only when consent and all mandatory lead fields are present."""
        if (
            state.get("confirmed")
            and not state.get("email_sent")
            and not self._missing_required_fields(
                state.get("lead", {})
            )
        ):
            return "confirm_send"
        return "end"

    def _confirm_send(self, state: AgentState) -> dict[str, Any]:
        """Send only after clear consent and collection of required details."""
        lead_fields = state.get("lead", {})
        if (
            not state.get("confirmed")
            or state.get("email_sent")
            or self._missing_required_fields(lead_fields)
        ):
            return {
                "confirmed": False,
                "messages": [
                    AIMessage(
                        content=(
                            "I still need your name, a valid email, and startup "
                            "summary before I can send anything."
                        )
                    )
                ],
            }

        try:
            lead = Lead.model_validate(lead_fields)
        except ValidationError:
            return {
                "confirmed": False,
                "messages": [
                    AIMessage(
                        content=(
                            "I still need your name, a valid email, and startup "
                            "summary before I can send anything."
                        )
                    )
                ],
            }
        result = self._send_lead(lead)
        completed = result == "Lead email sent successfully." or result.startswith(
            "DRY_RUN:"
        )
        return {
            "confirmed": False,
            "awaiting_confirmation": not completed,
            "email_sent": completed,
            "email_result": result,
            "messages": [AIMessage(content=result)],
        }

    def get_session_state(self, session_id: str) -> dict[str, Any]:
        """Return the current persisted state for a conversation thread."""
        snapshot = self._graph.get_state(
            {"configurable": {"thread_id": session_id}}
        )
        return dict(snapshot.values)

    def run_chat(self, session_id: str, message: str) -> str:
        """Run one user turn against the memory-backed graph."""
        if not session_id.strip():
            raise ValueError("session_id must not be blank.")
        if not message.strip():
            raise ValueError("message must not be blank.")

        result = self._graph.invoke(
            {"messages": [HumanMessage(content=message)]},
            config={"configurable": {"thread_id": session_id}},
        )
        final_message = result["messages"][-1]
        content = final_message.content
        return content if isinstance(content, str) else str(content)
