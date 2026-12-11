"""Interactive command-line client for the YTI founder-support agent."""

import logging
import re

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s %(name)s: %(message)s",
)

from dotenv import load_dotenv

load_dotenv()

from app.agent import FounderAgent
from app.config import get_settings

LOGGER = logging.getLogger(__name__)
_agent: FounderAgent | None = None


def run_chat(session_id: str, message: str) -> str:
    """Adapt the agent method to the CLI function interface."""
    global _agent
    if _agent is None:
        _agent = FounderAgent(get_settings())
    return _agent.run_chat(session_id, message)


def main() -> None:
    """Read founder messages until the user types `quit`."""
    while True:
        try:
            message = input("You: ")
        except EOFError:
            break
        message = re.sub(r"^\s*You:\s*", "", message, flags=re.IGNORECASE)
        if message.strip().lower() == "quit":
            break
        if not message.strip():
            continue

        try:
            reply = run_chat("cli-test", message)
            print(f"YTI: {reply}")
        except Exception as exc:
            error = str(exc).strip() or type(exc).__name__
            lower_error = error.lower()
            if "429" in lower_error or "rate limit" in lower_error or "quota" in lower_error:
                print("I'm getting a lot of requests right now, please try again in a minute.")
            else:
                LOGGER.error("CLI conversation turn failed: %s", error)
                print("Sorry, something went wrong. Please try again.")


if __name__ == "__main__":
    main()
