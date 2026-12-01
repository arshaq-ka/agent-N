"""Interactive command-line client for the YTI founder-support agent."""

from dotenv import load_dotenv

load_dotenv()

try:
    from app.agent import run_chat
except ImportError:
    from app.agent import FounderAgent
    from app.config import get_settings

    _agent: FounderAgent | None = None

    def run_chat(session_id: str, message: str) -> str:
        """Adapt the current agent method to the CLI function interface."""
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
        if message.strip().lower() == "quit":
            break
        if not message.strip():
            continue

        try:
            reply = run_chat("cli-test", message)
            print(f"YTI: {reply}")
        except Exception as exc:
            error = str(exc).strip() or type(exc).__name__
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
