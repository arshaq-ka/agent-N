import traceback

from dotenv import load_dotenv

load_dotenv()

from app.agent import FounderAgent
from app.config import get_settings

agent = FounderAgent(get_settings())

try:
    print(agent.run_chat("t1", "i have idea to build a startup"))
    print(agent.run_chat("t1", "a smart insulin pump, at prototype stage"))
except Exception:
    traceback.print_exc()
