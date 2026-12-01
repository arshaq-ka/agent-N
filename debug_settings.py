from dotenv import load_dotenv

load_dotenv()

from pydantic import ValidationError
from app.config import Settings

try:
    Settings()
    print("settings ok")
except ValidationError as e:
    for err in e.errors():
        print(err["loc"], err["type"], err["msg"])
