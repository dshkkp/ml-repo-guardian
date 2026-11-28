
import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

@dataclass(frozen=True)
class Settings:
    github_repo: str
    github_token: str = field(repr=False)
    openrouter_api_key: str = field(repr=False)
    task_budget: float = 0.25
    daily_budget: float = 4.50


def load_settings():
    load_dotenv(ROOT / ".env")
    required = ["GITHUB_REPO", "GITHUB_TOKEN", "OPENROUTER_API_KEY"]
    missing = [name for name in required if not os.getenv(name)]

    if missing:
        raise ValueError(f"Не заполнены переменные .env: {', '.join(missing)}")
    return Settings(github_repo=os.environ["GITHUB_REPO"], github_token=os.environ["GITHUB_TOKEN"], openrouter_api_key=os.environ["OPENROUTER_API_KEY"])
