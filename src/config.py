from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    groq_model: str
    groq_timeout_seconds: float
    groq_max_retries: int
    embedding_model: str = "all-MiniLM-L6-v2"
    sample_size: int = 15000
    dataset_name: str = "CShorten/ML-ArXiv-Papers"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(ENV_FILE, override=False)
        retries = int(os.getenv("GROQ_MAX_RETRIES", "2"))
        timeout = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30"))
        if retries < 0:
            raise ValueError("GROQ_MAX_RETRIES must be zero or greater")
        if timeout <= 0:
            raise ValueError("GROQ_TIMEOUT_SECONDS must be greater than zero")
        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            groq_timeout_seconds=timeout,
            groq_max_retries=retries,
        )
