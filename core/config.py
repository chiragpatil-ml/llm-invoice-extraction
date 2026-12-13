"""Settings from .env / environment, and the one OpenAI client we use."""

import logging
import os
import textwrap
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # real environment variables win over .env values

OUT_DIR = Path("out")
FAILURE_LOG = Path("logs/failed_extractions.jsonl")
MAX_INPUT_CHARS = 20_000
LOG_WIDTH = 96


@dataclass(frozen=True)
class Settings:
    """All tunable settings in one place."""

    model: str
    timeout_s: float
    max_retries: int
    max_output_tokens: int


def load_settings() -> Settings:
    """Read settings from the environment, with safe defaults."""
    return Settings(
        model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
        timeout_s=float(os.getenv("OPENAI_TIMEOUT_S", "60")),
        max_retries=int(os.getenv("OPENAI_MAX_RETRIES", "2")),
        max_output_tokens=int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "4000")),
    )


SETTINGS = load_settings()


def make_client() -> OpenAI:
    """One client: our timeout, and SDK retries with backoff."""
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is missing: copy .env.example "
                         "to .env and add your key")
    return OpenAI(
        timeout=SETTINGS.timeout_s,
        max_retries=SETTINGS.max_retries,
    )


class WrappingFormatter(logging.Formatter):
    """Wrap long log lines at word boundaries (fits a 100-col screen)."""

    def format(self, record: logging.LogRecord) -> str:
        line = super().format(record)
        if len(line) <= LOG_WIDTH:
            return line
        return textwrap.fill(line, LOG_WIDTH, subsequent_indent=" " * 22,
                             break_long_words=False,
                             break_on_hyphens=False)


def setup_logging() -> None:
    """Short log lines: they are the story of a run."""
    handler = logging.StreamHandler()
    handler.setFormatter(
        WrappingFormatter("%(levelname)-7s %(name)-13s %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    for noisy in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
