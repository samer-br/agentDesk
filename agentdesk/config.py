"""Runtime configuration, read once from the environment / .env."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    provider: str
    anthropic_api_key: str
    openai_api_key: str
    model: str
    max_tokens: int
    corpus_dir: str
    top_k: int
    max_revisions: int


def load_config() -> Config:
    return Config(
        provider=os.getenv("LLM_PROVIDER", "anthropic"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        model=os.getenv("MODEL", "claude-sonnet-4-6"),
        max_tokens=int(os.getenv("MAX_TOKENS", "1500")),
        corpus_dir=os.getenv("CORPUS_DIR", "data/corpus"),
        top_k=int(os.getenv("TOP_K", "4")),
        max_revisions=int(os.getenv("MAX_REVISIONS", "2")),
    )
