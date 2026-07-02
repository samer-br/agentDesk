"""LLM access as a single callable.

Every agent depends on an ``LLM`` — a function ``(system, prompt) -> text`` —
rather than importing a provider directly. That keeps agents provider-agnostic
and makes them trivial to test: pass in a stub callable and no network is used.
"""
from __future__ import annotations

from typing import Callable

from .config import Config, load_config

LLM = Callable[[str, str], str]


def build_llm(config: Config | None = None) -> LLM:
    config = config or load_config()
    if config.provider == "anthropic":
        return _anthropic(config)
    if config.provider == "openai":
        return _openai(config)
    raise ValueError(f"Unknown LLM_PROVIDER: {config.provider}")


def _anthropic(config: Config) -> LLM:
    from anthropic import Anthropic

    client = Anthropic(api_key=config.anthropic_api_key)

    def call(system: str, prompt: str) -> str:
        message = client.messages.create(
            model=config.model,
            max_tokens=config.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in message.content if block.type == "text")

    return call


def _openai(config: Config) -> LLM:
    from openai import OpenAI

    client = OpenAI(api_key=config.openai_api_key)

    def call(system: str, prompt: str) -> str:
        resp = client.chat.completions.create(
            model=config.model,
            max_tokens=config.max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""

    return call
