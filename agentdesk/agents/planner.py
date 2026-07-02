"""Planner: turns a broad topic into a handful of focused sub-questions."""
from __future__ import annotations

from ..llm import LLM
from ..util import extract_json

SYSTEM = (
    "You are a research planner. Given a topic, produce a small set of focused, "
    "non-overlapping sub-questions that together cover it. Return only JSON."
)


class Planner:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def run(self, topic: str, max_questions: int = 5) -> list[str]:
        prompt = (
            f"Topic: {topic}\n\n"
            f"Return a JSON array of at most {max_questions} sub-questions, "
            f'e.g. ["...", "..."]. Each should be answerable from source documents.'
        )
        raw = self.llm(SYSTEM, prompt)
        questions = extract_json(raw, default=[topic])
        cleaned = [q.strip() for q in questions if isinstance(q, str) and q.strip()]
        return cleaned[:max_questions] or [topic]
