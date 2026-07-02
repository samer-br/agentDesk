"""Writer: drafts the report from the notes, and revises it after fact-checking."""
from __future__ import annotations

from ..llm import LLM
from ..schemas import Claim, SubTask

SYSTEM = (
    "You are a technical writer. Write a clear, well-structured report using only "
    "the notes provided. Keep every claim traceable to a cited document id. Do not "
    "introduce facts that are not in the notes."
)


class Writer:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def _notes_block(self, tasks: list[SubTask]) -> str:
        return "\n\n".join(f"## {t.question}\n{t.notes}" for t in tasks)

    def run(self, topic: str, tasks: list[SubTask]) -> str:
        prompt = (
            f"Topic: {topic}\n\n"
            f"Notes:\n{self._notes_block(tasks)}\n\n"
            "Write the report in markdown with a short intro and one section per "
            "sub-question. Keep the bracketed citations."
        )
        return self.llm(SYSTEM, prompt).strip()

    def revise(
        self, topic: str, tasks: list[SubTask], draft: str, unsupported: list[Claim]
    ) -> str:
        issues = "\n".join(f"- {c.text} ({c.reason})" for c in unsupported)
        prompt = (
            f"Topic: {topic}\n\n"
            f"Notes:\n{self._notes_block(tasks)}\n\n"
            f"Current draft:\n{draft}\n\n"
            "A fact-checker flagged these claims as unsupported by the notes:\n"
            f"{issues}\n\n"
            "Rewrite the report so every claim is supported by the notes. Remove or "
            "correct the flagged claims rather than inventing new sources."
        )
        return self.llm(SYSTEM, prompt).strip()
