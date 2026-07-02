"""Summarizer: condenses the evidence for one sub-question into grounded notes."""
from __future__ import annotations

from ..llm import LLM
from ..schemas import SubTask

SYSTEM = (
    "You summarise evidence into concise notes. Use only the passages provided. "
    "Attribute each fact to its document id in square brackets, e.g. [report.md]. "
    "Do not add information that is not in the passages."
)


class Summarizer:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def run(self, task: SubTask) -> str:
        if not task.evidence:
            return "No supporting evidence was found for this question."
        passages = "\n\n".join(
            f"[{p.doc_id}] {p.title}\n{p.text}" for p in task.evidence
        )
        prompt = (
            f"Sub-question: {task.question}\n\n"
            f"Evidence passages:\n{passages}\n\n"
            "Write 2-4 sentences of notes answering the sub-question, with "
            "bracketed document ids as citations."
        )
        return self.llm(SYSTEM, prompt).strip()
