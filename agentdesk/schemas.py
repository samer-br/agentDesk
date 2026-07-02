"""Core data structures passed between agents.

Kept as plain dataclasses so the whole pipeline state is easy to inspect,
serialise, and assert on in tests without pulling in a validation library.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Passage:
    doc_id: str
    title: str
    text: str
    score: float = 0.0


@dataclass
class SubTask:
    question: str
    evidence: list[Passage] = field(default_factory=list)
    notes: str = ""

    def cited_docs(self) -> list[str]:
        # Preserve order, drop duplicates.
        seen: dict[str, None] = {}
        for p in self.evidence:
            seen.setdefault(p.doc_id, None)
        return list(seen)


@dataclass
class Claim:
    text: str
    supported: bool
    evidence_doc: str | None = None
    reason: str = ""


@dataclass
class Report:
    topic: str
    body: str
    subtasks: list[SubTask] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    revisions: int = 0
    elapsed_s: float = 0.0

    @property
    def supported_ratio(self) -> float:
        if not self.claims:
            return 0.0
        return sum(c.supported for c in self.claims) / len(self.claims)
