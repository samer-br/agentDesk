"""FactChecker: the verifier agent.

Extracts the factual claims from a draft and checks each one against the evidence
that was actually retrieved. This is the loop that stops the pipeline from
shipping confident-but-unsupported text: unsupported claims are sent back to the
Writer for another pass.
"""
from __future__ import annotations

from ..llm import LLM
from ..schemas import Claim, SubTask
from ..util import extract_json

SYSTEM = (
    "You are a strict fact-checker. For each factual claim in the report, decide "
    "whether the evidence supports it. Judge only against the evidence given. "
    "Return only JSON."
)


class FactChecker:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def run(self, draft: str, tasks: list[SubTask]) -> list[Claim]:
        evidence = _evidence_block(tasks)
        prompt = (
            f"Evidence:\n{evidence}\n\n"
            f"Report:\n{draft}\n\n"
            "Extract each factual claim in the report and check it against the "
            "evidence. Return a JSON array of objects with keys: "
            '"claim", "supported" (true/false), "evidence_doc" (a document id or '
            'null), "reason" (one short sentence).'
        )
        raw = self.llm(SYSTEM, prompt)
        parsed = extract_json(raw, default=[])
        claims: list[Claim] = []
        for item in parsed:
            if not isinstance(item, dict) or "claim" not in item:
                continue
            claims.append(
                Claim(
                    text=str(item.get("claim", "")).strip(),
                    supported=bool(item.get("supported", False)),
                    evidence_doc=item.get("evidence_doc"),
                    reason=str(item.get("reason", "")).strip(),
                )
            )
        return claims


def _evidence_block(tasks: list[SubTask]) -> str:
    seen: dict[str, str] = {}
    for task in tasks:
        for p in task.evidence:
            seen.setdefault(p.doc_id, f"[{p.doc_id}] {p.title}\n{p.text}")
    return "\n\n".join(seen.values())
