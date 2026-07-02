"""End-to-end test of the agent loop with a stubbed LLM (no network).

The stub routes on the system prompt so each agent gets a plausible reply, and
the fact-checker fails one claim on its first pass so we can assert the revision
loop actually runs and then converges.
"""
from agentdesk.orchestrator import Orchestrator
from agentdesk.tools.corpus import Corpus

CORPUS = Corpus({
    "battery.md": "# Battery\nLithium-ion round-trip efficiency is about ninety percent "
                  "and cycle life is long.",
})


class StubLLM:
    def __init__(self) -> None:
        self.factcheck_calls = 0

    def __call__(self, system: str, prompt: str) -> str:
        s = system.lower()
        if "planner" in s:
            return '["What is lithium-ion efficiency and cycle life?"]'
        if "summarise" in s:
            return "Lithium-ion efficiency is about ninety percent [battery.md]."
        if "technical writer" in s:
            return "# Report\n\nEfficiency is about ninety percent [battery.md]."
        if "fact-checker" in s:
            self.factcheck_calls += 1
            if self.factcheck_calls == 1:
                return ('[{"claim": "Efficiency is ~90%", "supported": true, '
                        '"evidence_doc": "battery.md", "reason": "stated"}, '
                        '{"claim": "Batteries last forever", "supported": false, '
                        '"evidence_doc": null, "reason": "not in evidence"}]')
            return ('[{"claim": "Efficiency is ~90%", "supported": true, '
                    '"evidence_doc": "battery.md", "reason": "stated"}]')
        return ""


def test_pipeline_runs_and_revises_until_supported():
    report = Orchestrator(StubLLM(), CORPUS, top_k=2, max_revisions=2).run("battery efficiency")

    assert report.revisions == 1                 # one unsupported claim -> one revision
    assert report.supported_ratio == 1.0         # converged to all-supported
    assert len(report.subtasks) == 1
    assert report.subtasks[0].evidence            # researcher found evidence via BM25
    assert report.subtasks[0].notes               # summarizer produced notes
    assert "Report" in report.body


def test_logger_receives_transitions():
    seen = []
    Orchestrator(StubLLM(), CORPUS, logger=seen.append).run("battery efficiency")
    joined = " ".join(seen)
    assert "plan" in joined and "fact-check" in joined and "revise" in joined
