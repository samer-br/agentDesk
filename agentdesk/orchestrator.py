"""The agent loop.

Runs the pipeline as an explicit state machine:

    plan -> research -> summarize -> write -> fact-check
                                       ^            |
                                       |            v
                                       +--- revise (while unsupported claims
                                            remain and revisions are left)

Modelling it explicitly (rather than a linear script) keeps the revision loop
and its exit conditions in one place, and makes each transition easy to log.
"""
from __future__ import annotations

import time
from typing import Callable

from .agents import FactChecker, Planner, Researcher, Summarizer, Writer
from .llm import LLM
from .schemas import Report
from .tools.corpus import Corpus

Logger = Callable[[str], None]


class Orchestrator:
    def __init__(
        self,
        llm: LLM,
        corpus: Corpus,
        top_k: int = 4,
        max_revisions: int = 2,
        logger: Logger | None = None,
    ) -> None:
        self.llm = llm
        self.corpus = corpus
        self.top_k = top_k
        self.max_revisions = max_revisions
        self.log = logger or (lambda _: None)

    def run(self, topic: str) -> Report:
        start = time.perf_counter()

        self.log("plan: breaking topic into sub-questions")
        questions = Planner(self.llm).run(topic)
        self.log(f"plan: {len(questions)} sub-questions")

        self.log("research: retrieving evidence via corpus tool")
        tasks = Researcher(self.corpus, self.top_k).run(questions)

        self.log("summarize: condensing evidence into grounded notes")
        summarizer = Summarizer(self.llm)
        for task in tasks:
            task.notes = summarizer.run(task)

        writer = Writer(self.llm)
        checker = FactChecker(self.llm)

        self.log("write: drafting report")
        draft = writer.run(topic, tasks)

        claims = []
        revisions = 0
        for attempt in range(self.max_revisions + 1):
            claims = checker.run(draft, tasks)
            unsupported = [c for c in claims if not c.supported]
            self.log(
                f"fact-check: {len(claims) - len(unsupported)}/{len(claims)} claims supported"
            )
            if not unsupported or attempt == self.max_revisions:
                break
            revisions += 1
            self.log(f"revise: pass {revisions} to fix {len(unsupported)} claims")
            draft = writer.revise(topic, tasks, draft, unsupported)

        return Report(
            topic=topic,
            body=draft,
            subtasks=tasks,
            claims=claims,
            revisions=revisions,
            elapsed_s=round(time.perf_counter() - start, 2),
        )
