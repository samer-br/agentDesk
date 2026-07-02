"""Researcher: gathers evidence for each sub-question through the corpus tool.

This agent does not call the LLM. It uses the same search tool that the MCP
server exposes, so retrieval behaves identically whether it is driven by the
in-process pipeline or by an external MCP client.
"""
from __future__ import annotations

from ..schemas import SubTask
from ..tools.corpus import Corpus


class Researcher:
    def __init__(self, corpus: Corpus, top_k: int = 4) -> None:
        self.corpus = corpus
        self.top_k = top_k

    def run(self, questions: list[str]) -> list[SubTask]:
        tasks: list[SubTask] = []
        for question in questions:
            evidence = self.corpus.search(question, self.top_k)
            tasks.append(SubTask(question=question, evidence=evidence))
        return tasks
