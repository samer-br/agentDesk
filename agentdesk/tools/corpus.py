"""Local document corpus with BM25 search.

BM25 keeps the research tool dependency-free and deterministic, which means the
retrieval half of the pipeline runs (and is tested) without any network calls or
model downloads. The corpus is a folder of markdown files; the first heading of
each file is used as its title.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

from ..schemas import Passage

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_K1 = 1.5
_B = 0.75


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Corpus:
    def __init__(self, documents: dict[str, str]) -> None:
        # doc_id -> raw text
        self.docs = documents
        self.titles = {doc_id: _first_heading(text, doc_id) for doc_id, text in documents.items()}
        self._tokens = {doc_id: _tokenize(text) for doc_id, text in documents.items()}
        self._lengths = {doc_id: len(toks) for doc_id, toks in self._tokens.items()}
        self._avg_len = (sum(self._lengths.values()) / len(self._lengths)) if self._lengths else 0.0
        self._idf = self._compute_idf()

    @classmethod
    def load(cls, corpus_dir: str) -> "Corpus":
        documents: dict[str, str] = {}
        for name in sorted(os.listdir(corpus_dir)):
            if name.endswith((".md", ".markdown", ".txt")):
                with open(os.path.join(corpus_dir, name), encoding="utf-8") as f:
                    documents[name] = f.read()
        if not documents:
            raise FileNotFoundError(f"No documents found in {corpus_dir!r}")
        return cls(documents)

    def _compute_idf(self) -> dict[str, float]:
        n = len(self.docs)
        doc_freq: Counter[str] = Counter()
        for tokens in self._tokens.values():
            for term in set(tokens):
                doc_freq[term] += 1
        # BM25 idf with the usual +0.5 smoothing.
        return {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def _score(self, query_terms: list[str], doc_id: str) -> float:
        counts = Counter(self._tokens[doc_id])
        length = self._lengths[doc_id]
        score = 0.0
        for term in query_terms:
            if term not in counts:
                continue
            tf = counts[term]
            denom = tf + _K1 * (1 - _B + _B * length / (self._avg_len or 1))
            score += self._idf.get(term, 0.0) * (tf * (_K1 + 1)) / denom
        return score

    def search(self, query: str, k: int = 4) -> list[Passage]:
        query_terms = _tokenize(query)
        scored = [(doc_id, self._score(query_terms, doc_id)) for doc_id in self.docs]
        scored = [pair for pair in scored if pair[1] > 0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            Passage(
                doc_id=doc_id,
                title=self.titles[doc_id],
                text=_snippet(self.docs[doc_id]),
                score=round(score, 4),
            )
            for doc_id, score in scored[:k]
        ]

    def get(self, doc_id: str) -> str:
        return self.docs[doc_id]

    def list_documents(self) -> list[dict[str, str]]:
        return [{"doc_id": doc_id, "title": self.titles[doc_id]} for doc_id in self.docs]


def _first_heading(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return fallback


def _snippet(text: str, max_chars: int = 1200) -> str:
    text = text.strip()
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " ..."
