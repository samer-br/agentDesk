"""Offline retrieval eval for the corpus tool (no API key needed).

Checks that BM25 puts the right source document at the top for a set of probe
queries. This measures the research tool in isolation, separate from the LLM
agents that consume it.

    python -m evals.retrieval_eval
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentdesk.config import load_config       # noqa: E402
from agentdesk.tools.corpus import Corpus       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load_probes() -> list[dict]:
    with open(os.path.join(HERE, "retrieval_probes.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    corpus = Corpus.load(load_config().corpus_dir)
    probes = load_probes()

    top1 = 0
    reciprocal_ranks = []
    misses = []
    for probe in probes:
        results = corpus.search(probe["query"], k=len(corpus.docs))
        ranked = [p.doc_id for p in results]
        expected = probe["expected_doc"]
        if ranked and ranked[0] == expected:
            top1 += 1
        rank = ranked.index(expected) + 1 if expected in ranked else 0
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        if not ranked or ranked[0] != expected:
            misses.append({"query": probe["query"], "expected": expected, "got": ranked[:1]})

    n = len(probes)
    summary = {
        "n_probes": n,
        "top1_accuracy": round(top1 / n, 3),
        "mrr": round(sum(reciprocal_ranks) / n, 3),
    }
    print(json.dumps(summary, indent=2))
    if misses:
        print("\nMisses:")
        for m in misses:
            print(f"  {m['query']!r} -> expected {m['expected']}, got {m['got']}")


if __name__ == "__main__":
    main()
