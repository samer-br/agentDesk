"""Full-pipeline evaluation (requires a generation API key).

For each topic it runs the whole agent loop, then grades the final report with an
*independent* judge call (not the pipeline's own fact-checker, to avoid grading
the system with itself):

- faithfulness: fraction of the report's claims that the corpus supports.
- fact coverage: fraction of the expected facts the report states.

It also records how many revision passes each report needed and how long it took.
Results go to evals/results.md and evals/results.json.

    python -m evals.run_evals
"""
from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentdesk.config import load_config          # noqa: E402
from agentdesk.llm import build_llm                # noqa: E402
from agentdesk.orchestrator import Orchestrator    # noqa: E402
from agentdesk.tools.corpus import Corpus          # noqa: E402
from agentdesk.util import extract_json            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

JUDGE_SYSTEM = "You are a strict evaluator. Reply with one JSON object only."


def load_eval_set() -> list[dict]:
    with open(os.path.join(HERE, "eval_set.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def judge(llm, corpus: Corpus, report_body: str, expected_facts: list[str]) -> dict:
    evidence = "\n\n".join(f"[{d}] {corpus.get(d)}" for d in corpus.docs)
    prompt = (
        f"Corpus:\n{evidence}\n\n"
        f"Report:\n{report_body}\n\n"
        f"Expected facts:\n{json.dumps(expected_facts)}\n\n"
        "Return JSON: {\"faithfulness\": float 0-1 (share of report claims the "
        "corpus supports), \"fact_coverage\": float 0-1 (share of expected facts "
        "the report states)}."
    )
    parsed = extract_json(llm(JUDGE_SYSTEM, prompt), default={})
    return {
        "faithfulness": float(parsed.get("faithfulness", 0.0)),
        "fact_coverage": float(parsed.get("fact_coverage", 0.0)),
    }


def main() -> None:
    config = load_config()
    corpus = Corpus.load(config.corpus_dir)
    llm = build_llm(config)
    cases = load_eval_set()

    faiths, covers, revisions, elapsed = [], [], [], []
    rows = []
    for case in cases:
        orchestrator = Orchestrator(llm, corpus, config.top_k, config.max_revisions)
        report = orchestrator.run(case["topic"])
        scored = judge(llm, corpus, report.body, case["expected_facts"])
        faiths.append(scored["faithfulness"])
        covers.append(scored["fact_coverage"])
        revisions.append(report.revisions)
        elapsed.append(report.elapsed_s)
        rows.append({"topic": case["topic"], "revisions": report.revisions,
                     "elapsed_s": report.elapsed_s, **scored})

    summary = {
        "n_topics": len(cases),
        "faithfulness": round(statistics.mean(faiths), 3),
        "fact_coverage": round(statistics.mean(covers), 3),
        "avg_revisions": round(statistics.mean(revisions), 2),
        "avg_seconds_per_report": round(statistics.mean(elapsed), 1),
    }
    _write(summary, rows)
    print(json.dumps(summary, indent=2))


def _write(summary: dict, rows: list[dict]) -> None:
    with open(os.path.join(HERE, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "cases": rows}, f, indent=2)

    labels = {
        "faithfulness": "Faithfulness (claims supported by corpus)",
        "fact_coverage": "Fact coverage (expected facts stated)",
        "avg_revisions": "Average fact-check revisions per report",
        "avg_seconds_per_report": "Average time per report (s)",
    }
    lines = ["# AgentDesk Evaluation Results", "",
             f"{summary['n_topics']} topics, graded by an independent judge. "
             "Regenerate with `python -m evals.run_evals`.", "",
             "| Metric | Value |", "|--------|-------|"]
    for key, label in labels.items():
        lines.append(f"| {label} | {summary[key]} |")
    with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
