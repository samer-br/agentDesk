"""Command-line entrypoint.

    python -m agentdesk.cli "grid-scale battery storage: costs and deployment"
    python -m agentdesk.cli "..." --out report.md --quiet
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config
from .llm import build_llm
from .orchestrator import Orchestrator
from .schemas import Report
from .tools.corpus import Corpus


def render(report: Report) -> str:
    lines = [report.body, "", "---", "", "## Fact-check summary", ""]
    lines.append(
        f"{sum(c.supported for c in report.claims)}/{len(report.claims)} claims "
        f"supported after {report.revisions} revision(s), in {report.elapsed_s}s."
    )
    for claim in report.claims:
        mark = "ok" if claim.supported else "UNSUPPORTED"
        doc = f" [{claim.evidence_doc}]" if claim.evidence_doc else ""
        lines.append(f"- ({mark}) {claim.text}{doc}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Research a topic into a fact-checked report.")
    parser.add_argument("topic", help="The topic to research")
    parser.add_argument("--out", help="Write the report to this file instead of stdout")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    args = parser.parse_args(argv)

    config = load_config()
    corpus = Corpus.load(config.corpus_dir)
    logger = None if args.quiet else (lambda msg: print(f"[agentdesk] {msg}", file=sys.stderr))

    orchestrator = Orchestrator(
        llm=build_llm(config),
        corpus=corpus,
        top_k=config.top_k,
        max_revisions=config.max_revisions,
        logger=logger,
    )
    report = orchestrator.run(args.topic)
    output = render(report)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(output + "\n")
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
