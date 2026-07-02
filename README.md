# AgentDesk

[![CI](https://github.com/samer-br/agentDesk/actions/workflows/ci.yml/badge.svg)](https://github.com/samer-br/agentDesk/actions/workflows/ci.yml)

A multi-agent pipeline that researches a topic and writes a fact-checked report.
A planner breaks the topic into sub-questions, a researcher pulls evidence from a
document corpus through a tool, a writer drafts the report, and a fact-checker
verifies every claim against the retrieved evidence, sending unsupported claims
back for revision. The research tools are also exposed over the Model Context
Protocol, so any MCP client can use them directly.

## Results

Retrieval is measured offline and needs no API key; report quality is graded by
an independent judge with `make eval`.

| Metric | Value | How |
|--------|-------|-----|
| Retrieval top-1 accuracy | 0.92 | `make retrieval-eval` (13 probe queries, BM25) |
| Retrieval MRR | 0.96 | `make retrieval-eval` |
| Faithfulness (claims supported by corpus) | run `make eval` | independent LLM judge |
| Fact coverage (expected facts stated) | run `make eval` | independent LLM judge |
| Avg fact-check revisions per report | run `make eval` | pipeline instrumentation |

The retrieval numbers above are produced by the committed eval; the judged
metrics need a generation key, so they are left to `make eval` rather than
hard-coded here.

## How it works

```mermaid
flowchart TD
    T["topic"] --> P["planner"]
    P -->|"sub-questions"| R["researcher"]
    R -->|"BM25 search over the corpus (a tool)"| E["evidence per question"]
    E --> S["summarizer"]
    S -->|"grounded notes with [doc] citations"| W["writer"]
    W --> F{"fact-checker<br/>every claim vs evidence"}
    F -->|"unsupported claims remain, revisions left"| W
    F -->|"all supported"| O["final report + fact-check summary"]
```

The loop is written as an explicit state machine in `orchestrator.py`, so the
revision cycle and its exit conditions live in one place. Every agent depends on
an injected `llm(system, prompt) -> str` callable rather than a specific
provider, which keeps them provider-agnostic and lets the whole pipeline run
under test with a stub (no network).

## The verifier loop

The fact-checker is the point of the project. It extracts each factual claim from
the draft and judges it only against the evidence that was actually retrieved. If
a claim is not supported, the report goes back to the writer with the specific
problems, and is checked again, up to `MAX_REVISIONS` times. This is what stops
the system from shipping fluent but unsupported text.

## MCP server

The corpus tools are published over MCP, so an external client can search the
same knowledge base the pipeline uses:

- `search_corpus(query, k)` — top-ranked passages for a query.
- `get_document(doc_id)` — full text of a document.
- `list_documents()` — every document with its title.

Run the server over stdio:

```bash
make mcp        # python -m agentdesk.mcp_server
```

Register it with an MCP client (Claude Desktop shown) by adding to
`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "agentdesk-research": {
      "command": "python",
      "args": ["-m", "agentdesk.mcp_server"],
      "cwd": "/absolute/path/to/agentdesk"
    }
  }
}
```

## Run it

```bash
make install                       # pip install -r requirements.txt
cp .env.example .env               # add ANTHROPIC_API_KEY

python -m agentdesk.cli "grid-scale battery storage: costs and deployment"
# or:  make run
```

The output is the report followed by a fact-check summary listing each claim,
whether it was supported, and the document it was checked against.

## Evaluation

```bash
make retrieval-eval    # offline, no key: BM25 top-1 accuracy and MRR
make eval              # full pipeline: faithfulness, fact coverage, revisions
```

`evals/retrieval_probes.jsonl` checks the search tool in isolation.
`evals/eval_set.jsonl` runs the whole pipeline over several topics and grades the
final reports with an independent judge (not the pipeline's own fact-checker, to
avoid a system grading itself). Results are written to `evals/results.md`.

## Tech stack

Python, Model Context Protocol (MCP), Anthropic or OpenAI, BM25 retrieval,
pytest. No orchestration framework: the agent graph and tool layer are written
directly so the control flow is explicit and testable.

## Layout

```
agentdesk/
  agents/         planner, researcher, summarizer, writer, fact-checker
  tools/corpus.py BM25 search over a markdown corpus
  orchestrator.py the state machine tying the agents together
  mcp_server.py   MCP server exposing the corpus tools
  cli.py          command-line entrypoint
data/corpus/      sample research corpus
evals/            offline retrieval eval + full-pipeline eval
tests/            corpus, util, and an end-to-end orchestrator test (stubbed LLM)
```

## Design notes

- **No framework.** Writing the orchestrator and tool layer directly keeps the
  control flow explicit and the whole pipeline unit-testable with a stub LLM;
  the state machine is small enough that a framework would hide more than it saves.
- **Tools shared between pipeline and MCP.** The researcher and the MCP server
  call the exact same corpus code, so retrieval behaves identically in-process
  and over the protocol.
- **BM25, not embeddings.** Keyword retrieval keeps the research tool
  deterministic and dependency-free, so it can be evaluated offline and the tests
  never touch the network.
