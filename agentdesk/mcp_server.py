"""MCP server exposing the research tools.

The same corpus tools the pipeline uses internally are published over the Model
Context Protocol, so any MCP client (Claude Desktop, an IDE, another agent) can
search this knowledge base directly.

Run it over stdio:

    python -m agentdesk.mcp_server

Example Claude Desktop config (claude_desktop_config.json):

    {
      "mcpServers": {
        "agentdesk-research": {
          "command": "python",
          "args": ["-m", "agentdesk.mcp_server"],
          "cwd": "/absolute/path/to/agentdesk"
        }
      }
    }
"""
from __future__ import annotations

from dataclasses import asdict

from mcp.server.fastmcp import FastMCP

from .config import load_config
from .tools.corpus import Corpus

server = FastMCP("agentdesk-research")
_corpus = Corpus.load(load_config().corpus_dir)


@server.tool()
def search_corpus(query: str, k: int = 4) -> list[dict]:
    """Search the research corpus and return the top-ranked passages."""
    return [asdict(p) for p in _corpus.search(query, k)]


@server.tool()
def get_document(doc_id: str) -> str:
    """Return the full text of a document given its id (filename)."""
    return _corpus.get(doc_id)


@server.tool()
def list_documents() -> list[dict]:
    """List every document in the corpus with its id and title."""
    return _corpus.list_documents()


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
