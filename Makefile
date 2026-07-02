.PHONY: install test retrieval-eval eval mcp run

install:
	pip install -r requirements.txt

test:
	pytest -q

# Offline: no API key needed
retrieval-eval:
	python -m evals.retrieval_eval

# Full pipeline eval (needs a generation API key)
eval:
	python -m evals.run_evals

# Start the MCP server over stdio
mcp:
	python -m agentdesk.mcp_server

# Example run
run:
	python -m agentdesk.cli "grid-scale battery storage: costs, technology, and deployment"
