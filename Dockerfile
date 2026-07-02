FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default to the MCP server; override the command to run the CLI instead.
CMD ["python", "-m", "agentdesk.mcp_server"]
