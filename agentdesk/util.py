"""Small helpers shared across agents."""
from __future__ import annotations

import json
import re
from typing import Any

_JSON_RE = re.compile(r"(\{.*\}|\[.*\])", re.DOTALL)


def extract_json(text: str, default: Any) -> Any:
    """Pull the first JSON object/array out of an LLM reply.

    Models sometimes wrap JSON in prose or fenced code blocks; this grabs the
    outermost braces/brackets and falls back to `default` if that fails to parse.
    """
    match = _JSON_RE.search(text)
    if not match:
        return default
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return default
