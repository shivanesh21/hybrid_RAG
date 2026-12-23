"""Server-Sent Events formatting for streamed answers."""

from __future__ import annotations

import json
from typing import Any


def format_sse_event(event: str, data: Any) -> str:
    """Format one SSE frame; dict/list data is serialized as compact JSON."""

    if isinstance(data, str):
        payload = data
    else:
        payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"
