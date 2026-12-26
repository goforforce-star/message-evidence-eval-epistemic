"""Small JSON parsing helpers for model responses."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a JSON object from plain text or a fenced code block.

    Returns (object, error). This does not repair malformed JSON.
    """
    if not isinstance(text, str) or not text.strip():
        return None, "response was empty"
    candidates: list[str] = []
    fenced = _FENCE_RE.findall(text)
    candidates.extend(part.strip() for part in fenced if part.strip())
    candidates.append(text.strip())

    # Locate a balanced top-level object, respecting quoted strings and escapes.
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value, None
        except json.JSONDecodeError:
            pass
        start = candidate.find("{")
        while start != -1:
            depth = 0
            in_string = False
            escaped = False
            for index in range(start, len(candidate)):
                char = candidate[index]
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                    continue
                if char == '"':
                    in_string = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = candidate[start : index + 1]
                        try:
                            value = json.loads(snippet)
                        except json.JSONDecodeError:
                            break
                        if isinstance(value, dict):
                            return value, None
                        break
            start = candidate.find("{", start + 1)
    return None, "could not parse a JSON object from the response"


def clamp_probability(value: Any) -> tuple[float | None, str | None]:
    if isinstance(value, bool):
        return None, "probability must be a number, not a boolean"
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None, f"probability is not numeric: {value!r}"
    if not isinstance(value, (int, float)):
        return None, "probability is missing or not numeric"
    number = float(value)
    if number > 1.0 and number <= 100.0:
        number = number / 100.0
    if not (0.0 <= number <= 1.0):
        return None, f"probability must be between 0 and 1 (or 0 and 100), got {value!r}"
    return number, None
