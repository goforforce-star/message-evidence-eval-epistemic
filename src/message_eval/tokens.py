"""Conservative token estimation.

Groq's GPT-OSS models use the Harmony tokenizer (``o200k_harmony``), which is
available in current ``tiktoken`` releases. If the tokenizer cannot be loaded,
the estimator falls back to UTF-8 byte count, a deliberately conservative upper
bound. The estimate always includes the requested output budget and a
configurable safety margin.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass
class TokenEstimate:
    total: int
    system: int
    history: int
    tools: int
    output: int
    overhead: int
    margin: int
    tokenizer: str
    margin_ratio: float
    fallback: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "system": self.system,
            "history": self.history,
            "tools": self.tools,
            "output": self.output,
            "overhead": self.overhead,
            "margin": self.margin,
            "tokenizer": self.tokenizer,
            "margin_ratio": self.margin_ratio,
            "fallback": self.fallback,
        }


class TokenCounter:
    """Count tokens for a model, with a conservative fallback."""

    def __init__(self, model: str, margin: float = 0.10):
        self.model = model
        self.margin = margin
        self._encoding = None
        self._fallback = False
        self._encoding_name = "unloaded"
        self._load()

    def _load(self) -> None:
        try:
            import tiktoken

            if "gpt-oss" in self.model.lower():
                name = "o200k_harmony"
            elif "qwen" in self.model.lower():
                # Qwen has its own tokenizer; this is an approximation with a
                # safety margin, not an exact count.
                name = "o200k_base"
            else:
                name = "o200k_base"
            self._encoding = tiktoken.get_encoding(name)
            self._encoding_name = name
        except Exception:
            self._encoding = None
            self._fallback = True
            self._encoding_name = "fallback_utf8_bytes"

    def _text(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            # Do not raise on user text that resembles Harmony special tokens.
            return len(self._encoding.encode(text, disallowed_special=()))
        # UTF-8 bytes is a deliberately conservative upper bound: no common
        # tokenizer emits more than roughly one token per byte. Never guess low.
        return len(text.encode("utf-8"))

    def count_text(self, text: str) -> int:
        return self._text(text)

    def count_json(self, value: Any) -> int:
        return self._text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))

    def count_messages(self, messages: Iterable[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            total += 4
            total += self._text(str(message.get("role", "")))
            content = message.get("content")
            if isinstance(content, str):
                total += self._text(content)
            elif content is not None:
                total += self.count_json(content)
            if message.get("name"):
                total += self._text(str(message["name"])) + 1
            if message.get("tool_call_id"):
                total += self._text(str(message["tool_call_id"])) + 1
            for tool_call in message.get("tool_calls") or []:
                total += self.count_json(tool_call)
        return total

    def estimate_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_output_tokens: int,
        extra_overhead: int = 16,
    ) -> TokenEstimate:
        system_tokens = 0
        history_tokens = 0
        for message in messages:
            role = str(message.get("role", ""))
            content = message.get("content")
            part = 4 + self._text(role)
            if isinstance(content, str):
                part += self._text(content)
            elif content is not None:
                part += self.count_json(content)
            if message.get("name"):
                part += self._text(str(message["name"])) + 1
            if message.get("tool_call_id"):
                part += self._text(str(message["tool_call_id"])) + 1
            for tool_call in message.get("tool_calls") or []:
                part += self.count_json(tool_call)
            if role == "system":
                system_tokens += part
            else:
                history_tokens += part

        tools_tokens = self.count_json(tools) if tools else 0
        raw = system_tokens + history_tokens + tools_tokens + max_output_tokens + extra_overhead
        margin_tokens = math.ceil(raw * self.margin)
        total = raw + margin_tokens
        return TokenEstimate(
            total=total,
            system=system_tokens,
            history=history_tokens,
            tools=tools_tokens,
            output=max_output_tokens,
            overhead=extra_overhead,
            margin=margin_tokens,
            tokenizer=self._encoding_name,
            margin_ratio=self.margin,
            fallback=self._fallback,
        )
