"""Optional Phoenix Cloud tracing.

Tracing is deliberately fail-open. Missing credentials, a missing optional
package, a rejected endpoint, or an export problem can never prevent a local
record from being written. Only Phoenix Cloud endpoints are accepted; local
Phoenix endpoints are ignored for this study.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator
from urllib.parse import urlparse

from .config import Settings

SPAN_KIND = "openinference.span.kind"
SESSION_ID = "session.id"


def _is_cloud_endpoint(endpoint: str | None) -> bool:
    if not endpoint:
        return False
    try:
        host = (urlparse(endpoint).hostname or "").lower()
    except Exception:
        return False
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return False
    if host.endswith(".local"):
        return False
    # This harness intentionally supports Phoenix Cloud only. A remote
    # self-hosted Phoenix is not the same study configuration.
    return host == "app.phoenix.arize.com" or host.endswith(".phoenix.arize.com")


@dataclass
class TraceStatus:
    requested: bool
    enabled: bool = False
    reasons: list[str] = field(default_factory=list)
    project_name: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "enabled": self.enabled,
            "reasons": list(self.reasons),
            "project_name": self.project_name,
        }


class SpanHandle:
    def __init__(self, span: Any, enabled: bool):
        self._span = span
        self.enabled = enabled

    def set_attribute(self, key: str, value: Any) -> None:
        if not self.enabled or self._span is None:
            return
        try:
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value, ensure_ascii=False)
            self._span.set_attribute(key, value)
        except Exception:
            pass

    def set_output(self, value: Any) -> None:
        self.set_attribute("output.value", value)

    def set_input(self, value: Any) -> None:
        self.set_attribute("input.value", value)

    def record_exception(self, exc: BaseException) -> None:
        if not self.enabled or self._span is None:
            return
        try:
            self._span.record_exception(exc)
        except Exception:
            pass


class PhoenixTracer:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.status = TraceStatus(requested=settings.trace)
        self._provider: Any = None
        self._tracer: Any = None
        if not settings.trace:
            self.status.reasons.append("tracing not requested")
            return
        endpoint = settings.phoenix_collector_endpoint
        api_key = settings.phoenix_api_key
        if not endpoint:
            self.status.reasons.append("PHOENIX_COLLECTOR_ENDPOINT is not set")
            return
        if not api_key:
            self.status.reasons.append("PHOENIX_API_KEY is not set")
            return
        if not _is_cloud_endpoint(endpoint):
            self.status.reasons.append(
                "endpoint is not a Phoenix Cloud endpoint; local tracing is disabled by design"
            )
            return
        try:
            from phoenix.otel import register

            self._provider = register(
                project_name=settings.phoenix_project_name,
                endpoint=endpoint,
                api_key=api_key,
                batch=True,
                set_global_tracer_provider=False,
                verbose=False,
                auto_instrument=False,
            )
            self._tracer = self._provider.get_tracer("message_eval", "0.1.0")
            self.status.enabled = True
            self.status.project_name = settings.phoenix_project_name
        except Exception as exc:
            message = str(exc).replace(api_key, "[REDACTED_API_KEY]") if api_key else str(exc)
            self.status.reasons.append(
                f"Phoenix tracing disabled: {type(exc).__name__}: {message}"
            )
            self._provider = None
            self._tracer = None

    @property
    def enabled(self) -> bool:
        return bool(self.status.enabled and self._tracer is not None)

    @contextmanager
    def span(
        self,
        name: str,
        kind: str,
        *,
        attributes: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> Iterator[SpanHandle]:
        if not self.enabled:
            yield SpanHandle(None, False)
            return
        try:
            context_manager = self._tracer.start_as_current_span(name)
            span = context_manager.__enter__()
        except Exception:
            yield SpanHandle(None, False)
            return

        try:
            if session_id:
                span.set_attribute(SESSION_ID, session_id)
            span.set_attribute(SPAN_KIND, kind)
            for key, value in (attributes or {}).items():
                if value is None:
                    continue
                if isinstance(value, (dict, list, tuple)):
                    value = json.dumps(value, ensure_ascii=False)
                span.set_attribute(str(key), value)
        except Exception:
            pass

        handle = SpanHandle(span, True)
        try:
            yield handle
        except BaseException as exc:
            handle.record_exception(exc)
            try:
                context_manager.__exit__(type(exc), exc, exc.__traceback__)
            except Exception:
                pass
            raise
        else:
            try:
                context_manager.__exit__(None, None, None)
            except Exception:
                pass

    def flush(self, timeout_millis: int = 5000) -> None:
        if self._provider is None:
            return
        try:
            self._provider.force_flush(timeout_millis=timeout_millis)
        except Exception:
            pass

    def shutdown(self) -> None:
        if self._provider is None:
            return
        try:
            self._provider.shutdown()
        except Exception:
            pass


NULL_TRACER = PhoenixTracer
