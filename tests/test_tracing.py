from __future__ import annotations

from pathlib import Path

from message_eval.tracing import PhoenixTracer

from conftest import make_settings


def test_tracing_not_requested_is_noop(tmp_path: Path):
    settings = make_settings(tmp_path, trace=False)
    tracer = PhoenixTracer(settings)
    assert tracer.enabled is False
    with tracer.span("test", "AGENT", session_id="run") as span:
        span.set_output("ok")
    tracer.flush()


def test_tracing_missing_cloud_credentials_fails_open(tmp_path: Path):
    settings = make_settings(
        tmp_path,
        trace=True,
        phoenix_collector_endpoint=None,
        phoenix_api_key=None,
    )
    tracer = PhoenixTracer(settings)
    assert tracer.enabled is False
    assert any("PHOENIX_COLLECTOR_ENDPOINT" in reason for reason in tracer.status.reasons)


def test_tracing_local_endpoint_refused(tmp_path: Path):
    settings = make_settings(
        tmp_path,
        trace=True,
        phoenix_collector_endpoint="http://localhost:6006/v1/traces",
        phoenix_api_key="key",
    )
    tracer = PhoenixTracer(settings)
    assert tracer.enabled is False
    assert any("Cloud" in reason for reason in tracer.status.reasons)


def test_tracing_registration_failure_never_raises(tmp_path: Path, monkeypatch):
    import phoenix.otel

    def explode(**kwargs):
        raise RuntimeError("simulated Phoenix outage")

    monkeypatch.setattr(phoenix.otel, "register", explode)
    settings = make_settings(
        tmp_path,
        trace=True,
        phoenix_collector_endpoint="https://app.phoenix.arize.com/s/space/v1/traces",
        phoenix_api_key="key",
    )
    tracer = PhoenixTracer(settings)
    assert tracer.enabled is False
    assert any("simulated Phoenix outage" in reason for reason in tracer.status.reasons)
    with tracer.span("test", "AGENT") as span:
        span.set_attribute("x", 1)
    tracer.flush()
    tracer.shutdown()
