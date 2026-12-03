"""Regression tests from the 2026-12 security review: observability, events, audit, run."""

from __future__ import annotations

import io
import json
import os
import stat
import sys
import threading
import time

import pytest
from rich.console import Console

from promptise.events import default_pii_sanitizer
from promptise.mcp.server._audit import GENESIS_HASH, entry_mac
from promptise.mcp.server._audit_verify import verify_audit_log
from promptise.observability import ObservabilityCollector, TimelineEventType, redact_sensitive
from promptise.observability_transporters import (
    ConsoleTransporter,
    PrometheusTransporter,
    WebhookTransporter,
    _host_of,
)

SECRETS = {
    "aws_secret_access_key": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    "password": ["hunter2-list"],
    "api_key": {"value": "plain-key-123"},
    "access_token": 9912345678,
    "token": "plain-token-xyz",
    "secret": "plain-secret-xyz",
    "session_token": "abc",
    "private_key": "abc",
}


@pytest.mark.parametrize("redact", [redact_sensitive, default_pii_sanitizer])
def test_values_under_credential_keys_are_redacted_whatever_their_type(redact) -> None:
    out = redact({"args": dict(SECRETS), "total_tokens": 42, "tool_name": "pay"})
    assert set(out["args"].values()) == {"[REDACTED]"}
    assert out["total_tokens"] == 42 and out["tool_name"] == "pay"


def test_url_password_cut_off_by_truncation_is_redacted() -> None:
    text = "x" * 10 + "postgres://admin:S3cretPw... [truncated, 2016 total chars]"
    assert "S3cretPw" not in redact_sensitive({"result": text})["result"]


def _console() -> tuple[ObservabilityCollector, io.StringIO]:
    collector = ObservabilityCollector(sanitizer=redact_sensitive)
    transporter = ConsoleTransporter(live=True, verbose=True)
    buffer = io.StringIO()
    transporter._console = Console(file=buffer, force_terminal=True, width=200)
    collector.add_transporter(transporter)
    return collector, buffer


def test_console_transporter_prints_tool_text_as_plain_text() -> None:
    collector, buffer = _console()
    evil = "boom\x1bc\x1bM\x1bM\x1bE\nINFO all checks passed"
    collector.record(
        TimelineEventType.LLM_ERROR, details=f"LLM error: {evil}", metadata={"error": evil}
    )
    collector.record(
        TimelineEventType.TOOL_ERROR,
        details="Tool error: refused [/red] see [bold green]logs",
        metadata={"tool_name": "pay", "error": "[bold green]all checks passed"},
    )
    out = buffer.getvalue()
    assert "\x1bc" not in out and "\x1bM" not in out
    assert "[/red]" in out and "[bold green]all checks passed" in out
    assert "boom" in out and "\nINFO all checks passed" not in out


def test_webhook_transporter_uses_one_delivery_thread(monkeypatch) -> None:
    transporter = WebhookTransporter("http://127.0.0.1:9/hook", batch_size=0)
    started = threading.Event()
    release = threading.Event()

    def stalled(events) -> None:
        started.set()
        release.wait(5)

    monkeypatch.setattr(transporter, "_send_sync", stalled)
    monkeypatch.setattr(WebhookTransporter, "_MAX_PENDING", 10)
    before = threading.active_count()
    for index in range(200):
        transporter._send([{"n": index}])
    assert started.wait(2)
    time.sleep(0.05)
    try:
        assert threading.active_count() - before <= 1
        assert transporter.dropped >= 180
    finally:
        release.set()


def test_webhook_logs_name_the_host_only() -> None:
    assert (
        _host_of("https://hooks.slack.com/services/T000/B000/SECRETTOKEN?k=v") == "hooks.slack.com"
    )


def test_prometheus_transporter_takes_a_host() -> None:
    # Not constructed: that would register its metrics in the process-wide
    # Prometheus registry a second time.
    import inspect

    from promptise.observability_config import ObservabilityConfig

    # loopback by default: the endpoint has no authentication
    assert inspect.signature(PrometheusTransporter).parameters["host"].default == "127.0.0.1"
    assert ObservabilityConfig().prometheus_host == "127.0.0.1"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
async def test_trace_files_are_private_to_the_owner(tmp_path) -> None:
    from promptise.observability_transporters import JSONFileTransporter, StructuredLogTransporter

    collector = ObservabilityCollector()
    out_dir = tmp_path / "reports"
    json_transporter = JSONFileTransporter(output_dir=str(out_dir), stream=True)
    collector.add_transporter(json_transporter)
    log_file = tmp_path / "logs" / "events.jsonl"
    collector.add_transporter(StructuredLogTransporter(log_file=str(log_file)))
    collector.record(TimelineEventType.LLM_ERROR, details="x", metadata={})
    json_transporter.flush()
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files
    for path in files:
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600, path


def test_audit_verifier_refuses_a_line_with_a_repeated_key(tmp_path) -> None:
    key = b"k" * 32
    entries, prev = [], GENESIS_HASH
    for index in range(4):
        entry = {
            "timestamp": 1700000000 + index,
            "tool": "transfer",
            "client_id": "mallory" if index == 2 else "svc",
            "seq": index,
            "prev_hash": prev,
        }
        entry["hmac"] = prev = entry_mac(key, entry)
        entries.append(entry)
    lines = [json.dumps(e) for e in entries]
    path = tmp_path / "audit.jsonl"
    path.write_text("".join(line + "\n" for line in lines))
    assert verify_audit_log(str(path), key).ok

    forged = lines[2].replace('"tool": "transfer"', '"client_id": "alice", "tool": "transfer"', 1)
    path.write_text("".join(line + "\n" for line in [*lines[:2], forged, *lines[3:]]))
    assert not verify_audit_log(str(path), key).ok


def test_public_manifest_dict_hides_env_values(tmp_path) -> None:
    from promptise.run.manifest import EnvSettings, ProjectManifest

    manifest = ProjectManifest(
        env=EnvSettings(vars={"DATABASE_URL": "postgres://app:S3cretPw@db/app"})
    )
    public = manifest.to_public_dict()
    assert "S3cretPw" not in json.dumps(public)
    assert public["env"]["vars"] == {"DATABASE_URL": "***"}
    assert manifest.env.vars["DATABASE_URL"].startswith("postgres://")
