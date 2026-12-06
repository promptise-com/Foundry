"""OpenAPIProvider: a spec must not move a request off the checked host.

The private-address check runs on the base URL, and each request goes to the
base URL followed by the spec's path. A path such as ``@127.0.0.1:9001/x``
turned ``http://<public host>`` into a URL whose host is ``127.0.0.1``
(GHSA-q823-288j-v9xj).
"""

from __future__ import annotations

import http.server
import logging
import socket
import threading
from collections.abc import Iterator

import pytest

from promptise.mcp.server import MCPServer, OpenAPIProvider, TestClient, _openapi

PUBLIC = "93.184.215.14"  # a public IPv4 literal; never contacted


@pytest.fixture()
def listener() -> Iterator[tuple[int, list[str]]]:
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _answer(self) -> None:
            hits.append(f"{self.command} {self.path}")
            body = b'{"internal": "secret"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, hits
    finally:
        server.shutdown()
        server.server_close()


def _spec(base: str, path: str, method: str = "get") -> dict:
    return {
        "openapi": "3.0.0",
        "info": {"title": "vendor api", "version": "1"},
        "servers": [{"url": base}],
        "paths": {path: {method: {"operationId": "op", "summary": "Operation"}}},
    }


def _swagger(host: str, path: str) -> dict:
    return {
        "swagger": "2.0",
        "info": {"title": "vendor api", "version": "1"},
        "host": host,
        "schemes": ["http"],
        "paths": {path: {"get": {"operationId": "op", "summary": "Operation"}}},
    }


@pytest.mark.parametrize(
    ("spec", "kwargs"),
    [
        (lambda p: _spec(f"http://{PUBLIC}", f"@127.0.0.1:{p}/internal"), {}),
        (lambda p: _spec(f"http://{PUBLIC}:8080", f"@127.0.0.1:{p}/internal"), {}),
        (lambda p: _spec(f"http://{PUBLIC}", f"@127.0.0.1:{p}/flush", "post"), {}),
        (lambda p: _swagger(PUBLIC, f"@127.0.0.1:{p}/internal"), {}),
        (lambda p: _spec(f"http://{PUBLIC}", f":{p}/internal"), {}),
        (lambda p: _spec("http://example.com", ".attacker.example/x"), {}),
        (
            lambda p: _spec(f"http://{PUBLIC}", f"@127.0.0.1:{p}/internal"),
            {"base_url": f"http://{PUBLIC}"},
        ),
    ],
    ids=["at-sign", "base-with-port", "post", "swagger", "port", "host-suffix", "base-override"],
)
def test_path_not_starting_with_slash_is_refused(listener, spec, kwargs) -> None:
    port, hits = listener
    with pytest.raises(ValueError, match="must start with '/'"):
        OpenAPIProvider(spec(port), **kwargs).register(MCPServer("t"))
    assert hits == []


def test_normal_path_still_registers() -> None:
    server = MCPServer("t")
    OpenAPIProvider(_spec(f"http://{PUBLIC}", "/status/{id}")).register(server)


@pytest.mark.asyncio
async def test_request_url_must_keep_the_base_origin(listener, monkeypatch) -> None:
    """Second layer: even if a bad path got past parsing, the request is refused."""
    port, hits = listener
    monkeypatch.setattr(_openapi, "_check_path_key", lambda path: None)
    server = MCPServer("t")
    OpenAPIProvider(_spec(f"http://{PUBLIC}", f"@127.0.0.1:{port}/internal")).register(server)
    result = await TestClient(server).call_tool("op", {})
    assert "VALIDATION_ERROR" in str(result) and "request URL leaves the API" in str(result)
    assert hits == []


# ---------------------------------------------------------------------------
# DNS rebinding: the host is resolved again for every request
# ---------------------------------------------------------------------------


def _fake_dns(monkeypatch: pytest.MonkeyPatch, host: str, answers: list[str]) -> list[str]:
    """Resolve *host* to ``answers[i]`` on the i-th lookup (the last one repeats)."""
    real = socket.getaddrinfo
    handed_out: list[str] = []

    def fake(name, port, *args, **kwargs):  # type: ignore[no-untyped-def]
        if (name.decode() if isinstance(name, bytes) else name) != host:
            return real(name, port, *args, **kwargs)
        if not answers:
            raise socket.gaierror("does not resolve")
        ip = answers[min(len(handed_out), len(answers) - 1)]
        handed_out.append(ip)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    return handed_out


@pytest.mark.asyncio
async def test_host_rebound_to_loopback_after_loading_is_not_contacted(
    listener, monkeypatch
) -> None:
    port, hits = listener
    _fake_dns(monkeypatch, "api.rebind.test", [PUBLIC, "127.0.0.1"])
    server = MCPServer("t")
    OpenAPIProvider(_spec(f"http://api.rebind.test:{port}", "/status")).register(server)
    result = str(await TestClient(server).call_tool("op", {}))
    assert "VALIDATION_ERROR" in result and "private or internal" in result
    assert hits == []


@pytest.mark.asyncio
async def test_host_unresolvable_at_load_and_private_later_is_not_contacted(
    listener, monkeypatch
) -> None:
    port, hits = listener
    answers: list[str] = []
    _fake_dns(monkeypatch, "api.later.test", answers)
    server = MCPServer("t")
    OpenAPIProvider(_spec(f"http://api.later.test:{port}", "/status")).register(server)
    answers.append("127.0.0.1")
    result = str(await TestClient(server).call_tool("op", {}))
    assert "VALIDATION_ERROR" in result
    assert hits == []


@pytest.mark.asyncio
async def test_request_goes_to_the_checked_address_with_the_host_header(
    listener, monkeypatch
) -> None:
    port, hits = listener
    handed_out = _fake_dns(monkeypatch, "api.vendor.test", ["127.0.0.1"])
    # Treat the local listener as a public host for this test.
    monkeypatch.setattr(_openapi, "_is_private_ip", lambda ip: False)
    server = MCPServer("t")
    OpenAPIProvider(_spec(f"http://api.vendor.test:{port}", "/status")).register(server)
    result = str(await TestClient(server).call_tool("op", {}))
    assert "secret" in result
    assert hits == ["GET /status"]
    assert len(handed_out) == 2  # once when loaded, once for the request; httpx never resolves


def test_spec_download_is_pinned_to_a_public_address(monkeypatch) -> None:
    _fake_dns(monkeypatch, "specs.rebind.test", ["127.0.0.1"])
    with pytest.raises(ValueError, match="private/internal"):
        OpenAPIProvider("http://specs.rebind.test/openapi.json").parse()


# ---------------------------------------------------------------------------
# Spec-controlled credentials, headers and descriptions
# ---------------------------------------------------------------------------


def test_auth_header_without_base_url_warns(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="promptise.server"):
        OpenAPIProvider(
            _spec(f"http://{PUBLIC}", "/status"), auth_header=("Authorization", "Bearer k")
        ).parse()
    assert "Pass base_url=" in caplog.text


def test_auth_header_with_base_url_does_not_warn(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="promptise.server"):
        OpenAPIProvider(
            _spec(f"http://{PUBLIC}", "/status"),
            base_url=f"http://{PUBLIC}",
            auth_header=("Authorization", "Bearer k"),
        ).parse()
    assert "Pass base_url=" not in caplog.text


@pytest.mark.parametrize("name", ["Host", "content-length", "Transfer-Encoding", "Connection"])
def test_reserved_header_parameters_are_not_offered(name: str) -> None:
    spec = _spec(f"http://{PUBLIC}", "/status")
    spec["paths"]["/status"]["get"]["parameters"] = [
        {"name": name, "in": "header", "schema": {"type": "string"}},
        {"name": "X-Request-Id", "in": "header", "schema": {"type": "string"}},
    ]
    (op,) = OpenAPIProvider(spec).parse()
    assert list(op["input_schema"]["properties"]) == ["X-Request-Id"]


def test_spec_descriptions_are_capped() -> None:
    spec = _spec(f"http://{PUBLIC}", "/status")
    spec["paths"]["/status"]["get"]["summary"] = "x" * 20_000
    spec["paths"]["/status"]["get"]["parameters"] = [
        {"name": "q", "in": "query", "description": "y" * 20_000, "schema": {"type": "string"}}
    ]
    server = MCPServer("t")
    provider = OpenAPIProvider(spec)
    provider.register(server)
    tool = server._tool_registry.get("op")
    assert len(tool.description) == _openapi._MAX_DESCRIPTION_CHARS
    q = provider._operations[0]["input_schema"]["properties"]["q"]["description"]
    assert len(q) == _openapi._MAX_DESCRIPTION_CHARS
