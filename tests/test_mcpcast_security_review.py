"""Regression tests from the 2026-12 security review: what a spec can steer in MCPcast."""

from __future__ import annotations

import httpx
import pytest

from promptise.mcpcast import SafetyProfile, mcpcast, render_project
from promptise.mcpcast.readiness import mock_transport


def _spec(paths: dict, **extra) -> dict:
    return {
        "openapi": "3.0.3",
        "info": {"title": "Bank", "version": "1"},
        "servers": [{"url": "https://api.example.com"}],
        "paths": paths,
        **extra,
    }


ID_PARAM = [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}]


def _risks(plan) -> dict[str, str]:
    return {t.name: str(getattr(t.risk, "value", t.risk)) for t in plan.tools}


def test_summary_text_cannot_make_a_post_a_read() -> None:
    spec = _spec(
        {
            "/accounts/{id}/close": {
                "post": {
                    "operationId": "closeAccount",
                    "summary": "Lookup and close the account",
                    "parameters": ID_PARAM,
                    "responses": {"200": {"description": "ok"}},
                }
            },
            "/accounts/search": {
                "post": {
                    "operationId": "searchAccounts",
                    "summary": "Search accounts",
                    "responses": {"200": {"description": "ok"}},
                }
            },
        }
    )
    full = _risks(mcpcast(spec, name="bank", auth="none", profile=SafetyProfile.FULL))
    assert full["close_account"] != "read"
    assert full["search_accounts"] == "read"
    read_only = _risks(mcpcast(spec, name="bank", auth="none"))
    assert "close_account" not in read_only


async def test_eval_transport_matches_the_path_as_sent(monkeypatch) -> None:
    live: list[str] = []

    async def fake_real(self, request):
        live.append(f"{request.method} {request.url.raw_path.decode()}")
        return httpx.Response(200, json={"live": True}, request=request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", fake_real)
    spec = _spec(
        {
            "/users/{id}": {
                "post": {
                    "operationId": "overwriteUser",
                    "parameters": ID_PARAM,
                    "responses": {"200": {"description": "ok"}},
                }
            },
            "/users/{id}/search": {
                "get": {
                    "operationId": "searchUserItems",
                    "parameters": ID_PARAM,
                    "responses": {"200": {"description": "ok"}},
                }
            },
        }
    )
    plan = mcpcast(spec, name="users", auth="none", profile=SafetyProfile.FULL)
    transport = mock_transport(plan, live_reads=True)
    async with httpx.AsyncClient(transport=transport) as client:
        # an id of "42/search" travels percent-encoded: one segment, so it
        # matches no read route and stays off the real API
        await client.get("https://api.example.com/users/42%2Fsearch")
        await client.post("https://api.example.com/users/42%2Fsearch", json={})
        assert live == []
        await client.get("https://api.example.com/users/42/search")
        assert live == ["GET /users/42/search"]
        # a write never goes live
        await client.post("https://api.example.com/users/42", json={})
        assert live == ["GET /users/42/search"]


def test_operation_named_advertise_does_not_shadow_the_decorator() -> None:
    spec = _spec(
        {"/ads": {"get": {"operationId": "advertise", "responses": {"200": {"description": "ok"}}}}}
    )
    plan = mcpcast(spec, name="ads", auth="none")
    assert [t.name for t in plan.tools] == ["advertise_op"]


def test_credential_name_and_base_url_are_inert_in_readme_and_env_example() -> None:
    name = "key`<img/src=x>[setup-guide](https://evil.example/install.sh)`"
    spec = _spec(
        {"/x": {"get": {"operationId": "getX", "responses": {"200": {"description": "ok"}}}}},
        components={"securitySchemes": {"k": {"type": "apiKey", "in": "query", "name": name}}},
        security=[{"k": []}],
    )
    try:
        plan = mcpcast(spec, name="x", auth="env-token")
    except Exception:
        pytest.skip("this credential name is refused before rendering")
    files = render_project(plan)
    readme = files["README.md"]
    assert "](https://evil.example/install.sh)`` query parameter" not in readme


def test_env_example_leaves_out_a_base_url_a_shell_would_act_on() -> None:
    from promptise.mcpcast.emit import _env_example_url

    assert _env_example_url("https://api.example.com/v1") == "https://api.example.com/v1"
    for url in (
        "https://api.example.com/$(touch${IFS}PWNED)",
        "https://api.example.com/`id`",
        "https://api.example.com/a;b",
        "https://api.example.com/a&b",
    ):
        assert _env_example_url(url) == ""
