"""Tests for the MCP server adapter (runtime + engine modes)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from starlette.applications import Starlette
from starlette.routing import Mount

from app.agents.tools import ToolContext
from app.mcp.adapter import build_mcp_server, mount_mcp_server
from app.mcp.auth import BearerAuthMiddleware

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
JSON_HEADERS = {"Accept": "application/json, text/event-stream"}


def _fake_project(path: str = "/tmp/nonexistent-kb") -> SimpleNamespace:
    return SimpleNamespace(disk_path=path)


class _CapturingProvider:
    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx
        self.calls: list[str | None] = []

    async def __call__(self, project_name: str | None) -> ToolContext:
        self.calls.append(project_name)
        return self.ctx


async def _handshake(client: AsyncClient) -> str:
    resp = await client.post("/mcp", json=INITIALIZE, headers=JSON_HEADERS)
    assert resp.status_code == 200
    session_id = resp.headers.get("mcp-session-id")
    assert session_id, "missing mcp-session-id"
    await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers={**JSON_HEADERS, "mcp-session-id": session_id},
    )
    return session_id


def _payload(resp_json_or_sse: str) -> dict:
    text = resp_json_or_sse
    if "data: " in text:
        text = text.split("data: ", 1)[1].splitlines()[0]
    return json.loads(text)


@pytest.fixture
def provider() -> _CapturingProvider:
    return _CapturingProvider(
        ToolContext(main_projects=[_fake_project()], ticket_project=None)
    )


def _runtime_app(provider: _CapturingProvider, api_key: str | None = None, monkeypatch=None):
    from app.runtime import config as runtime_config

    settings = runtime_config.RuntimeSettings()
    settings.server.api_key = api_key or ""
    if monkeypatch is not None:
        # Auto-restored after each test; a bare assignment would leak into
        # other test modules that rely on the real config loader.
        monkeypatch.setattr(runtime_config, "get_runtime_config", lambda: settings)
    else:
        runtime_config.get_runtime_config = lambda: settings  # type: ignore[assignment]

    app = Starlette()
    mount_mcp_server(
        app,
        "/mcp",
        "test",
        provider,
        multi_project=False,
        auth_middleware=lambda inner: BearerAuthMiddleware(inner, "runtime"),
    )
    return app


@asynccontextmanager
async def _lifespan_client(app):
    """AsyncClient that also runs the ASGI lifespan (MCP session manager)."""
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


class TestToolRegistration:
    """Schema conversion exposes all 8 agent tools with correct parameters."""

    async def test_lists_all_eight_tools(self, provider):
        server = build_mcp_server("test", provider, multi_project=False)
        tools = await server.list_tools()
        names = {t.name for t in tools}
        assert names == {
            "search_wiki",
            "read_wiki_page",
            "get_wiki_index",
            "get_project_purpose",
            "read_raw",
            "grep_raw",
            "search_ticket_cases",
            "read_ticket_case",
        }

    async def test_multi_project_injects_project_arg(self, provider):
        server = build_mcp_server("test", provider, multi_project=True)
        tools = {t.name: t for t in await server.list_tools()}
        assert "project" in tools["search_wiki"].inputSchema["properties"]
        assert "project" in tools["grep_raw"].inputSchema["properties"]

    async def test_single_project_has_no_project_arg(self, provider):
        server = build_mcp_server("test", provider, multi_project=False)
        tools = {t.name: t for t in await server.list_tools()}
        assert "project" not in tools["search_wiki"].inputSchema["properties"]


class TestToolDispatch:
    """Calls are forwarded to execute_tool with the provided context."""

    async def test_dispatches_with_flat_arguments(self, provider):
        server = build_mcp_server("test", provider, multi_project=False)
        result = await server.call_tool("get_wiki_index", {})
        blocks = result[0] if isinstance(result, tuple) else result
        payload = json.loads(blocks[0].text)
        assert payload["source_type"] == "wiki"

    async def test_project_argument_forwarded_in_multi_mode(self):
        provider = _CapturingProvider(ToolContext(main_projects=[], ticket_project=None))
        server = build_mcp_server("test", provider, multi_project=True)
        await server.call_tool("search_wiki", {"query": "x", "project": "kb-demo"})
        assert provider.calls[-1] == "kb-demo"

    async def test_no_project_argument_passes_none(self, provider):
        server = build_mcp_server("test", provider, multi_project=True)
        await server.call_tool("search_wiki", {"query": "x"})
        assert provider.calls[-1] is None


class TestRuntimeAuthAndProtocol:
    """Runtime mode: static API key via bearer token, streamable HTTP works."""

    @pytest.fixture
    def app(self, provider, monkeypatch):
        return _runtime_app(provider, monkeypatch=monkeypatch)

    @pytest.mark.asyncio
    async def test_initialize_and_tools_list(self, app, provider):
        async with _lifespan_client(app) as client:
            session_id = await _handshake(client)
            resp = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                headers={**JSON_HEADERS, "mcp-session-id": session_id},
            )
            assert resp.status_code == 200
            body = _payload(resp.text)
            names = [t["name"] for t in body["result"]["tools"]]
            assert "search_wiki" in names

    @pytest.mark.asyncio
    async def test_exact_path_no_redirect(self, app):
        async with _lifespan_client(app) as client:
            resp = await client.post("/mcp", json=INITIALIZE, headers=JSON_HEADERS)
            assert resp.status_code == 200
            assert resp.history == []  # no 307 redirect

    @pytest.mark.asyncio
    async def test_no_key_allows_all(self, provider, monkeypatch):
        app = _runtime_app(provider, api_key="", monkeypatch=monkeypatch)
        async with _lifespan_client(app) as client:
            resp = await client.post("/mcp", json=INITIALIZE, headers=JSON_HEADERS)
            assert resp.status_code == 200

    @pytest.mark.asyncio
    async def test_wrong_key_rejected(self, provider, monkeypatch):
        app = _runtime_app(provider, api_key="secret", monkeypatch=monkeypatch)
        async with _lifespan_client(app) as client:
            resp = await client.post(
                "/mcp", json=INITIALIZE, headers={**JSON_HEADERS, "Authorization": "Bearer wrong"}
            )
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_correct_key_accepted(self, provider, monkeypatch):
        app = _runtime_app(provider, api_key="secret", monkeypatch=monkeypatch)
        async with _lifespan_client(app) as client:
            resp = await client.post(
                "/mcp", json=INITIALIZE, headers={**JSON_HEADERS, "Authorization": "Bearer secret"}
            )
            assert resp.status_code == 200


class TestEngineAuth:
    """Engine mode: user tokens required, 401 without valid credentials."""

    @pytest.fixture
    def app(self, provider):
        app = Starlette()
        mount_mcp_server(
            app,
            "/mcp",
            "test",
            provider,
            multi_project=True,
            auth_middleware=lambda inner: BearerAuthMiddleware(inner, "engine"),
        )
        return app

    @pytest.mark.asyncio
    async def test_missing_token_rejected(self, app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/mcp", json=INITIALIZE, headers=JSON_HEADERS)
            assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_token_rejected(self, app, monkeypatch):
        async def _async_none(raw):
            return None

        monkeypatch.setattr("app.mcp.auth._engine_user_from_token", _async_none)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/mcp", json=INITIALIZE, headers={**JSON_HEADERS, "Authorization": "Bearer bad"}
            )
            assert resp.status_code == 401


class TestListProjectsTool:
    """list_projects extra tool: registration and execution."""

    async def test_registered_and_executes(self):
        async def fake_execute():
            return {"projects": [{"project": "kb-a", "name": "A", "description": ""}]}

        async def provider(project_name=None):
            return ToolContext(main_projects=[], ticket_project=None)

        server = build_mcp_server(
            "test",
            provider,
            multi_project=True,
            extra_tools=[
                {
                    "name": "list_projects",
                    "description": "list projects",
                    "inputSchema": {"type": "object", "properties": {}},
                    "execute": fake_execute,
                }
            ],
        )
        names = [t.name for t in await server.list_tools()]
        assert "list_projects" in names
        blocks, _ = await server.call_tool("list_projects", {})
        payload = json.loads(blocks[0].text)
        assert payload["projects"][0]["project"] == "kb-a"

    async def test_extra_tool_not_in_runtime_mode_by_default(self, provider):
        server = build_mcp_server("test", provider, multi_project=False)
        names = [t.name for t in await server.list_tools()]
        assert "list_projects" not in names
