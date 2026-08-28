"""HTTP-level regression tests for engine MCP tools/call authentication.

Streamable HTTP executes ``tools/call`` inside the session task spawned at
``initialize`` time, so ASGI-middleware contextvars do not propagate there.
These tests reproduce the real wire flow (initialize -> notifications ->
tools/call with the same bearer token) to guard against that class of bug.
"""

from __future__ import annotations

import json
from hashlib import sha256

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.applications import Starlette

from app.agents.tools import ToolContext
from app.auth.models import User, UserApiToken
from app.database import Base
from app.mcp.engine import mount_engine_mcp
from app.projects.models import Project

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


def _sse_payload(text: str) -> dict:
    if "data: " in text:
        text = text.split("data: ", 1)[1].splitlines()[0]
    return json.loads(text)


@pytest.fixture
async def db_sessionmaker(tmp_path, monkeypatch):
    """Isolated sqlite DB plus patched app.database.async_session."""
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'mcp.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)

    import app.mcp.auth as auth_module
    import app.mcp.engine as engine_module

    # Patch the source binding: app.mcp.auth imported async_session by value.
    monkeypatch.setattr(auth_module, "async_session", maker)
    monkeypatch.setattr(engine_module, "async_session", maker)

    from app.config import get_config

    cfg = get_config()
    cfg.server.projects_dir = str(tmp_path / "projects")

    yield maker
    await engine.dispose()


async def _seed_user_and_project(maker, *, role: str = "admin", knowledge_api: bool = True) -> str:
    """Create a user + API token + one knowledge-API project; return raw token."""
    raw_token = "test_token_abc123"
    async with maker() as db:
        db.add(User(id=1, username="u1", password_hash="x", role=role))
        await db.flush()
        db.add(
            UserApiToken(
                user_id=1,
                token_hash=sha256(raw_token.encode()).hexdigest(),
            )
        )
        db.add(
            Project(
                id="p1",
                name="KB One",
                slug="kb-one",
                _disk_path="/tmp/does-not-matter",
                created_by=1,
                knowledge_api_enabled=knowledge_api,
            )
        )
        await db.commit()
    return raw_token


def _engine_app() -> Starlette:
    app = Starlette()
    mount_engine_mcp(app)
    return app


async def _handshake(client, token: str) -> str:
    resp = await client.post(
        "/mcp",
        json=INITIALIZE,
        headers={**JSON_HEADERS, "Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200, resp.text
    session_id = resp.headers.get("mcp-session-id")
    assert session_id
    await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        headers={**JSON_HEADERS, "mcp-session-id": session_id, "Authorization": f"Bearer {token}"},
    )
    return session_id


async def _call_tool(client, session_id: str, token: str, name: str, arguments: dict) -> dict:
    resp = await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
        headers={**JSON_HEADERS, "mcp-session-id": session_id, "Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200, resp.text
    return _sse_payload(resp.text)


class TestEngineToolsCallAuth:
    """tools/call must resolve the user from its own HTTP request."""

    @pytest.mark.asyncio
    async def test_tools_call_resolves_user_from_request(self, db_sessionmaker):
        from httpx import ASGITransport, AsyncClient

        token = await _seed_user_and_project(db_sessionmaker)
        app = _engine_app()
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                session_id = await _handshake(client, token)
                body = await _call_tool(client, session_id, token, "list_projects", {})
                assert body["result"]["isError"] is False, body
                text = body["result"]["content"][0]["text"]
                projects = json.loads(text)["projects"]
                assert [p["project"] for p in projects] == ["KB One"]

    @pytest.mark.asyncio
    async def test_tools_call_without_token_errors(self, db_sessionmaker):
        """Session task never sees middleware auth: no header -> explicit error."""
        from httpx import ASGITransport, AsyncClient

        await _seed_user_and_project(db_sessionmaker)
        app = _engine_app()
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                session_id = await _handshake(client, "test_token_abc123")
                resp = await client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_projects", "arguments": {}}},
                    headers={**JSON_HEADERS, "mcp-session-id": session_id},
                )
                # HTTP-level middleware still guards the POST itself.
                assert resp.status_code == 401

    @pytest.mark.asyncio
    async def test_ctx_provider_sees_user(self, db_sessionmaker):
        """engine_ctx_provider resolves via request fallback (unit-level)."""
        from types import SimpleNamespace

        from mcp.server.lowlevel.server import request_ctx

        token = await _seed_user_and_project(db_sessionmaker)
        fake_request = SimpleNamespace(
            headers={"authorization": f"Bearer {token}"}
        )
        fake_ctx = SimpleNamespace(request=fake_request)
        token_set = request_ctx.set(fake_ctx)
        try:
            from app.mcp.engine import engine_ctx_provider

            ctx = await engine_ctx_provider(None)
            assert isinstance(ctx, ToolContext)
        finally:
            request_ctx.reset(token_set)
