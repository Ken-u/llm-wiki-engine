"""ASGI bearer-token auth for the mounted MCP sub-app.

FastAPI dependencies do not apply to mounted ASGI sub-apps, so the MCP app is
wrapped in this middleware instead. Two modes:

- ``runtime``: compares the bearer token against the runtime static API key
  (``get_runtime_config().server.api_key``). Unauthenticated access when no
  key is configured, matching ``require_runtime_api_key``.
- ``engine``: resolves the bearer token as a user API token (``UserApiToken``)
  and stores the authenticated ``User`` in the ASGI scope under ``"user"``,
  mirroring ``app.auth.deps.get_current_user``.
"""

from __future__ import annotations

from typing import Any, Literal

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.auth.deps import _decode_token, hash_api_token
from app.database import async_session

MCPAuthMode = Literal["runtime", "engine"]


def _public_only_view(user: Any) -> Any:
    """Return ``user`` tagged as public-only (attribute on the ORM instance)."""
    setattr(user, "mcp_public_only", True)
    return user


async def _engine_user_from_token(raw_token: str) -> Any:
    """Resolve a User from a JWT or API token; return None if invalid."""
    from sqlalchemy import or_, select

    from app.auth.deps import get_db  # noqa: F401  (import guard)
    from app.auth.models import User, UserApiToken

    user: User | None = None
    try:
        user_id = _decode_token(raw_token)
        async with async_session() as db:
            user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    except Exception:
        user = None

    if user is not None:
        return user

    async with async_session() as db:
        token_hash = hash_api_token(raw_token)
        row = (
            await db.execute(
                select(UserApiToken).where(
                    or_(
                        UserApiToken.token_hash == token_hash,
                        UserApiToken.public_token_hash == token_hash,
                    )
                )
            )
        ).scalar_one_or_none()
        if row is None:
            return None
        user = (await db.execute(select(User).where(User.id == row.user_id))).scalar_one_or_none()
        if user is not None and row.public_token_hash == token_hash:
            user = _public_only_view(user)
        return user


class BearerAuthMiddleware:
    """Wrap an ASGI app with bearer-token authentication."""

    def __init__(self, app: ASGIApp, mode: MCPAuthMode) -> None:
        self.app = app
        self.mode = mode

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            request = Request(scope)
            raw_token = (request.headers.get("authorization") or "").replace("Bearer ", "").strip()

            if self.mode == "runtime":
                from app.runtime.config import get_runtime_config

                api_key = get_runtime_config().server.api_key
                if api_key and raw_token != api_key:
                    await self._reject(send)
                    return
            else:  # engine
                user = await _engine_user_from_token(raw_token) if raw_token else None
                if user is None:
                    await self._reject(send)
                    return
                scope["user"] = user

        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(send: Send) -> None:
        response = JSONResponse({"error": "Unauthorized"}, status_code=401)
        await response(scope={"type": "http"}, receive=_null_receive, send=send)


async def _null_receive() -> dict[str, Any]:
    return {"type": "http.request", "body": b""}
