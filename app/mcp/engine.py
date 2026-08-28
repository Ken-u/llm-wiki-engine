"""MCP mount for the full engine (multi-project mode).

Tools accept an optional ``project`` argument (the project's display
``name``). A project is accessible over MCP when the user is a member
(admins see all) OR the project is public — ``knowledge_api_public`` or
bound to at least one public Agent — mirroring the Agent-side visibility
semantic (公开的就能扫到).

Authentication uses the engine user-token scheme (JWT or ``UserApiToken``,
see ``app.mcp.auth`` engine mode); the resolved ``User`` is stored in the
ASGI scope by ``BearerAuthMiddleware`` and read back here through a
contextvar set by a tiny ASGI shim around the MCP sub-app.
"""

from __future__ import annotations

import contextvars
import logging
from typing import Any

from sqlalchemy import select

from app.agents.service import get_ticket_project
from app.agents.tools import ToolContext, get_tool_definitions
from app.database import async_session
from app.mcp.adapter import mount_mcp_server
from app.mcp.auth import BearerAuthMiddleware, _engine_user_from_token
from app.projects.models import Project
from app.projects.service import check_membership

logger = logging.getLogger("app.mcp")

# Set by _UserScopeShim for the duration of each request.
current_user: contextvars.ContextVar[Any] = contextvars.ContextVar("mcp_user", default=None)


async def _resolve_project(db, project_name: str | None, user: Any = None) -> Project | None:
    """Resolve a project display name to a knowledge-base project.

    ``project_name=None`` selects the first accessible project (single-project
    convenience). With a ``user``, candidates are filtered by MCP access
    (membership OR public).
    """
    stmt = select(Project).where(Project.project_type != "case_library")
    if project_name:
        stmt = stmt.where(Project.name == project_name)
    stmt = stmt.order_by(Project.created_at)
    for project in (await db.execute(stmt)).scalars():
        if user is None or await _user_can_access(db, project, user):
            return project
    return None


async def _bound_to_public_agent(db, project_id: str) -> bool:
    """Project is bound to at least one Agent with ``is_public`` set."""
    from app.agents.models import Agent, AgentProject

    row = (
        await db.execute(
            select(AgentProject.id)
            .join(Agent, Agent.id == AgentProject.agent_id)
            .where(
                AgentProject.project_id == project_id,
                Agent.is_public == True,  # noqa: E712
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    return row is not None


async def _is_public(db, project: Project) -> bool:
    """Public = knowledge_api_public OR bound to a public Agent."""
    return bool(project.knowledge_api_public) or await _bound_to_public_agent(db, project.id)


async def _user_can_access(db, project: Project, user) -> bool:
    """Admin OR membership OR public (Agent-side semantic: 公开的就能扫到).

    Public-only tokens (admin-scoped external keys) ignore admin/membership
    entirely: public projects only.
    """
    if getattr(user, "mcp_public_only", False):
        return await _is_public(db, project)
    if user.role == "admin" or await _is_public(db, project):
        return True
    try:
        await check_membership(db, project.id, user)
        return True
    except Exception:
        return False


class _UserScopeShim:
    """Copy scope["user"] into the current_user contextvar for the request."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        token = current_user.set(scope.get("user"))
        try:
            await self.app(scope, receive, send)
        finally:
            current_user.reset(token)


async def _user_from_mcp_request() -> Any:
    """Resolve the user from the Authorization header of the current MCP request.

    Streamable HTTP executes ``tools/call`` inside the session task spawned
    at ``initialize`` time, so contextvars set by ASGI middleware
    (``current_user``) do not propagate there. The SDK attaches the
    originating HTTP request to each message (``request_ctx.request``), so
    the bearer token is re-resolved from its headers per call.
    """
    from mcp.server.lowlevel.server import request_ctx

    try:
        request = request_ctx.get().request
    except LookupError:
        return None
    if request is None:
        return None
    raw_token = (request.headers.get("authorization") or "").replace("Bearer ", "").strip()
    if not raw_token:
        return None
    return await _engine_user_from_token(raw_token)


async def _resolve_request_user() -> Any:
    """Current user: middleware contextvar first, then per-request fallback."""
    user = current_user.get()
    if user is None:
        user = await _user_from_mcp_request()
    return user


async def engine_ctx_provider(project_name: str | None) -> ToolContext:
    """Resolve the per-call ToolContext for the multi-project engine."""
    user = await _resolve_request_user()
    if user is None:
        raise PermissionError("MCP request has no authenticated user")

    async with async_session() as db:
        project = await _resolve_project(db, project_name, user)
        if project is None:
            raise LookupError(f"未找到可访问的知识库项目: {project_name or '(默认)'}")
        if not await _user_can_access(db, project, user):
            raise PermissionError(f"无权访问项目: {project.name}")

        # Rebind the ORM object to this session so lazy attributes resolve.
        ticket_project = await get_ticket_project(db, [project])

        return ToolContext(main_projects=[project], ticket_project=ticket_project)


async def list_knowledge_projects(db: Any, user: Any) -> list[dict[str, Any]]:
    """List knowledge-base projects visible to ``user`` over MCP (admin sees all).

    Visible = membership OR public (``knowledge_api_public`` or bound to a
    public Agent) — mirroring the Agent-side visibility semantic. The
    returned ``project`` value is the project display ``name``, the value
    MCP tools expect in their ``project`` argument.
    """
    rows = (
        await db.execute(
            select(Project).where(Project.project_type != "case_library").order_by(Project.created_at)
        )
    ).scalars().all()

    projects: list[dict[str, Any]] = []
    for project in rows:
        if not await _user_can_access(db, project, user):
            continue
        projects.append(
            {
                "project": project.name,
                "description": project.description,
                "public": await _is_public(db, project),
            }
        )
    return projects


LIST_PROJECTS_DESCRIPTION = (
    "列出当前用户可访问的知识库项目。"
    "返回每个项目的名称（用作其他工具的 project 参数）和描述。"
    "多项目场景下先调用本工具发现可用的 project 取值。"
)


async def _list_projects() -> dict[str, Any]:
    """MCP ``list_projects`` tool body."""
    user = await _resolve_request_user()
    if user is None:
        raise PermissionError("MCP request has no authenticated user")

    async with async_session() as db:
        return {"projects": await list_knowledge_projects(db, user)}


def _tool_catalog() -> list[dict[str, str]]:
    """Name/description pairs for every engine MCP tool (for /api/mcp/info)."""
    schema_ctx = ToolContext(main_projects=[], ticket_project=True)  # type: ignore[arg-type]
    tools = [
        {
            "name": definition["function"]["name"],
            "description": definition["function"].get("description", ""),
        }
        for definition in get_tool_definitions(schema_ctx)
    ]
    tools.append({"name": "list_projects", "description": LIST_PROJECTS_DESCRIPTION})
    return tools


def mount_engine_mcp(app: Any) -> None:
    """Mount the multi-project MCP server at /mcp (user API token auth)."""
    mount_mcp_server(
        app,
        "/mcp",
        "LLM Wiki Engine",
        engine_ctx_provider,
        multi_project=True,
        auth_middleware=lambda inner: _UserScopeShim(BearerAuthMiddleware(inner, "engine")),
        extra_tools=[
            {
                "name": "list_projects",
                "description": LIST_PROJECTS_DESCRIPTION,
                "inputSchema": {"type": "object", "properties": {}},
                "execute": _list_projects,
            }
        ],
    )

    # /api/mcp/info exists on FastAPI apps only (Starlette test apps lack .get).
    register = getattr(app, "get", None)
    if register is None:
        return

    from fastapi import Depends

    from app.auth.deps import get_current_user
    from app.database import get_db

    @register("/api/mcp/info", tags=["mcp"])
    async def mcp_info(
        user: Any = Depends(get_current_user),
        db: Any = Depends(get_db),
    ) -> dict[str, Any]:
        """Describe the mounted MCP server for the UI (endpoint/auth/projects/tools)."""
        return {
            "endpoint": "/mcp",
            "multi_project": True,
            "auth": "Bearer <用户 API Token 或登录 JWT>",
            "auth_hint": "在右上角「生成 API Token」获取；可见项目 = 你参与的项目，以及绑定了公开 Agent 的项目（与 Agent 侧公开语义一致）。",
            "projects": await list_knowledge_projects(db, user),
            "tools": _tool_catalog(),
        }
