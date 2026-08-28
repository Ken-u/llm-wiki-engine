"""MCP mount for the full engine (multi-project mode).

Tools accept an optional ``project`` argument (the project's
``knowledge_api_model_name``) which is resolved to a Project with
``knowledge_api_enabled`` set, then authorized via project membership —
mirroring ``app.openai_compat.router`` behavior for the ``/v1`` API.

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
from app.mcp.auth import BearerAuthMiddleware
from app.projects.models import Project
from app.projects.service import check_membership

logger = logging.getLogger("app.mcp")

# Set by _UserScopeShim for the duration of each request.
current_user: contextvars.ContextVar[Any] = contextvars.ContextVar("mcp_user", default=None)


async def _resolve_project(db, project_name: str | None) -> Project | None:
    """Resolve a knowledge model name to an enabled project.

    ``None`` selects the first enabled project (single-project convenience).
    """
    if not project_name:
        return (
            await db.execute(
                select(Project).where(
                    Project.knowledge_api_enabled == True,  # noqa: E712
                    Project.knowledge_api_model_name != "",
                )
            )
        ).scalars().first()
    return (
        await db.execute(
            select(Project).where(
                Project.knowledge_api_model_name == project_name,
                Project.knowledge_api_enabled == True,  # noqa: E712
            )
        )
    ).scalar_one_or_none()


async def _user_can_access(db, project: Project, user) -> bool:
    """Membership OR the project's knowledge API is marked public."""
    if user.role == "admin" or project.knowledge_api_public:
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


async def engine_ctx_provider(project_name: str | None) -> ToolContext:
    """Resolve the per-call ToolContext for the multi-project engine."""
    user = current_user.get()
    if user is None:
        raise PermissionError("MCP request has no authenticated user")

    async with async_session() as db:
        project = await _resolve_project(db, project_name)
        if project is None:
            raise LookupError(f"未找到启用了知识 API 的项目: {project_name or '(默认)'}")
        if not await _user_can_access(db, project, user):
            raise PermissionError(f"无权访问项目: {project.knowledge_api_model_name or project.id}")

        # Rebind the ORM object to this session so lazy attributes resolve.
        ticket_project = await get_ticket_project(db, [project])

        return ToolContext(main_projects=[project], ticket_project=ticket_project)


async def list_knowledge_projects(db: Any, user: Any) -> list[dict[str, Any]]:
    """List knowledge-API projects visible to ``user`` (admin sees all).

    Mirrors ``/v1/models``: only projects with ``knowledge_api_enabled`` and a
    non-empty model name, filtered to projects the user can access
    (membership OR ``knowledge_api_public``).
    """
    rows = (
        await db.execute(
            select(Project).where(
                Project.knowledge_api_enabled == True,  # noqa: E712
                Project.knowledge_api_model_name != "",
            )
        )
    ).scalars().all()

    projects: list[dict[str, Any]] = []
    for project in rows:
        if not await _user_can_access(db, project, user):
            continue
        projects.append(
            {
                "project": project.knowledge_api_model_name,
                "name": project.name,
                "description": project.description,
                "public": project.knowledge_api_public,
            }
        )
    return projects


LIST_PROJECTS_DESCRIPTION = (
    "列出当前用户可访问的、启用了知识 API 的项目。"
    "返回每个项目的 knowledge_api_model_name（用作其他工具的 project 参数）、名称和描述。"
    "多项目场景下先调用本工具发现可用的 project 取值。"
)


async def _list_projects() -> dict[str, Any]:
    """MCP ``list_projects`` tool body."""
    user = current_user.get()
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
    from fastapi import Depends

    from app.auth.deps import get_current_user
    from app.database import get_db

    @app.get("/api/mcp/info", tags=["mcp"])
    async def mcp_info(
        user: Any = Depends(get_current_user),
        db: Any = Depends(get_db),
    ) -> dict[str, Any]:
        """Describe the mounted MCP server for the UI (endpoint/auth/projects/tools)."""
        return {
            "endpoint": "/mcp",
            "multi_project": True,
            "auth": "Bearer <用户 API Token 或登录 JWT>",
            "auth_hint": "在右上角「生成 API Token」获取；管理员或项目成员可访问对应项目，标记为 public 的项目对所有登录用户开放。",
            "projects": await list_knowledge_projects(db, user),
            "tools": _tool_catalog(),
        }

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
