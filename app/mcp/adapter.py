"""MCP server adapter exposing agent tools over the Model Context Protocol.

This is a thin translation layer: tool schemas come from
``app.agents.tools.get_tool_definitions`` (OpenAI function format converted to
MCP inputSchema) and every tool call is dispatched to the existing
``execute_tool``. Core tool implementations are shared verbatim with the chat
APIs; the MCP layer adds protocol framing and per-request context resolution
only.

Multi-project mode (full engine): an optional ``project`` argument (the
project's ``knowledge_api_model_name``) is injected into every tool schema and
forwarded to the ``ctx_provider`` so it can resolve and authorize the project.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.tools.base import Tool
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import ValidationError
from starlette.types import Receive, Scope, Send

from app.agents.tools import ToolContext, execute_tool, get_tool_definitions

# Provider resolves the ToolContext for each tool call. In multi-project mode
# it receives the ``project`` argument supplied by the MCP client.
ContextProvider = Callable[[str | None], Awaitable[ToolContext]]

PROJECT_ARG_SCHEMA: dict[str, Any] = {
    "type": "string",
    "description": "知识库模型名（project 的 knowledge_api_model_name）。不传时使用默认知识库。",
}


def _convert_definitions(ctx: ToolContext, *, multi_project: bool) -> list[dict[str, Any]]:
    """Convert OpenAI function-format definitions to MCP tool dicts."""
    tools: list[dict[str, Any]] = []
    for definition in get_tool_definitions(ctx):
        function = definition["function"]
        schema = json.loads(json.dumps(function.get("parameters", {"type": "object", "properties": {}})))
        if multi_project:
            properties = schema.setdefault("properties", {})
            properties.setdefault("project", dict(PROJECT_ARG_SCHEMA))
        tools.append(
            {
                "name": function["name"],
                "description": function.get("description", ""),
                "inputSchema": schema,
            }
        )
    return tools


def build_mcp_server(
    title: str,
    ctx_provider: ContextProvider,
    *,
    multi_project: bool = False,
    extra_tools: list[dict[str, Any]] | None = None,
) -> FastMCP:
    """Build a FastMCP server whose tools mirror the agent toolchain.

    ``ctx_provider`` is invoked per tool call so dynamic state (per-request
    project resolution in the full engine) stays fresh. ``multi_project``
    injects the optional ``project`` argument into every tool schema.
    ``extra_tools`` registers additional host-provided tools (same dict shape
    as ``_convert_definitions`` output: name / description / inputSchema plus
    an ``execute`` coroutine taking the flat keyword arguments).
    """

    # Schema-only context: ticket tools are always listed so the toolset is
    # stable; when no case library is available, execute_tool returns an
    # explicit error dict for those tools.
    schema_ctx = ToolContext(main_projects=[], ticket_project=True)  # type: ignore[arg-type]

    # streamable_http_path defaults to "/mcp"; since hosts mount the ASGI
    # sub-app at /mcp themselves, serve it at the sub-app root to avoid
    # a /mcp/mcp double prefix. DNS rebinding protection is disabled: the
    # outer app already authenticates every request and local/loopback
    # access uses arbitrary Host headers (e.g. 127.0.0.1:port).
    mcp = FastMCP(
        title,
        streamable_http_path="/",
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    definitions = _convert_definitions(schema_ctx, multi_project=multi_project)

    for definition in definitions:
        tool_name = definition["name"]
        schema_properties: list[str] = list(definition["inputSchema"].get("properties", {}).keys())

        # Factory binds tool_name per iteration (closure over loop variable
        # would dispatch every tool to the last-registered name). The handler
        # signature mirrors the tool schema so FastMCP validates flat
        # arguments (the way MCP clients send them) into named params.
        def _make_handler(bound_name: str, param_names: list[str]):
            async def _dispatch(**kwargs: Any) -> str:
                payload = {k: v for k, v in kwargs.items() if v is not None}
                project_name = payload.pop("project", None) if multi_project else None
                ctx = await ctx_provider(project_name)
                result = await execute_tool(bound_name, payload, ctx)
                return json.dumps(result, ensure_ascii=False, default=str)

            # Build an async wrapper whose signature mirrors the schema so
            # client arguments map to named parameters.
            import inspect as _inspect

            params = ", ".join(f"{name}: Any = None" for name in param_names)
            namespace: dict[str, Any] = {"Any": Any, "_dispatch": _dispatch}
            exec(
                f"async def _wrapper({params}):\n"
                f"    return await _dispatch(**{{k: v for k, v in locals().items() if k != '_dispatch'}})",
                namespace,
            )
            wrapper = namespace["_wrapper"]
            wrapper.__name__ = bound_name
            return wrapper

        try:
            # from_function derives the validation schema from the mirrored
            # signature; the real schema is the converted definition.
            tool = Tool.from_function(
                _make_handler(tool_name, schema_properties), name=tool_name, description=definition["description"]
            )
            tool.parameters = definition["inputSchema"]
        except ValidationError as exc:  # pragma: no cover - schema mismatch guard
            raise RuntimeError(f"Failed to register MCP tool {tool_name}: {exc}") from exc

        mcp._tool_manager._tools[tool_name] = tool

    for extra in extra_tools or []:
        execute = extra["execute"]

        def _make_extra_handler(bound_execute=execute):
            async def _dispatch() -> str:
                result = await bound_execute()
                return json.dumps(result, ensure_ascii=False, default=str)

            return _dispatch

        tool = Tool.from_function(
            _make_extra_handler(), name=extra["name"], description=extra["description"]
        )
        tool.parameters = extra["inputSchema"]
        mcp._tool_manager._tools[extra["name"]] = tool

    return mcp


class _RootPathFixASGI:
    """Normalize the MCP mount path before Starlette's slash redirect.

    A request to exactly ``/mcp`` does not produce a full match on
    ``Mount("/mcp")``'s inner ``Route("/")`` (route path becomes ``""``), so
    Starlette's ``redirect_slashes`` replies with a 307 to ``/mcp/`` which MCP
    clients do not follow. This middleware rewrites ``""`` to ``"/"`` after
    prefix stripping. It must run inside the Mount (prefix already stripped).
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") == "":
            scope = dict(scope)
            scope["path"] = "/"
        await self.app(scope, receive, send)


class MountPathRewriteMiddleware:
    """Host-level ASGI middleware rewriting ``<path>`` → ``<path>/``.

    Pure-ASGI middleware runs before the host router, so the Mount sees the
    trailing-slash form it fully matches, avoiding the router's 307 redirect
    for the exact path MCP clients POST to.
    """

    def __init__(self, app: Any, prefix: str) -> None:
        self.app = app
        self.prefix = prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") == self.prefix:
            scope = dict(scope)
            scope["path"] = self.prefix + "/"
        await self.app(scope, receive, send)


def mount_mcp_server(
    app: Any,
    path: str,
    title: str,
    ctx_provider: ContextProvider,
    *,
    multi_project: bool = False,
    auth_middleware: Any | None = None,
    extra_tools: list[dict[str, Any]] | None = None,
) -> None:
    """Build the MCP server and mount it on ``app`` at ``path``.

    ``auth_middleware`` optionally wraps the MCP ASGI app (e.g.
    ``BearerAuthMiddleware``); FastAPI dependencies do not reach mounted
    sub-apps. The MCP session manager needs a lifespan to run; mounted
    Starlette sub-apps never receive lifespan events, so this wires the
    session manager into the host app's lifespan automatically.
    """
    from contextlib import asynccontextmanager

    server = build_mcp_server(title, ctx_provider, multi_project=multi_project, extra_tools=extra_tools)
    sub_app = server.streamable_http_app()
    if auth_middleware is not None:
        sub_app = auth_middleware(sub_app)
    session_manager = server.session_manager

    host_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def combined_lifespan(_app: Any):
        # session_manager.run() refuses a second call even after a clean
        # shutdown (its `_has_started` flag is never reset). Tests re-enter
        # the lifespan repeatedly, so track our own "ever started" flag and
        # skip re-running the manager.
        if session_manager._has_started:  # noqa: SLF001
            async with host_lifespan(app):
                yield
        else:
            async with session_manager.run():
                async with host_lifespan(app):
                    yield

    app.router.lifespan_context = combined_lifespan
    # Order matters: MountPathRewriteMiddleware must be host-level (before
    # routing) to avoid the 307; _RootPathFixASGI guards the sub-app itself.
    if hasattr(app, "user_middleware"):
        app.add_middleware(MountPathRewriteMiddleware, prefix=path)
    app.mount(path, _RootPathFixASGI(sub_app))
