"""Aggregate Agent for parent projects.

A parent project that has been split into sub-projects keeps an Agent bound to
**all** of its sub-projects, so the parent project's chat / search / knowledge
API can answer questions across every module without manual configuration.
"""

from __future__ import annotations

import logging
import uuid

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.models import Agent, AgentProject
from app.projects.models import Project

logger = logging.getLogger(__name__)

AGGREGATE_AGENT_PROMPT = (
    "你是一个跨模块的知识问答助手。当前知识库按模块拆分成了多个子项目，"
    "工具会在所有子项目的 wiki 中检索。\n\n"
    "策略：\n"
    "- 使用 search_wiki 搜索相关内容，结果会标注来自哪个模块（project_name）\n"
    "- 需要读取全文时调用 read_wiki_page；若返回 ambiguous，请从候选项目中选定一个再读\n"
    "- 回答时说明信息来自哪个模块，使用 [[page-name]] 引用页面\n"
    "- 多个模块的信息可以综合回答；没有找到就如实说明"
)


async def query_projects(db: AsyncSession, project: Project) -> list[Project]:
    """Projects that should answer queries for ``project``.

    Top-level project with sub-projects -> its sub-projects (each has its own
    wiki). Otherwise the project itself.
    """
    children = list(
        (
            await db.execute(
                select(Project)
                .where(Project.parent_project_id == project.id)
                .order_by(Project.created_at.asc())
            )
        ).scalars().all()
    )
    if children:
        return children
    return [project]


async def get_aggregate_agent(db: AsyncSession, project: Project) -> Agent | None:
    agent_id = getattr(project, "aggregate_agent_id", None)
    if not agent_id:
        return None
    return (
        await db.execute(select(Agent).where(Agent.id == agent_id))
    ).scalar_one_or_none()


async def sync_aggregate_agent(
    db: AsyncSession,
    project: Project,
    *,
    user_id: int,
    recreate: bool = False,
) -> Agent | None:
    """Create or refresh the parent project's aggregate Agent.

    Bound to every sub-project of ``project``. Idempotent: existing bindings are
    kept, new sub-projects are added, removed ones are dropped. Returns None
    when the project has no sub-projects.
    """
    children = await query_projects(db, project)
    if children and children[0].id == project.id:
        # No sub-projects -> nothing to aggregate.
        return None

    agent = None if recreate else await get_aggregate_agent(db, project)
    if agent is None:
        agent = Agent(
            id=uuid.uuid4().hex,
            name=f"{project.name} 聚合问答",
            description=f"项目「{project.name}」的聚合检索 Agent（自动创建，覆盖全部子项目）",
            system_prompt=AGGREGATE_AGENT_PROMPT,
            is_public=False,
            require_api_key=False,
            max_tool_calls=20,
            debug_result_limit=2000,
            tool_labels="{}",
            api_key_hash=None,
            created_by=user_id,
        )
        db.add(agent)
        project.aggregate_agent_id = agent.id
        await db.flush()

    wanted = {child.id for child in children}
    existing = set(
        (
            await db.execute(
                select(AgentProject.project_id).where(AgentProject.agent_id == agent.id)
            )
        ).scalars().all()
    )

    for project_id in wanted - existing:
        db.add(AgentProject(agent_id=agent.id, project_id=project_id))
    stale = existing - wanted
    if stale:
        await db.execute(
            delete(AgentProject).where(
                AgentProject.agent_id == agent.id,
                AgentProject.project_id.in_(stale),
            )
        )

    await db.commit()
    await db.refresh(agent)
    logger.info(
        "Aggregate agent %s synced for project %s (%d sub-projects)",
        agent.id,
        project.id,
        len(wanted),
    )
    return agent


async def aggregate_agent_owner_project(db: AsyncSession, agent_id: str) -> Project | None:
    """Return the project whose aggregate agent this is (None if not aggregate)."""
    return (
        await db.execute(select(Project).where(Project.aggregate_agent_id == agent_id))
    ).scalar_one_or_none()
