"""Tests for MCP project visibility (Agent-side public semantic)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.agents.models import Agent, AgentProject
from app.database import Base
from app.mcp.engine import _resolve_project, _user_can_access, list_knowledge_projects
from app.projects.models import Project, ProjectMember


@pytest.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    async with maker() as session:
        yield session
    await engine.dispose()


def _user(role: str = "member", user_id: int = 1):
    return SimpleNamespace(role=role, id=user_id)


def _project(public: bool = False, project_id: str = "p1") -> Project:
    # Not a persisted row; only flag attributes are read by _user_can_access.
    return Project(
        id=project_id,
        name="P",
        slug=project_id,
        knowledge_api_enabled=True,
        knowledge_api_model_name="kb-x",
        knowledge_api_public=public,
    )


class TestUserCanAccess:
    @pytest.mark.asyncio
    async def test_public_project_allows_non_member(self, db):
        project = _project(public=True)
        assert await _user_can_access(db, project, _user()) is True

    @pytest.mark.asyncio
    async def test_private_project_rejects_non_member(self, db):
        project = _project(public=False)
        assert await _user_can_access(db, project, _user()) is False

    @pytest.mark.asyncio
    async def test_admin_always_allowed(self, db):
        project = _project(public=False)
        assert await _user_can_access(db, project, _user(role="admin")) is True

    @pytest.mark.asyncio
    async def test_member_allowed_on_private_project(self, db):
        project = _project(public=False)
        db.add(ProjectMember(project_id="p1", user_id=1, role="editor"))
        await db.commit()
        assert await _user_can_access(db, project, _user()) is True


async def _seed_visibility_fixture(maker):
    """Three KB projects: one member-bound, one bound to a public Agent, one private."""
    async with maker() as db:
        db.add(Project(id="mine", name="Mine", slug="mine", project_type="knowledge_base", created_by=1))
        db.add(Project(id="via-agent", name="ViaAgent", slug="via-agent", project_type="knowledge_base", created_by=1))
        db.add(Project(id="secret", name="Secret", slug="secret", project_type="knowledge_base", created_by=1))
        db.add(Project(id="cases", name="Cases", slug="cases", project_type="case_library", created_by=1))
        db.add(ProjectMember(project_id="mine", user_id=1, role="editor"))
        db.add(Agent(id="a1", name="pub", is_public=True, created_by=1))
        db.add(Agent(id="a2", name="priv", is_public=False, created_by=1))
        db.add(AgentProject(agent_id="a1", project_id="via-agent"))
        db.add(AgentProject(agent_id="a2", project_id="secret"))
        await db.commit()


@pytest.fixture
async def visibility_db(tmp_path):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    await _seed_visibility_fixture(maker)
    async with maker() as session:
        yield session
    await engine.dispose()


class TestAgentVisibilitySemantic:
    """MCP visibility = membership ∪ projects bound to public Agents."""

    @pytest.mark.asyncio
    async def test_public_agent_project_visible_to_non_member(self, visibility_db):
        project = await visibility_db.get(Project, "via-agent")
        assert project is not None
        assert await _user_can_access(visibility_db, project, _user()) is True

    @pytest.mark.asyncio
    async def test_private_agent_project_not_visible(self, visibility_db):
        project = await visibility_db.get(Project, "secret")
        assert project is not None
        assert await _user_can_access(visibility_db, project, _user()) is False

    @pytest.mark.asyncio
    async def test_list_includes_member_and_public_agent_projects(self, visibility_db):
        names = [p["project"] for p in await list_knowledge_projects(visibility_db, _user())]
        assert names == ["Mine", "ViaAgent"]

    @pytest.mark.asyncio
    async def test_admin_sees_all_knowledge_projects(self, visibility_db):
        names = [p["project"] for p in await list_knowledge_projects(visibility_db, _user(role="admin"))]
        assert names == ["Mine", "ViaAgent", "Secret"]

    @pytest.mark.asyncio
    async def test_case_library_never_listed(self, visibility_db):
        names = [p["project"] for p in await list_knowledge_projects(visibility_db, _user(role="admin"))]
        assert "Cases" not in names

    @pytest.mark.asyncio
    async def test_resolve_default_picks_first_accessible(self, visibility_db):
        project = await _resolve_project(visibility_db, None, _user())
        assert project is not None
        assert project.name in {"Mine", "ViaAgent"}

    @pytest.mark.asyncio
    async def test_resolve_default_respects_access(self, visibility_db):
        project = await _resolve_project(visibility_db, None, _user(user_id=99))
        assert project is not None
        assert project.name == "ViaAgent"  # only the public-Agent project

    @pytest.mark.asyncio
    async def test_resolve_unknown_name_returns_none(self, visibility_db):
        assert await _resolve_project(visibility_db, "nope", _user()) is None

    @pytest.mark.asyncio
    async def test_no_knowledge_api_flag_required(self, visibility_db):
        """knowledge_api_enabled is no longer a gate for MCP access."""
        project = await visibility_db.get(Project, "mine")
        assert project is not None
        assert project.knowledge_api_enabled is False
        assert await _user_can_access(visibility_db, project, _user()) is True
