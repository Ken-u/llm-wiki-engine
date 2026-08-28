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


class TestPublicOnlyToken:
    """Admin-scoped public-only tokens: public projects only, nothing else."""

    @pytest.mark.asyncio
    async def test_public_only_admin_sees_only_public(self, visibility_db):
        admin = SimpleNamespace(role="admin", id=1, mcp_public_only=True)
        mine = await visibility_db.get(Project, "mine")
        via_agent = await visibility_db.get(Project, "via-agent")
        secret = await visibility_db.get(Project, "secret")
        assert mine is not None and via_agent is not None and secret is not None
        # member-owned project invisible despite admin role + membership
        assert await _user_can_access(visibility_db, mine, admin) is False
        assert await _user_can_access(visibility_db, via_agent, admin) is True
        assert await _user_can_access(visibility_db, secret, admin) is False

    @pytest.mark.asyncio
    async def test_public_only_listing_matches_normal_public_view(self, visibility_db):
        admin = SimpleNamespace(role="admin", id=1, mcp_public_only=True)
        names = [p["project"] for p in await list_knowledge_projects(visibility_db, admin)]
        assert names == ["ViaAgent"]

    @pytest.mark.asyncio
    async def test_public_only_resolve_default_skips_private(self, visibility_db):
        admin = SimpleNamespace(role="admin", id=1, mcp_public_only=True)
        project = await _resolve_project(visibility_db, None, admin)
        assert project is not None
        assert project.name == "ViaAgent"

    @pytest.mark.asyncio
    async def test_public_only_cannot_resolve_private_by_name(self, visibility_db):
        admin = SimpleNamespace(role="admin", id=1, mcp_public_only=True)
        assert await _resolve_project(visibility_db, "Secret", admin) is None


async def _make_public_token_user():
    """User resolved from a public-only token keeps the marker attribute."""
    from app.mcp.auth import _public_only_view

    user = SimpleNamespace(role="admin", id=1)
    tagged = _public_only_view(user)
    return tagged


class TestEngineUserFromToken:
    """_engine_user_from_token tags users resolved via public_token_hash."""

    @pytest.mark.asyncio
    async def test_public_token_resolves_tagged(self, tmp_path, monkeypatch):
        engine = create_async_engine("sqlite+aiosqlite://")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        maker = async_sessionmaker(engine, expire_on_commit=False)

        import app.mcp.auth as auth_module
        monkeypatch.setattr(auth_module, "async_session", maker)

        from hashlib import sha256

        from app.auth.models import User, UserApiToken

        raw = "pubtok_123"
        async with maker() as db:
            db.add(User(id=7, username="adm", password_hash="x", role="admin"))
            db.add(UserApiToken(user_id=7, token_hash="normalhash", public_token_hash=sha256(raw.encode()).hexdigest()))
            await db.commit()

        user = await auth_module._engine_user_from_token(raw)
        assert user is not None and user.id == 7
        assert getattr(user, "mcp_public_only", False) is True

        # normal token: no marker
        user2 = await auth_module._engine_user_from_token("normal")  # not the hash; should fail
        assert user2 is None
        await engine.dispose()
