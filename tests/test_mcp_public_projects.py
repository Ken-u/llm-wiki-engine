"""Tests for public knowledge-API projects (knowledge_api_public flag)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database import Base
from app.mcp.engine import _user_can_access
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
