"""Tests for creating a project together with an initial Git source repository."""

import asyncio
from types import SimpleNamespace

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.agents.models import Agent  # noqa: F401
from app.auth.models import User
from app.database import Base
from app.projects import service
from app.projects import router as projects_router
from app.projects.models import ProjectMember, ProjectSourceRepository
from app.projects.router import CreateProjectRequest, InitialSourceRepositoryRequest


def test_create_project_request_accepts_initial_source_repository():
    body = CreateProjectRequest(
        name="Docs",
        slug="docs",
        source_repository={
            "repo_url": "ssh://git@example.com/rk/internal-docs.git",
            "branch": "master",
            "username": "kenjc.bian",
            "auth_token": "secret",
            "sync_now": True,
        },
    )

    assert body.source_repository is not None
    assert body.source_repository.repo_url.endswith("internal-docs.git")
    assert body.source_repository.branch == "master"
    assert body.source_repository.sync_now is True
    # Defaults keep the repository key stable for single-repo projects.
    assert body.source_repository.key == "default"
    assert body.source_repository.sync_enabled is False


def test_create_project_request_source_repository_is_optional():
    assert CreateProjectRequest(name="Docs", slug="docs").source_repository is None
    assert InitialSourceRepositoryRequest().repo_url == ""


def _patch_projects_dir(monkeypatch, tmp_path):
    def config():
        return SimpleNamespace(server=SimpleNamespace(projects_dir=str(tmp_path / "repos")))

    monkeypatch.setattr("app.projects.service.get_config", config)
    monkeypatch.setattr("app.projects.models.get_config", config)


def test_create_project_with_source_repository_creates_repo(tmp_path, monkeypatch):
    async def run():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'projects.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        Session = async_sessionmaker(engine, expire_on_commit=False)
        _patch_projects_dir(monkeypatch, tmp_path)
        monkeypatch.setattr(projects_router, "_schedule_sync_jobs_refresh", lambda: None)

        async def fake_check_membership(db, project_id, user, require=None):
            return None

        monkeypatch.setattr(projects_router.service, "check_membership", fake_check_membership)

        async with Session() as db:
            user = User(id=1, username="owner", password_hash="hash", role="user")
            db.add(user)
            await db.commit()

            body = CreateProjectRequest(
                name="RKInternal",
                slug="rkinternal",
                description="RK 内部所有文档库",
                source_repository=InitialSourceRepositoryRequest(
                    repo_url="ssh://10.10.10.29:29418/rk/internal-docs",
                    branch="master",
                    username="kenjc.bian",
                    auth_token="bjcbjc",
                ),
            )
            proj = await projects_router.create_project(body, user=user, db=db)

            repo = (
                await db.execute(
                    select(ProjectSourceRepository).where(
                        ProjectSourceRepository.project_id == proj.id
                    )
                )
            ).scalar_one()

            assert repo.key == "default"
            assert repo.name == "internal-docs"
            assert repo.repo_url == "ssh://10.10.10.29:29418/rk/internal-docs"
            assert repo.branch == "master"
            assert repo.username == "kenjc.bian"
            assert repo.auth_token == "bjcbjc"
            # sync_now defaults to False so creating a project never clones implicitly.
            assert repo.last_sync_status == "idle"

        await engine.dispose()

    asyncio.run(run())


def test_create_project_with_sync_now_schedules_sync(tmp_path, monkeypatch):
    scheduled = []

    async def run():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'projects.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        Session = async_sessionmaker(engine, expire_on_commit=False)
        _patch_projects_dir(monkeypatch, tmp_path)

        async def fake_check_membership(db, project_id, user, require=None):
            return None

        monkeypatch.setattr(projects_router.service, "check_membership", fake_check_membership)
        monkeypatch.setattr(
            projects_router,
            "_schedule_source_repository_sync",
            lambda project_id, repo_id, user_id: scheduled.append((project_id, repo_id, user_id)),
        )

        async with Session() as db:
            user = User(id=1, username="owner", password_hash="hash", role="user")
            db.add(user)
            await db.commit()

            body = CreateProjectRequest(
                name="Docs",
                slug="docs",
                source_repository=InitialSourceRepositoryRequest(
                    repo_url="https://git.example.com/org/docs.git",
                    sync_now=True,
                ),
            )
            proj = await projects_router.create_project(body, user=user, db=db)
            repo = (
                await db.execute(
                    select(ProjectSourceRepository).where(
                        ProjectSourceRepository.project_id == proj.id
                    )
                )
            ).scalar_one()

        await engine.dispose()
        return proj, repo

    proj, repo = asyncio.run(run())
    assert scheduled == [(proj.id, repo.id, 1)]


def test_create_project_without_sync_now_does_not_schedule_sync(tmp_path, monkeypatch):
    scheduled = []

    async def run():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'projects.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        Session = async_sessionmaker(engine, expire_on_commit=False)
        _patch_projects_dir(monkeypatch, tmp_path)

        async def fake_check_membership(db, project_id, user, require=None):
            return None

        monkeypatch.setattr(projects_router.service, "check_membership", fake_check_membership)
        monkeypatch.setattr(
            projects_router,
            "_schedule_source_repository_sync",
            lambda project_id, repo_id, user_id: scheduled.append((project_id, repo_id, user_id)),
        )

        async with Session() as db:
            user = User(id=1, username="owner", password_hash="hash", role="user")
            db.add(user)
            await db.commit()

            body = CreateProjectRequest(
                name="Docs",
                slug="docs",
                source_repository=InitialSourceRepositoryRequest(
                    repo_url="https://git.example.com/org/docs.git",
                ),
            )
            await projects_router.create_project(body, user=user, db=db)

        await engine.dispose()

    asyncio.run(run())
    assert scheduled == []


def test_create_project_without_repo_url_creates_no_source_repository(tmp_path, monkeypatch):
    async def run():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'projects.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        Session = async_sessionmaker(engine, expire_on_commit=False)
        _patch_projects_dir(monkeypatch, tmp_path)

        async def fake_check_membership(db, project_id, user, require=None):
            return None

        monkeypatch.setattr(projects_router.service, "check_membership", fake_check_membership)

        async with Session() as db:
            user = User(id=1, username="owner", password_hash="hash", role="user")
            db.add(user)
            await db.commit()

            body = CreateProjectRequest(
                name="Empty",
                slug="empty",
                source_repository=InitialSourceRepositoryRequest(repo_url="   "),
            )
            proj = await projects_router.create_project(body, user=user, db=db)
            repos = (
                await db.execute(
                    select(ProjectSourceRepository).where(
                        ProjectSourceRepository.project_id == proj.id
                    )
                )
            ).scalars().all()
            assert repos == []

        await engine.dispose()

    asyncio.run(run())


def test_sub_project_does_not_own_source_repository(tmp_path, monkeypatch):
    async def run():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'projects.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        Session = async_sessionmaker(engine, expire_on_commit=False)
        _patch_projects_dir(monkeypatch, tmp_path)

        async def fake_check_membership(db, project_id, user, require=None):
            return None

        monkeypatch.setattr(projects_router.service, "check_membership", fake_check_membership)
        monkeypatch.setattr(projects_router, "_schedule_sync_jobs_refresh", lambda: None)

        async with Session() as db:
            user = User(id=1, username="owner", password_hash="hash", role="user")
            parent = await service.create_project(
                db, name="Parent", slug="parent", description="", user=user
            )
            db.add(user)
            await db.commit()

            body = CreateProjectRequest(
                name="ACPI",
                slug="parent-acpi",
                parent_project_id=parent.id,
                source_scope="ACPI",
                source_repository=InitialSourceRepositoryRequest(
                    repo_url="https://git.example.com/org/docs.git"
                ),
            )
            child = await projects_router.create_project(body, user=user, db=db)

            repos = (
                await db.execute(
                    select(ProjectSourceRepository).where(
                        ProjectSourceRepository.project_id == child.id
                    )
                )
            ).scalars().all()
            assert repos == []

        await engine.dispose()

    asyncio.run(run())


def test_delete_project_removes_related_rows(tmp_path, monkeypatch):
    """SQLite has no cascade here, so deleting a project must clean up itself."""
    from app.ingest.models import IngestJob

    async def run():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'projects.db'}")
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        Session = async_sessionmaker(engine, expire_on_commit=False)
        _patch_projects_dir(monkeypatch, tmp_path)

        async with Session() as db:
            user = User(id=1, username="owner", password_hash="hash", role="user")
            db.add(user)
            await db.commit()

            proj = await service.create_project(
                db, name="Docs", slug="docs", description="", user=user
            )
            db.add(
                ProjectSourceRepository(
                    id="repo-1",
                    project_id=proj.id,
                    key="default",
                    name="docs",
                    repo_url="https://git.example.com/org/docs.git",
                )
            )
            db.add(
                IngestJob(
                    id="job-1",
                    project_id=proj.id,
                    source_path="/tmp/a.md",
                    status="done",
                    progress="Complete",
                    created_by=1,
                )
            )
            await db.commit()

            await service.delete_project(db, proj)

            for model in (ProjectSourceRepository, ProjectMember, IngestJob):
                rows = (
                    await db.execute(select(model).where(model.project_id == proj.id))
                ).scalars().all()
                assert rows == [], f"{model.__name__} rows survived project deletion"

        await engine.dispose()

    asyncio.run(run())
