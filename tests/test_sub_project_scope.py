from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import httpx
import pytest

from app.agents.models import Agent, AgentProject  # noqa: F401
from app.auth.models import User
from app.database import Base
from app.projects.models import Project, ProjectMember, ProjectSourceRepository
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


def _make_tree(root, layout: dict[str, int]):
    """Create ``count`` markdown files under each relative directory."""
    for rel, count in layout.items():
        target = root / rel
        target.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            (target / f"doc{idx}.md").write_text(f"# {rel} {idx}\n", encoding="utf-8")


# ── 1. splitting rules ─────────────────────────────────────────────────────


def test_propose_modules_respects_threshold_and_floor(tmp_path):
    from app.projects.module_split import propose_modules, uncovered_modules

    root = tmp_path / "repo"
    # A = 120 (over threshold) -> splits into A/x (80) and A/y (40)
    # B = 3 (below floor)    -> dropped, stays with the parent
    # C = 0                  -> empty directory, never proposed
    _make_tree(
        root,
        {
            "A/x": 80,
            "A/y": 40,
            "B": 3,
            "C": 0,
        },
    )

    modules = propose_modules(root, threshold=100, floor=5)
    assert [(m.scope, m.md_count) for m in modules] == [("A/x", 80), ("A/y", 40)]

    # Names are unique and usable as project names.
    assert len({m.name for m in modules}) == len(modules)

    uncovered = uncovered_modules(root, [m.scope for m in modules], floor=1)
    # A/x and A/y cover all of A, so only B (below the floor) is left over.
    assert [(u.scope, u.md_count) for u in uncovered] == [("B", 3)]

    # Partial coverage: dropping A/y leaves 40 files under A uncovered.
    partial = uncovered_modules(root, ["A/x"], floor=1)
    assert [(u.scope, u.md_count) for u in partial] == [("A", 40), ("B", 3)]

    # Raising the threshold keeps A as a single bucket.
    coarse = propose_modules(root, threshold=200, floor=5)
    assert [(m.scope, m.md_count) for m in coarse] == [("A", 120)]


def test_scope_covers_respects_path_boundaries():
    from app.projects.module_split import scope_covers

    assert scope_covers("Dept2", "Dept2/sdk/a.md")
    assert scope_covers("Dept2", "Dept2")
    assert not scope_covers("Dept2", "Dept20/x.md")
    assert scope_covers("", "anything/at/all.md")


def test_subproject_for_identity_longest_prefix():
    from app.projects.git_sync import subproject_for_identity

    parent = Project(id="p", name="P", slug="p", description="", created_by=1)
    broad = Project(
        id="c1", name="Broad", slug="c1", description="", created_by=1,
        parent_project_id="p", source_scope="Dept2",
    )
    narrow = Project(
        id="c2", name="Narrow", slug="c2", description="", created_by=1,
        parent_project_id="p", source_scope="Dept2/sdk",
    )
    children = [broad, narrow]

    assert subproject_for_identity(children, "Dept2/sdk/doc.md").id == "c2"
    assert subproject_for_identity(children, "Dept2/other/doc.md").id == "c1"
    assert subproject_for_identity(children, "Dept20/doc.md") is None
    assert subproject_for_identity(children, "VIDEO/doc.md") is None


# ── 2-4, 6-13. API level behaviour ─────────────────────────────────────────


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Spin up an isolated app + DB with a parent project and one repo."""

    async def build():
        projects_dir = tmp_path / "projects"
        monkeypatch.setattr(
            "app.projects.models.get_config",
            lambda: SimpleNamespace(server=SimpleNamespace(projects_dir=str(projects_dir))),
        )
        monkeypatch.setattr(
            "app.projects.service.get_config",
            lambda: SimpleNamespace(server=SimpleNamespace(projects_dir=str(projects_dir))),
        )

        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'sub.db'}")
        Session = async_sessionmaker(engine, expire_on_commit=False)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        # Parent project 1 with a checkout containing two modules.
        parent_root = projects_dir / "parent-1" / ".llm-wiki" / "source-repos" / "internal"
        _make_tree(parent_root, {"Dept2": 3, "Dept2/sdk": 2, "VIDEO": 4})
        # A wiki page per module, both named overview.md (ambiguity case).
        for mod in ("dept2", "video"):
            wiki = projects_dir / f"child-{mod}" / "wiki" / "concepts"
            wiki.mkdir(parents=True, exist_ok=True)
            (wiki / "overview.md").write_text(f"# {mod} overview\n", encoding="utf-8")

        async with Session() as db:
            db.add_all(
                [
                    User(id=1, username="owner", password_hash="x", role="user"),
                    User(id=2, username="outsider", password_hash="x", role="user"),
                    Project(id="parent-1", name="Parent", slug="parent", description="", created_by=1),
                    ProjectMember(project_id="parent-1", user_id=1, role="owner"),
                    ProjectSourceRepository(
                        id="repo-1",
                        project_id="parent-1",
                        key="internal",
                        name="Internal",
                        repo_url="https://git.example.com/org/internal.git",
                    ),
                    Project(
                        id="child-dept2", name="Dept2", slug="parent-dept2",
                        description="", created_by=1, parent_project_id="parent-1",
                        source_scope="Dept2",
                    ),
                    Project(
                        id="child-video", name="VIDEO", slug="parent-video",
                        description="", created_by=1, parent_project_id="parent-1",
                        source_scope="VIDEO",
                    ),
                    ProjectMember(project_id="child-dept2", user_id=1, role="owner"),
                    ProjectMember(project_id="child-video", user_id=1, role="owner"),
                ]
            )
            await db.commit()
        return engine, Session

    engine, Session = asyncio.run(build())
    yield SimpleNamespace(engine=engine, Session=Session, projects_dir=tmp_path / "projects")
    asyncio.run(engine.dispose())


def test_module_candidates_reports_total_and_leftovers(env):
    """total_markdown is the real repo total; uncovered excludes the proposals."""

    async def run():
        from app.auth.deps import get_current_user
        from app.database import get_db
        from app.main import app

        async def override_get_db():
            async with env.Session() as db:
                yield db

        async def override_user():
            return SimpleNamespace(id=1, username="owner", role="user")

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_current_user] = override_user
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.get(
                    "/api/projects/parent-1/module-candidates",
                    params={"threshold": 10, "floor": 1},
                )
                assert resp.status_code == 200, resp.text
                data = resp.json()
                # Repo has Dept2 (3 + 2) and VIDEO (4) = 9 markdown files.
                assert data["total_markdown"] == 9
                assert {c["scope"] for c in data["candidates"]} == {"Dept2", "VIDEO"}
                # Both modules are proposed, so nothing is left to the parent.
                assert data["uncovered"] == []
        finally:
            app.dependency_overrides.pop(get_db, None)
            app.dependency_overrides.pop(get_current_user, None)

    asyncio.run(run())


def test_sub_project_browses_only_its_scope(env):
    """Browsing a sub-project returns only its scope, not the whole repo."""

    async def run():
        from app.auth.deps import get_current_user
        from app.database import get_db
        from app.main import app

        async def override_get_db():
            async with env.Session() as db:
                yield db

        async def override_user():
            return SimpleNamespace(id=1, username="owner", role="user")

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_current_user] = override_user
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                child = await client.get(
                    "/api/projects/child-dept2/ingest/files",
                    params={"source_kind": "remote", "source_repo_id": "repo-1"},
                )
                assert child.status_code == 200
                child_dirs = [d["name"] for d in child.json()["directories"]]
                assert child_dirs == ["sdk"]

                parent = await client.get(
                    "/api/projects/parent-1/ingest/files",
                    params={"source_kind": "remote", "source_repo_id": "repo-1"},
                )
                assert parent.status_code == 200
                parent_dirs = [d["name"] for d in parent.json()["directories"]]
                assert parent_dirs == ["Dept2", "VIDEO"]
        finally:
            app.dependency_overrides.pop(get_db, None)
            app.dependency_overrides.pop(get_current_user, None)

    asyncio.run(run())


def test_sub_project_membership_is_inherited(env):
    async def run():
        from app.auth.deps import get_current_user
        from app.database import get_db
        from app.main import app

        async def override_get_db():
            async with env.Session() as db:
                yield db

        for user_id, expected in ((1, 200), (2, 403)):
            async def override_user(uid=user_id):
                return SimpleNamespace(id=uid, username=f"u{uid}", role="user")

            app.dependency_overrides[get_db] = override_get_db
            app.dependency_overrides[get_current_user] = override_user
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.get("/api/projects/child-dept2")
                assert resp.status_code == expected, (user_id, resp.text)

        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_current_user, None)

    asyncio.run(run())


def test_scope_rejects_traversal(tmp_path):
    from app.projects.module_split import normalize_scope, resolve_scope_dir

    with pytest.raises(ValueError):
        normalize_scope("../etc")
    with pytest.raises(ValueError):
        normalize_scope("/abs/path")

    root = tmp_path / "repo"
    root.mkdir()
    with pytest.raises(ValueError):
        resolve_scope_dir(root, "../outside")
    # A valid scope resolves inside the root.
    (root / "Dept2").mkdir()
    assert resolve_scope_dir(root, "Dept2") == (root / "Dept2").resolve()
    # The root itself is reachable through an empty scope.
    assert resolve_scope_dir(root, "") == root.resolve()


def test_aggregate_agent_binds_all_sub_projects(env):
    async def run():
        from app.projects.aggregate import get_aggregate_agent, sync_aggregate_agent

        async with env.Session() as db:
            parent = (
                await db.execute(select(Project).where(Project.id == "parent-1"))
            ).scalar_one()
            agent = await sync_aggregate_agent(db, parent, user_id=1)
            assert agent is not None
            assert parent.aggregate_agent_id == agent.id

            bindings = set(
                (
                    await db.execute(
                        select(AgentProject.project_id).where(AgentProject.agent_id == agent.id)
                    )
                ).scalars().all()
            )
            assert bindings == {"child-dept2", "child-video"}

            # Idempotent: a second sync keeps the same agent and bindings.
            again = await sync_aggregate_agent(db, parent, user_id=1)
            assert again.id == agent.id
            assert await get_aggregate_agent(db, parent) is not None

            # A new sub-project is picked up automatically.
            db.add(
                Project(
                    id="child-new", name="New", slug="parent-new", description="",
                    created_by=1, parent_project_id="parent-1", source_scope="NEW",
                )
            )
            await db.commit()
            await sync_aggregate_agent(db, parent, user_id=1)
            bindings = set(
                (
                    await db.execute(
                        select(AgentProject.project_id).where(AgentProject.agent_id == agent.id)
                    )
                ).scalars().all()
            )
            assert bindings == {"child-dept2", "child-video", "child-new"}

    asyncio.run(run())


def test_query_projects_fans_out_to_sub_projects(env):
    async def run():
        from app.projects.aggregate import query_projects

        async with env.Session() as db:
            parent = (
                await db.execute(select(Project).where(Project.id == "parent-1"))
            ).scalar_one()
            targets = await query_projects(db, parent)
            assert {t.id for t in targets} == {"child-dept2", "child-video"}

            child = (
                await db.execute(select(Project).where(Project.id == "child-dept2"))
            ).scalar_one()
            # A sub-project queries only itself.
            assert [t.id for t in await query_projects(db, child)] == ["child-dept2"]

    asyncio.run(run())


def test_search_wiki_marks_project_and_read_disambiguates(env):
    async def run():
        from app.agents.tools import ToolContext, execute_tool

        async with env.Session() as db:
            children = list(
                (
                    await db.execute(
                        select(Project).where(Project.parent_project_id == "parent-1")
                    )
                ).scalars().all()
            )
            ctx = ToolContext(main_projects=children, ticket_project=None)

            # Both modules have wiki/concepts/overview.md -> ambiguous without project.
            result = await execute_tool(
                "read_wiki_page", {"path": "wiki/concepts/overview.md"}, ctx
            )
            assert result["error"] == "ambiguous"
            assert set(result["candidates"]) == {"Dept2", "VIDEO"}

            # Naming the module resolves it.
            resolved = await execute_tool(
                "read_wiki_page",
                {"path": "wiki/concepts/overview.md", "project": "VIDEO"},
                ctx,
            )
            assert "video overview" in resolved.get("content", "")

    asyncio.run(run())


def test_concurrent_projects_compile_in_parallel(env, monkeypatch):
    """Two sub-projects must compile at the same time; one project stays serial."""

    async def run():
        from app.ingest import queue as queue_module

        sleeps: list[str] = []

        async def fake_ingest(project_dir, source_path, **kwargs):
            sleeps.append(project_dir)
            await asyncio.sleep(0.2)
            return []

        monkeypatch.setattr(queue_module, "auto_ingest", fake_ingest)

        queue = queue_module.IngestQueue()
        queue._semaphore = asyncio.Semaphore(4)

        async def noop(*args, **kwargs):
            return None

        monkeypatch.setattr(queue, "_update_job", noop)

        started = time.monotonic()
        await asyncio.gather(
            queue._run_job("j1", "child-dept2", "/tmp/a", "a.md"),
            queue._run_job("j2", "child-video", "/tmp/b", "b.md"),
        )
        parallel_elapsed = time.monotonic() - started
        assert parallel_elapsed < 0.35, f"expected parallel, took {parallel_elapsed:.2f}s"

        started = time.monotonic()
        await asyncio.gather(
            queue._run_job("j3", "same-project", "/tmp/c", "c.md"),
            queue._run_job("j4", "same-project", "/tmp/c", "d.md"),
        )
        serial_elapsed = time.monotonic() - started
        assert serial_elapsed >= 0.35, f"expected serial, took {serial_elapsed:.2f}s"

    asyncio.run(run())
