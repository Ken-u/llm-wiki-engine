from __future__ import annotations

from types import SimpleNamespace

import httpx

from app.agents.models import Agent  # noqa: F401
from app.auth.models import User
from app.database import Base
from app.projects.models import Project, ProjectMember, ProjectSourceRepository
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


def test_browse_scans_only_current_level(tmp_path, monkeypatch):
    """Directory browsing must not walk the whole repository tree."""

    async def run():
        from app.auth.deps import get_current_user
        from app.database import get_db
        from app.ingest import files as files_module
        from app.main import app

        projects_dir = tmp_path / "projects"
        monkeypatch.setattr(
            "app.projects.models.get_config",
            lambda: SimpleNamespace(server=SimpleNamespace(projects_dir=str(projects_dir))),
        )

        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'scan-scope.db'}")
        Session = async_sessionmaker(engine, expire_on_commit=False)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

        project_dir = projects_dir / "project-1"
        repo_root = project_dir / ".llm-wiki" / "source-repos" / "docs"
        (repo_root / "nested" / "deep").mkdir(parents=True)
        (repo_root / "root.md").write_text("# root\n", encoding="utf-8")
        (repo_root / "nested" / "mid.md").write_text("# mid\n", encoding="utf-8")
        (repo_root / "nested" / "deep" / "leaf.md").write_text("# leaf\n", encoding="utf-8")

        async with Session() as seed_db:
            owner = User(id=1, username="owner", password_hash="x", role="user")
            project = Project(
                id="project-1",
                name="Project",
                slug="project",
                description="",
                created_by=1,
            )
            seed_db.add_all(
                [
                    owner,
                    project,
                    ProjectMember(project_id="project-1", user_id=1, role="owner"),
                    ProjectSourceRepository(
                        id="docs-id",
                        project_id="project-1",
                        key="docs",
                        name="Docs",
                        repo_url="https://git.example.com/org/docs.git",
                    ),
                ]
            )
            await seed_db.commit()

        async def override_get_db():
            async with Session() as db:
                yield db

        async def override_get_current_user():
            return SimpleNamespace(id=1, username="owner", role="user")

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_current_user] = override_get_current_user
        transport = httpx.ASGITransport(app=app)

        seen_roots: list[str] = []
        original_rglob = files_module.Path.rglob

        def spy_rglob(self, pattern, *args, **kwargs):
            seen_roots.append(str(self))
            return original_rglob(self, pattern, *args, **kwargs)

        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 浏览子目录时只应检查该层，不应 rglob 整个仓库
                monkeypatch.setattr(files_module.Path, "rglob", spy_rglob)
                nested_resp = await client.get(
                    "/api/projects/project-1/ingest/files",
                    params={
                        "source_kind": "remote",
                        "source_repo_id": "docs-id",
                        "dir": "nested",
                        "recursive": "false",
                    },
                )
                monkeypatch.setattr(files_module.Path, "rglob", original_rglob)

                assert nested_resp.status_code == 200
                nested_data = nested_resp.json()
                assert [item["source_file"] for item in nested_data["items"]] == ["nested/mid.md"]
                assert nested_data["total"] == 1
                assert [entry["name"] for entry in nested_data["directories"]] == ["deep"]
                assert seen_roots == [], f"browsing a directory should not rglob: {seen_roots}"

                # 递归浏览仍然覆盖整棵子树
                deep_resp = await client.get(
                    "/api/projects/project-1/ingest/files",
                    params={
                        "source_kind": "remote",
                        "source_repo_id": "docs-id",
                        "dir": "nested",
                        "recursive": "true",
                    },
                )
                assert deep_resp.status_code == 200
                deep_files = sorted(item["source_file"] for item in deep_resp.json()["items"])
                assert deep_files == ["nested/deep/leaf.md", "nested/mid.md"]
        finally:
            monkeypatch.setattr(files_module.Path, "rglob", original_rglob)
            app.dependency_overrides.pop(get_db, None)
            app.dependency_overrides.pop(get_current_user, None)
            await engine.dispose()

    import asyncio

    asyncio.run(run())
