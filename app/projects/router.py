"""Project management endpoints."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import get_current_user
from app.auth.models import User
from app.database import get_db
from app.projects import service
from app.projects.models import Project, ProjectMember
from app.projects import source_repositories as source_repo_service

router = APIRouter(prefix="/api/projects", tags=["projects"])


class InitialSourceRepositoryRequest(BaseModel):
    """Source repository configured while creating the project.

    Mirrors the source-repository form fields so a project can be created with
    a Git repo in one step instead of creating it and then adding the repo.
    """

    key: str = Field(default="default", min_length=1, max_length=128)
    name: str = ""
    repo_url: str = ""
    branch: str = "main"
    username: str = ""
    auth_token: str = ""
    author_name: str = ""
    author_email: str = ""
    sync_enabled: bool = False
    auto_compile: bool = False
    sync_time: str = "02:00"
    sync_now: bool = False


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    slug: str = Field(min_length=1, max_length=128, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    description: str = ""
    as_case_library: bool = False
    main_project_id: str | None = None
    parent_project_id: str | None = None
    source_scope: str = ""
    source_repository: InitialSourceRepositoryRequest | None = None


class ProjectResponse(BaseModel):
    id: str
    name: str
    slug: str
    description: str
    created_by: int
    created_at: datetime
    ticket_project_id: str | None = None
    ticket_project_name: str | None = None
    feedback_enabled: bool = True
    git_repo_url: str = ""
    git_branch: str = "main"
    git_username: str = ""
    git_author_name: str = ""
    git_author_email: str = ""
    git_sync_enabled: bool = False
    git_sync_auto_compile: bool = False
    git_sync_time: str = "02:00"
    git_auth_configured: bool = False
    last_git_sync_at: datetime | None = None
    last_git_sync_status: str = "idle"
    last_git_sync_error: str = ""
    publish_repo_url: str = ""
    publish_branch: str = "main"
    publish_username: str = ""
    publish_author_name: str = ""
    publish_author_email: str = ""
    publish_enabled: bool = False
    publish_auth_configured: bool = False
    last_publish_at: datetime | None = None
    last_publish_status: str = "idle"
    last_publish_error: str = ""
    ingest_paused: bool = False
    project_type: str = "knowledge_base"
    case_index_auto_rebuild: bool = False
    parent_project_id: str | None = None
    source_scope: str = ""
    aggregate_agent_id: str | None = None
    sub_project_count: int = 0

    class Config:
        from_attributes = True


class UpdateProjectRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    ticket_project_id: str | None = None
    feedback_enabled: bool | None = None
    git_repo_url: str | None = None
    git_branch: str | None = None
    git_username: str | None = None
    git_auth_token: str | None = None
    clear_git_auth_token: bool | None = None
    git_author_name: str | None = None
    git_author_email: str | None = None
    git_sync_enabled: bool | None = None
    git_sync_auto_compile: bool | None = None
    git_sync_time: str | None = None
    publish_repo_url: str | None = None
    publish_branch: str | None = None
    publish_username: str | None = None
    publish_auth_token: str | None = None
    clear_publish_auth_token: bool | None = None
    publish_author_name: str | None = None
    publish_author_email: str | None = None
    publish_enabled: bool | None = None
    case_index_auto_rebuild: bool | None = None
    ingest_paused: bool | None = None


class SourceRepositoryCreateRequest(BaseModel):
    key: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=128)
    repo_url: str = ""
    branch: str = "main"
    username: str = ""
    auth_token: str = ""
    author_name: str = ""
    author_email: str = ""
    sync_enabled: bool = False
    auto_compile: bool = False
    sync_time: str = "02:00"


class SourceRepositoryUpdateRequest(BaseModel):
    name: str | None = None
    repo_url: str | None = None
    branch: str | None = None
    username: str | None = None
    auth_token: str | None = None
    clear_auth_token: bool | None = None
    author_name: str | None = None
    author_email: str | None = None
    sync_enabled: bool | None = None
    auto_compile: bool | None = None
    sync_time: str | None = None
    manual_git_mode: bool | None = None


class ManualGitExecRequest(BaseModel):
    command: str = Field(min_length=1, max_length=4000)


class SourceRepositoryResponse(BaseModel):
    id: str
    project_id: str
    key: str
    name: str
    repo_url: str = ""
    branch: str = "main"
    username: str = ""
    author_name: str = ""
    author_email: str = ""
    sync_enabled: bool = False
    auto_compile: bool = False
    sync_time: str = "02:00"
    last_sync_at: datetime | None = None
    last_sync_status: str = "idle"
    last_sync_error: str = ""
    sync_stage: str = ""
    sync_progress_done: int = 0
    sync_progress_total: int = 0
    sync_started_at: datetime | None = None
    manual_git_mode: bool = False
    auth_configured: bool = False
    created_at: datetime | None = None
    updated_at: datetime | None = None


class TestGitConnectionRequest(BaseModel):
    git_repo_url: str | None = None
    git_branch: str | None = None
    git_username: str | None = None
    git_auth_token: str | None = None


class TestPublishConnectionRequest(BaseModel):
    publish_repo_url: str | None = None
    publish_branch: str | None = None
    publish_username: str | None = None
    publish_auth_token: str | None = None


class AddMemberRequest(BaseModel):
    user_id: int
    role: str = Field(default="editor", pattern=r"^(owner|editor|viewer)$")


class MemberResponse(BaseModel):
    user_id: int
    role: str

    class Config:
        from_attributes = True


async def _build_project_response(db: AsyncSession, proj: Project) -> ProjectResponse:
    """Build ProjectResponse with optional ticket project name."""
    ticket_name = None
    if proj.ticket_project_id:
        ticket = (await db.execute(
            select(Project.name).where(Project.id == proj.ticket_project_id)
        )).scalar_one_or_none()
        ticket_name = ticket
    sub_project_count = len(
        (
            await db.execute(
                select(Project.id).where(Project.parent_project_id == proj.id)
            )
        ).scalars().all()
    )
    return ProjectResponse(
        id=proj.id,
        name=proj.name,
        slug=proj.slug,
        description=proj.description,
        created_by=proj.created_by,
        created_at=proj.created_at,
        ticket_project_id=proj.ticket_project_id,
        ticket_project_name=ticket_name,
        feedback_enabled=proj.feedback_enabled,
        git_repo_url=proj.git_repo_url,
        git_branch=proj.git_branch,
        git_username=proj.git_username,
        git_author_name=proj.git_author_name,
        git_author_email=proj.git_author_email,
        git_sync_enabled=proj.git_sync_enabled,
        git_sync_auto_compile=proj.git_sync_auto_compile,
        git_sync_time=proj.git_sync_time,
        git_auth_configured=bool(proj.git_auth_token),
        last_git_sync_at=proj.last_git_sync_at,
        last_git_sync_status=proj.last_git_sync_status,
        last_git_sync_error=proj.last_git_sync_error,
        publish_repo_url=proj.publish_repo_url,
        publish_branch=proj.publish_branch,
        publish_username=proj.publish_username,
        publish_author_name=proj.publish_author_name,
        publish_author_email=proj.publish_author_email,
        publish_enabled=proj.publish_enabled,
        publish_auth_configured=bool(proj.publish_auth_token),
        last_publish_at=proj.last_publish_at,
        last_publish_status=proj.last_publish_status,
        last_publish_error=proj.last_publish_error,
        ingest_paused=proj.ingest_paused,
        project_type=proj.project_type,
        case_index_auto_rebuild=proj.case_index_auto_rebuild,
        parent_project_id=proj.parent_project_id,
        source_scope=proj.source_scope or "",
        aggregate_agent_id=proj.aggregate_agent_id,
        sub_project_count=sub_project_count,
    )


def _build_source_repository_response(repo) -> SourceRepositoryResponse:
    return SourceRepositoryResponse(
        id=repo.id,
        project_id=repo.project_id,
        key=repo.key,
        name=repo.name,
        repo_url=repo.repo_url,
        branch=repo.branch,
        username=repo.username,
        author_name=repo.author_name,
        author_email=repo.author_email,
        sync_enabled=repo.sync_enabled,
        auto_compile=repo.auto_compile,
        sync_time=repo.sync_time,
        last_sync_at=repo.last_sync_at,
        last_sync_status=repo.last_sync_status,
        last_sync_error=repo.last_sync_error,
        sync_stage=getattr(repo, "sync_stage", "") or "",
        sync_progress_done=getattr(repo, "sync_progress_done", 0) or 0,
        sync_progress_total=getattr(repo, "sync_progress_total", 0) or 0,
        sync_started_at=getattr(repo, "sync_started_at", None),
        manual_git_mode=repo.manual_git_mode,
        auth_configured=bool(repo.auth_token),
        created_at=repo.created_at,
        updated_at=repo.updated_at,
    )


def _project_for_git_test(project: Project, body: TestGitConnectionRequest | None):
    return SimpleNamespace(
        git_repo_url=body.git_repo_url if body and body.git_repo_url is not None else project.git_repo_url,
        git_branch=body.git_branch if body and body.git_branch is not None else project.git_branch,
        git_username=body.git_username if body and body.git_username is not None else project.git_username,
        git_auth_token=body.git_auth_token if body and body.git_auth_token is not None else project.git_auth_token,
    )


def _project_for_publish_test(project: Project, body: TestPublishConnectionRequest | None):
    return SimpleNamespace(
        publish_repo_url=(
            body.publish_repo_url if body and body.publish_repo_url is not None else project.publish_repo_url
        ),
        publish_branch=(
            body.publish_branch if body and body.publish_branch is not None else project.publish_branch
        ),
        publish_username=(
            body.publish_username if body and body.publish_username is not None else project.publish_username
        ),
        publish_auth_token=(
            body.publish_auth_token if body and body.publish_auth_token is not None else project.publish_auth_token
        ),
    )


def _source_repo_for_git_test(repo, body: TestGitConnectionRequest | None):
    return SimpleNamespace(
        repo_url=body.git_repo_url if body and body.git_repo_url is not None else repo.repo_url,
        branch=body.git_branch if body and body.git_branch is not None else repo.branch,
        username=body.git_username if body and body.git_username is not None else repo.username,
        auth_token=body.git_auth_token if body and body.git_auth_token is not None else repo.auth_token,
    )


def _schedule_sync_jobs_refresh() -> None:
    from app.projects.git_sync import register_sync_jobs
    import asyncio

    asyncio.create_task(register_sync_jobs())


def _schedule_source_repository_sync(project_id: str, repo_id: str, user_id: int) -> None:
    """Kick off a manual sync right after the project's repository is created."""
    import asyncio

    from app.projects.git_sync import _get_sync_lock, sync_source_repository

    lock = _get_sync_lock(f"{project_id}:{repo_id}")
    if lock.locked():
        return
    asyncio.create_task(
        sync_source_repository(project_id, repo_id, triggered_by=user_id, source="manual")
    )


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    body: CreateProjectRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    proj = await service.create_project(
        db,
        name=body.name,
        slug=body.slug,
        description=body.description,
        user=user,
        as_case_library=body.as_case_library,
        case_library_main_project_id=body.main_project_id if body.as_case_library else None,
        parent_project_id=body.parent_project_id,
        source_scope=body.source_scope,
    )
    if body.parent_project_id:
        # Keep the parent's aggregate agent in sync with the new sub-project.
        from app.projects.aggregate import sync_aggregate_agent

        parent = (
            await db.execute(select(Project).where(Project.id == body.parent_project_id))
        ).scalar_one_or_none()
        if parent is not None:
            await sync_aggregate_agent(db, parent, user_id=user.id)

    initial = body.source_repository
    if initial is not None and initial.repo_url.strip() and not body.parent_project_id:
        repo = await source_repo_service.create_source_repository(
            db,
            proj,
            key=initial.key,
            name=initial.name.strip() or source_repo_service.infer_repo_name(initial.repo_url),
            repo_url=initial.repo_url.strip(),
            branch=initial.branch.strip() or "main",
            username=initial.username.strip(),
            auth_token=initial.auth_token.strip(),
            author_name=initial.author_name.strip(),
            author_email=initial.author_email.strip(),
            sync_enabled=initial.sync_enabled,
            auto_compile=initial.auto_compile,
            sync_time=initial.sync_time.strip() or "02:00",
        )
        if initial.sync_enabled:
            _schedule_sync_jobs_refresh()
        if initial.sync_now:
            _schedule_source_repository_sync(proj.id, repo.id, user.id)

    return await _build_project_response(db, proj)


@router.get("", response_model=list[ProjectResponse])
async def list_projects(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    projects = await service.list_user_projects(db, user)
    return [await _build_project_response(db, p) for p in projects]


@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    return await _build_project_response(db, proj)


@router.patch("/{project_id}", response_model=ProjectResponse)
async def update_project(
    project_id: str,
    body: UpdateProjectRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)

    kwargs = {}
    if "name" in body.model_fields_set:
        kwargs["name"] = body.name
    if "description" in body.model_fields_set:
        kwargs["description"] = body.description
    if "ticket_project_id" in body.model_fields_set:
        if body.ticket_project_id is not None:
            await service.check_membership(db, body.ticket_project_id, user)
        kwargs["ticket_project_id"] = body.ticket_project_id
    if "feedback_enabled" in body.model_fields_set:
        kwargs["feedback_enabled"] = body.feedback_enabled
    if "case_index_auto_rebuild" in body.model_fields_set:
        kwargs["case_index_auto_rebuild"] = body.case_index_auto_rebuild
    if "ingest_paused" in body.model_fields_set:
        kwargs["ingest_paused"] = body.ingest_paused

    git_fields = [
        "git_repo_url", "git_branch", "git_username", "git_author_name",
        "git_author_email", "git_sync_enabled", "git_sync_auto_compile",
        "git_sync_time",
    ]
    for field in git_fields:
        if field in body.model_fields_set:
            kwargs[field] = getattr(body, field)
    if "git_auth_token" in body.model_fields_set and body.git_auth_token:
        kwargs["git_auth_token"] = body.git_auth_token
    if "clear_git_auth_token" in body.model_fields_set and body.clear_git_auth_token:
        kwargs["git_auth_token"] = ""

    publish_fields = [
        "publish_repo_url", "publish_branch", "publish_username",
        "publish_author_name", "publish_author_email", "publish_enabled",
    ]
    for field in publish_fields:
        if field in body.model_fields_set:
            kwargs[field] = getattr(body, field)
    if "publish_auth_token" in body.model_fields_set and body.publish_auth_token:
        kwargs["publish_auth_token"] = body.publish_auth_token
    if "clear_publish_auth_token" in body.model_fields_set and body.clear_publish_auth_token:
        kwargs["publish_auth_token"] = ""

    proj = await service.update_project(db, proj, **kwargs)

    git_schedule_fields = {"git_sync_enabled", "git_sync_time"}
    git_source_repo_fields = {
        "git_repo_url", "git_branch", "git_username", "git_auth_token",
        "clear_git_auth_token", "git_author_name", "git_author_email",
        "git_sync_enabled", "git_sync_auto_compile", "git_sync_time",
    }
    if git_source_repo_fields & body.model_fields_set:
        await source_repo_service.sync_default_source_repository_from_project(db, proj)
    if git_schedule_fields & body.model_fields_set:
        _schedule_sync_jobs_refresh()

    return await _build_project_response(db, proj)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    await service.delete_project(db, proj)
    _schedule_sync_jobs_refresh()


@router.post("/{project_id}/members", response_model=MemberResponse, status_code=status.HTTP_201_CREATED)
async def add_member(
    project_id: str,
    body: AddMemberRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    member = await service.add_member(db, project_id, body.user_id, body.role)
    return member


@router.get("/{project_id}/members", response_model=list[MemberResponse])
async def list_members(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user)
    stmt = select(ProjectMember).where(ProjectMember.project_id == project_id)
    return list((await db.execute(stmt)).scalars().all())


@router.get("/{project_id}/source-repositories", response_model=list[SourceRepositoryResponse])
async def list_project_source_repositories(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    repos = await source_repo_service.list_source_repositories(db, proj)
    return [_build_source_repository_response(repo) for repo in repos]


@router.post(
    "/{project_id}/source-repositories",
    response_model=SourceRepositoryResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_project_source_repository(
    project_id: str,
    body: SourceRepositoryCreateRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    repo = await source_repo_service.create_source_repository(
        db,
        proj,
        key=body.key,
        name=body.name,
        repo_url=body.repo_url,
        branch=body.branch,
        username=body.username,
        auth_token=body.auth_token,
        author_name=body.author_name,
        author_email=body.author_email,
        sync_enabled=body.sync_enabled,
        auto_compile=body.auto_compile,
        sync_time=body.sync_time,
    )
    if body.sync_enabled:
        _schedule_sync_jobs_refresh()
    return _build_source_repository_response(repo)


@router.patch("/{project_id}/source-repositories/{repo_id}", response_model=SourceRepositoryResponse)
async def update_project_source_repository(
    project_id: str,
    repo_id: str,
    body: SourceRepositoryUpdateRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    repo = await source_repo_service.get_source_repository_or_404(db, proj, repo_id)
    kwargs = body.model_dump(exclude_unset=True, exclude={"clear_auth_token", "auth_token"})
    if "auth_token" in body.model_fields_set and body.auth_token:
        kwargs["auth_token"] = body.auth_token
    if "clear_auth_token" in body.model_fields_set and body.clear_auth_token:
        kwargs["auth_token"] = ""

    next_manual_mode = (
        body.manual_git_mode if "manual_git_mode" in body.model_fields_set else repo.manual_git_mode
    )
    next_sync_enabled = (
        body.sync_enabled if "sync_enabled" in body.model_fields_set else repo.sync_enabled
    )

    if body.manual_git_mode is True and not repo.manual_git_mode:
        kwargs["sync_enabled_before_manual"] = repo.sync_enabled
        kwargs["sync_enabled"] = False
    elif body.manual_git_mode is False and repo.manual_git_mode:
        kwargs["sync_enabled"] = repo.sync_enabled_before_manual
        kwargs["sync_enabled_before_manual"] = False

    effective_sync_enabled = (
        kwargs["sync_enabled"] if "sync_enabled" in kwargs else next_sync_enabled
    )
    if next_manual_mode and effective_sync_enabled:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "手动 Git 模式与自动同步不能同时启用，请先退出手动 Git 模式",
        )

    repo = await source_repo_service.update_source_repository(db, repo, **kwargs)
    schedule_fields = {"sync_enabled", "sync_time", "manual_git_mode"}
    if schedule_fields & body.model_fields_set:
        _schedule_sync_jobs_refresh()
    return _build_source_repository_response(repo)


@router.delete("/{project_id}/source-repositories/{repo_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project_source_repository(
    project_id: str,
    repo_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    await source_repo_service.delete_source_repository(db, proj, repo_id)
    _schedule_sync_jobs_refresh()


@router.post("/{project_id}/source-repositories/{repo_id}/test")
async def test_source_repository_git_connection(
    project_id: str,
    repo_id: str,
    body: TestGitConnectionRequest | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    repo = await source_repo_service.get_source_repository_or_404(db, proj, repo_id)
    from app.projects.git_sync import test_source_repository_git_connection as test_connection
    return await test_connection(proj, _source_repo_for_git_test(repo, body))


@router.post("/{project_id}/source-repositories/{repo_id}/sync")
async def trigger_source_repository_sync(
    project_id: str,
    repo_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    import asyncio
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    repo = await source_repo_service.get_source_repository_or_404(db, proj, repo_id)
    if not repo.repo_url:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置 Git 仓库")
    if not repo.auth_token:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置 Git 访问凭证")
    if repo.manual_git_mode:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "源仓库处于手动 Git 模式，请先退出后再同步",
        )
    from app.projects.git_sync import sync_source_repository, _get_sync_lock
    lock = _get_sync_lock(f"{project_id}:{repo_id}")
    if lock.locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "该项目已有同步正在执行")
    asyncio.create_task(sync_source_repository(project_id, repo_id, triggered_by=user.id, source="manual"))
    return {"status": "started"}


@router.post("/{project_id}/source-repositories/sync-all")
async def trigger_all_source_repositories_sync(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    import asyncio
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    repos = await source_repo_service.list_source_repositories(db, proj)
    if not repos:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置源仓库")
    from app.projects.git_sync import sync_all_source_repositories
    asyncio.create_task(sync_all_source_repositories(project_id, triggered_by=user.id, source="manual"))
    return {"status": "started"}


@router.post("/{project_id}/source-repositories/{repo_id}/manual-git/exec")
async def execute_source_repository_manual_git(
    project_id: str,
    repo_id: str,
    body: ManualGitExecRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    repo = await source_repo_service.get_source_repository_or_404(db, proj, repo_id)
    if not repo.manual_git_mode:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "请先启用手动 Git 模式后再执行命令",
        )
    from app.projects.git_sync import execute_source_repository_git_command
    try:
        return await execute_source_repository_git_command(proj, repo, body.command)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.post("/{project_id}/git/test")
async def test_git_connection(
    project_id: str,
    body: TestGitConnectionRequest | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    from app.projects.git_sync import test_project_git_connection
    return await test_project_git_connection(_project_for_git_test(proj, body))


@router.post("/{project_id}/git/sync")
async def trigger_git_sync(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    import asyncio
    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    if not proj.git_repo_url:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置 Git 仓库")
    default_repo = await source_repo_service.sync_default_source_repository_from_project(db, proj)
    if not default_repo.repo_url:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置 Git 仓库")
    if not default_repo.auth_token:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置 Git 访问凭证")
    from app.projects.git_sync import sync_project_from_git, _get_sync_lock
    lock = _get_sync_lock(f"{project_id}:{default_repo.id}")
    if lock.locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "该项目已有同步正在执行")
    asyncio.create_task(sync_project_from_git(project_id, triggered_by=user.id, source="manual"))
    return {"status": "started"}


@router.get("/{project_id}/git/status")
async def get_git_sync_status(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    return {
        "git_sync_enabled": proj.git_sync_enabled,
        "last_git_sync_at": proj.last_git_sync_at.isoformat() if proj.last_git_sync_at else None,
        "last_git_sync_status": proj.last_git_sync_status,
        "last_git_sync_error": proj.last_git_sync_error,
    }


@router.post("/{project_id}/git/publish/test")
async def test_publish_connection(
    project_id: str,
    body: TestPublishConnectionRequest | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    from app.projects.git_sync import test_project_publish_connection
    return await test_project_publish_connection(_project_for_publish_test(proj, body))


@router.post("/{project_id}/git/publish")
async def trigger_git_publish(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    import asyncio
    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    if not proj.publish_repo_url:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置发布仓库")
    if not proj.publish_auth_token:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "未配置发布仓库访问凭证")
    from app.projects.git_sync import publish_project_to_git, _get_sync_lock
    lock = _get_sync_lock(f"{project_id}:publish")
    if lock.locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "该项目已有发布正在执行")
    asyncio.create_task(publish_project_to_git(project_id, triggered_by=user.id))
    return {"status": "started"}


@router.get("/{project_id}/git/publish/status")
async def get_git_publish_status(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    return {
        "publish_enabled": proj.publish_enabled,
        "last_publish_at": proj.last_publish_at.isoformat() if proj.last_publish_at else None,
        "last_publish_status": proj.last_publish_status,
        "last_publish_error": proj.last_publish_error,
    }


# ── Sub-projects (module split) ────────────────────────────────────────────


class ModuleCandidateResponse(BaseModel):
    scope: str
    name: str
    md_count: int
    depth: int


class ModuleCandidatesResponse(BaseModel):
    candidates: list[ModuleCandidateResponse]
    uncovered: list[ModuleCandidateResponse]
    total_markdown: int
    threshold: int
    floor: int


class SubProjectBulkItem(BaseModel):
    scope: str = Field(min_length=1, max_length=512)
    name: str = Field(min_length=1, max_length=128)


class SubProjectBulkRequest(BaseModel):
    modules: list[SubProjectBulkItem] = Field(min_length=1)


class SubProjectBulkResponse(BaseModel):
    created: list[ProjectResponse]
    skipped: list[str]
    aggregate_agent_id: str | None = None


async def _parent_source_root(db: AsyncSession, project: Project) -> Path:
    """Checkout root used to compute module candidates for ``project``."""
    repos = await source_repo_service.list_source_repositories(db, project)
    if not repos:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No source repository configured")
    return await source_repo_service.project_source_root(db, project, repos[0])


@router.get("/{project_id}/module-candidates", response_model=ModuleCandidatesResponse)
async def get_module_candidates(
    project_id: str,
    threshold: int | None = Query(default=None, ge=1),
    floor: int | None = Query(default=None, ge=1),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Propose directory scopes that can become sub-projects."""
    from app.config import get_config
    from app.projects.module_split import count_markdown, propose_modules, uncovered_modules

    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    if proj.parent_project_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Sub-projects cannot be split further"
        )

    cfg = get_config().ingest
    th = threshold or cfg.module_split_threshold
    fl = floor or cfg.module_split_floor

    root = await _parent_source_root(db, proj)
    if not root.is_dir():
        raise HTTPException(status.HTTP_409_CONFLICT, "Source repository is not checked out yet")

    candidates = propose_modules(root, threshold=th, floor=fl)
    existing_scopes = {
        p.source_scope
        for p in (
            await db.execute(select(Project).where(Project.parent_project_id == proj.id))
        ).scalars().all()
    }
    # "Uncovered" = what the parent project still compiles after the proposed
    # modules are created (existing sub-project scopes count as covered too).
    covered_scopes = sorted(existing_scopes | {c.scope for c in candidates})
    uncovered = uncovered_modules(root, covered_scopes, floor=1)

    return ModuleCandidatesResponse(
        candidates=[ModuleCandidateResponse(**c.as_dict()) for c in candidates],
        uncovered=[ModuleCandidateResponse(**u.as_dict()) for u in uncovered],
        total_markdown=count_markdown(root),
        threshold=th,
        floor=fl,
    )


@router.post(
    "/{project_id}/sub-projects/bulk",
    response_model=SubProjectBulkResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_sub_projects_bulk(
    project_id: str,
    body: SubProjectBulkRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create several sub-projects at once. Existing scopes are skipped."""
    from app.projects.aggregate import sync_aggregate_agent
    from app.projects.module_split import normalize_scope

    await service.check_membership(db, project_id, user, require="owner")
    parent = await service.get_project_or_404(db, project_id)
    if parent.parent_project_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Nested sub-projects are not supported")

    existing = {
        p.source_scope: p
        for p in (
            await db.execute(select(Project).where(Project.parent_project_id == parent.id))
        ).scalars().all()
    }

    created: list[Project] = []
    skipped: list[str] = []
    for item in body.modules:
        try:
            scope = normalize_scope(item.scope)
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
        if not scope:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "scope is required")
        if scope in existing:
            skipped.append(scope)
            continue

        base_slug = re.sub(r"[^a-z0-9]+", "-", f"{parent.slug}-{scope}".lower()).strip("-")
        slug = base_slug[:110]
        suffix = 2
        while (
            await db.execute(select(Project.id).where(Project.slug == slug))
        ).scalar_one_or_none():
            slug = f"{base_slug[:106]}-{suffix}"
            suffix += 1

        child = await service.create_project(
            db,
            name=item.name,
            slug=slug,
            description=f"{parent.name} / {scope}",
            user=user,
            parent_project_id=parent.id,
            source_scope=scope,
        )
        created.append(child)
        existing[scope] = child

    agent = await sync_aggregate_agent(db, parent, user_id=user.id)
    return SubProjectBulkResponse(
        created=[await _build_project_response(db, p) for p in created],
        skipped=skipped,
        aggregate_agent_id=agent.id if agent else None,
    )


@router.post("/{project_id}/aggregate-agent")
async def rebuild_aggregate_agent(
    project_id: str,
    recreate: bool = Query(default=False),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create/refresh the parent project's aggregate Agent."""
    from app.projects.aggregate import sync_aggregate_agent

    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    agent = await sync_aggregate_agent(db, proj, user_id=user.id, recreate=recreate)
    if agent is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Project has no sub-projects to aggregate"
        )
    return {"aggregate_agent_id": agent.id, "name": agent.name}


@router.get("/{project_id}/sub-projects", response_model=list[ProjectResponse])
async def list_sub_projects(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await service.check_membership(db, project_id, user)
    proj = await service.get_project_or_404(db, project_id)
    children = await source_repo_service.list_sub_projects(db, proj)
    return [await _build_project_response(db, child) for child in children]


@router.post("/{project_id}/sub-projects/pause")
async def pause_sub_projects(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from app.ingest.queue import ingest_queue

    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    children = await source_repo_service.list_sub_projects(db, proj)
    results = []
    for child in children:
        results.append({"project_id": child.id, **(await ingest_queue.pause_project(child.id))})
    return {"paused": results}


@router.post("/{project_id}/sub-projects/resume")
async def resume_sub_projects(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    from app.ingest.queue import ingest_queue

    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    children = await source_repo_service.list_sub_projects(db, proj)
    results = []
    for child in children:
        results.append(
            {"project_id": child.id, "scheduled": await ingest_queue.resume_project(child.id, child.disk_path)}
        )
    return {"resumed": results}


@router.post("/{project_id}/sub-projects/compile-all", status_code=status.HTTP_202_ACCEPTED)
async def compile_all_sub_projects(
    project_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Enqueue every uncompiled/updated/failed file of every sub-project."""
    from app.ingest.enqueue_service import execute_ingest_enqueue
    from app.ingest.router import EnqueueFilesRequest

    await service.check_membership(db, project_id, user, require="owner")
    proj = await service.get_project_or_404(db, project_id)
    children = await source_repo_service.list_sub_projects(db, proj)
    if not children:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Project has no sub-projects")

    results = []
    for child in children:
        repos = await source_repo_service.list_source_repositories(db, child)
        if not repos:
            results.append({"project_id": child.id, "enqueued": 0, "error": "no source repository"})
            continue
        repo = repos[0]
        try:
            body = EnqueueFilesRequest(
                source_kind="remote",
                source_repo_id=repo.id,
                all=True,
                status="not_queued",
            )
            outcome = await execute_ingest_enqueue(child.id, body, user.id, db=db)
            results.append({
                "project_id": child.id,
                "enqueued": outcome.get("count", 0),
            })
        except HTTPException as exc:
            results.append({"project_id": child.id, "enqueued": 0, "error": str(exc.detail)[:300]})
        except Exception as exc:  # noqa: BLE001
            results.append({"project_id": child.id, "enqueued": 0, "error": str(exc)[:300]})
    return {"results": results}
