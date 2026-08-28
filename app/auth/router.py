"""Auth endpoints: register, login, me."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import (
    create_access_token,
    generate_api_token,
    get_current_user,
    hash_api_token,
    hash_password,
    require_admin,
    verify_password,
)
from app.auth.models import User, UserApiToken
from app.config import get_config
from app.database import get_db

router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterRequest(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=6, max_length=128)


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserResponse(BaseModel):
    id: int
    username: str
    role: str

    class Config:
        from_attributes = True


class ApiTokenStatusResponse(BaseModel):
    exists: bool
    created_at: str | None = None
    last_used_at: str | None = None


class ApiTokenResponse(ApiTokenStatusResponse):
    api_token: str


class PublicApiTokenResponse(BaseModel):
    exists: bool = True
    public_api_token: str


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(body: RegisterRequest, db: AsyncSession = Depends(get_db)):
    if not get_config().auth.allow_registration:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Registration disabled")

    exists = (await db.execute(select(User).where(User.username == body.username))).scalar_one_or_none()
    if exists:
        raise HTTPException(status.HTTP_409_CONFLICT, "Username already taken")

    user = User(username=body.username, password_hash=hash_password(body.password))
    db.add(user)
    await db.commit()
    await db.refresh(user)
    return TokenResponse(access_token=create_access_token(user.id))


@router.post("/login", response_model=TokenResponse)
async def login(body: LoginRequest, db: AsyncSession = Depends(get_db)):
    user = (await db.execute(select(User).where(User.username == body.username))).scalar_one_or_none()
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Bad credentials")
    return TokenResponse(access_token=create_access_token(user.id))


@router.get("/me", response_model=UserResponse)
async def me(user: User = Depends(get_current_user)):
    return user


@router.get("/api-token", response_model=ApiTokenStatusResponse)
async def get_api_token_status(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    token = (await db.execute(select(UserApiToken).where(UserApiToken.user_id == user.id))).scalar_one_or_none()
    if token is None:
        return ApiTokenStatusResponse(exists=False)
    return ApiTokenStatusResponse(
        exists=True,
        created_at=token.created_at.isoformat() if token.created_at else None,
        last_used_at=token.last_used_at.isoformat() if token.last_used_at else None,
    )


@router.post("/api-token/regenerate", response_model=ApiTokenResponse)
async def regenerate_api_token(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    raw_token = generate_api_token()
    token = (await db.execute(select(UserApiToken).where(UserApiToken.user_id == user.id))).scalar_one_or_none()
    if token is None:
        token = UserApiToken(user_id=user.id, token_hash=hash_api_token(raw_token))
        db.add(token)
    else:
        token.token_hash = hash_api_token(raw_token)
        token.last_used_at = None
    await db.commit()
    await db.refresh(token)
    return ApiTokenResponse(
        exists=True,
        api_token=raw_token,
        created_at=token.created_at.isoformat() if token.created_at else None,
        last_used_at=token.last_used_at.isoformat() if token.last_used_at else None,
    )


@router.post("/api-token/public/regenerate", response_model=PublicApiTokenResponse)
async def regenerate_public_api_token(
    user: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    """Admin-only scoped token: same identity, but MCP access is limited to
    public projects (safe to hand to external Agents)."""
    raw_token = generate_api_token()
    token = (await db.execute(select(UserApiToken).where(UserApiToken.user_id == user.id))).scalar_one_or_none()
    if token is None:
        token = UserApiToken(user_id=user.id, token_hash="", public_token_hash=hash_api_token(raw_token))
        db.add(token)
    else:
        token.public_token_hash = hash_api_token(raw_token)
    await db.commit()
    return PublicApiTokenResponse(public_api_token=raw_token)
