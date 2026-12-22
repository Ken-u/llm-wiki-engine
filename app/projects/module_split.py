"""Module (sub-project) splitting rules for large source repositories.

A huge documentation repository is usually organised as modules (directories).
This module proposes directory scopes that can be turned into sub-projects so
each module compiles with its own wiki and its own ingest queue.

The algorithm is deterministic and re-computable:

    walk(d):
        n = markdown files under d (recursive)
        if n == 0:            stop (empty directory, no sub-project)
        if n <= threshold:    d is small enough -> one bucket
        children = subdirectories of d
        if no children:       d cannot be split further -> one bucket
        else:                 recurse into children

Buckets smaller than ``floor`` are dropped and left to the parent project so
that a repository does not explode into many tiny sub-projects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Directories that never contain compilable documentation.
_IGNORED_DIR_NAMES = frozenset({".git", "node_modules", "__pycache__", ".llm-wiki"})


@dataclass(frozen=True)
class ModuleCandidate:
    """One proposed sub-project scope."""

    scope: str
    name: str
    md_count: int
    depth: int

    def as_dict(self) -> dict[str, object]:
        return {
            "scope": self.scope,
            "name": self.name,
            "md_count": self.md_count,
            "depth": self.depth,
        }


def count_markdown(directory: Path) -> int:
    """Count markdown files under ``directory`` (recursive, ignoring build dirs)."""
    if not directory.is_dir():
        return 0
    total = 0
    for path in directory.rglob("*.md"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(directory).parts
        if any(part in _IGNORED_DIR_NAMES for part in rel_parts):
            continue
        total += 1
    return total


def _iter_child_dirs(directory: Path) -> list[Path]:
    return sorted(
        (
            child
            for child in directory.iterdir()
            if child.is_dir() and child.name not in _IGNORED_DIR_NAMES
        ),
        key=lambda p: p.name.lower(),
    )


def _bucket_name(scope: str, used: set[str]) -> str:
    """Derive a human friendly name from a scope, de-duplicating collisions."""
    segments = [seg for seg in scope.split("/") if seg]
    base = segments[-1] if segments else scope
    if "/ (直属)" in scope or scope.endswith("(直属)"):
        base = segments[-2] if len(segments) > 1 else base
    name = base
    if name in used and len(segments) > 1:
        name = f"{segments[-2]}/{segments[-1]}"
    suffix = 2
    while name in used:
        name = f"{base}-{suffix}"
        suffix += 1
    used.add(name)
    return name


def _walk(
    directory: Path,
    root: Path,
    *,
    threshold: int,
    floor: int,
    max_depth: int,
    depth: int,
    buckets: list[tuple[str, int, int]],
) -> None:
    count = count_markdown(directory)
    if count == 0:
        return
    if count <= threshold or depth >= max_depth:
        if count >= floor:
            buckets.append((directory.relative_to(root).as_posix(), count, depth))
        return
    children = _iter_child_dirs(directory)
    if not children:
        if count >= floor:
            buckets.append((directory.relative_to(root).as_posix(), count, depth))
        return
    before = len(buckets)
    for child in children:
        _walk(
            child,
            root,
            threshold=threshold,
            floor=floor,
            max_depth=max_depth,
            depth=depth + 1,
            buckets=buckets,
        )
    # Children produced nothing usable (all below floor): keep this directory
    # as a bucket so its documents are not silently dropped.
    if len(buckets) == before and count >= floor:
        buckets.append((directory.relative_to(root).as_posix(), count, depth))


def propose_modules(
    root: Path,
    *,
    threshold: int = 100,
    floor: int = 5,
    max_depth: int = 6,
) -> list[ModuleCandidate]:
    """Propose directory scopes for sub-projects (largest first)."""
    root = Path(root)
    if not root.is_dir():
        return []

    buckets: list[tuple[str, int, int]] = []
    for child in _iter_child_dirs(root):
        _walk(
            child,
            root,
            threshold=threshold,
            floor=floor,
            max_depth=max_depth,
            depth=1,
            buckets=buckets,
        )

    buckets.sort(key=lambda item: (-item[1], item[0]))
    used_names: set[str] = set()
    candidates: list[ModuleCandidate] = []
    for scope, count, depth in buckets:
        candidates.append(
            ModuleCandidate(
                scope=scope,
                name=_bucket_name(scope, used_names),
                md_count=count,
                depth=depth,
            )
        )
    return candidates


def scope_covers(scope: str, identity: str) -> bool:
    """True when ``identity`` (repo-relative path) lives inside ``scope``."""
    normalized_scope = scope.strip().strip("/")
    if not normalized_scope:
        return True
    normalized_identity = identity.strip().lstrip("/")
    if normalized_identity == normalized_scope:
        return True
    return normalized_identity.startswith(normalized_scope + "/")


def uncovered_modules(
    root: Path,
    scopes: list[str],
    *,
    floor: int = 1,
) -> list[ModuleCandidate]:
    """Directories whose markdown files are not covered by any scope.

    These files stay with the parent project. Returned entries are grouped by
    top-most uncovered directory so the UI can show a short list.
    """
    root = Path(root)
    if not root.is_dir():
        return []

    covered_roots = [s.strip().strip("/") for s in scopes if s.strip().strip("/")]
    buckets: list[tuple[str, int, int]] = []

    def is_covered(rel: str) -> bool:
        return any(scope_covers(scope, rel) for scope in covered_roots)

    for child in _iter_child_dirs(root):
        rel = child.relative_to(root).as_posix()
        if is_covered(rel):
            continue
        # If a deeper scope is already covered, only count the leftovers.
        count = 0
        for path in child.rglob("*.md"):
            if not path.is_file():
                continue
            parts = path.relative_to(root).parts
            if any(part in _IGNORED_DIR_NAMES for part in parts):
                continue
            if is_covered(path.relative_to(root).as_posix()):
                continue
            count += 1
        if count >= floor:
            buckets.append((rel, count, 1))

    buckets.sort(key=lambda item: (-item[1], item[0]))
    used_names: set[str] = set()
    return [
        ModuleCandidate(
            scope=scope,
            name=_bucket_name(scope, used_names),
            md_count=count,
            depth=depth,
        )
        for scope, count, depth in buckets
    ]


def normalize_scope(scope: str) -> str:
    """Validate and normalise a scope string. Raises ValueError when invalid."""
    raw = (scope or "").strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    if raw.startswith("/"):
        # Absolute paths must never be accepted as a relative scope.
        raise ValueError(f"Invalid scope: {scope}")
    normalized = raw.strip("/")
    if not normalized:
        return ""
    if normalized.startswith("..") or "/../" in normalized or normalized.endswith("/.."):
        raise ValueError(f"Invalid scope: {scope}")
    for part in normalized.split("/"):
        if part in ("", ".", ".."):
            raise ValueError(f"Invalid scope: {scope}")
    return normalized


def resolve_scope_dir(root: Path, scope: str) -> Path:
    """Resolve a scope inside ``root`` and reject traversal / missing dirs."""
    root_path = Path(root).resolve()
    normalized = normalize_scope(scope)
    target = (root_path / normalized).resolve() if normalized else root_path
    try:
        target.relative_to(root_path)
    except ValueError:
        raise ValueError(f"Invalid scope: {scope}") from None
    return target
