"""Owner-private, create-only capture-session checkpoints.

A bounded local file exchange for a passive plan -> reviewed-evidence pointer.
This module never launches specialists, interprets media, approves content,
writes destination records or touches the operational SQLite database.
It requires an existing explicit owner-controlled directory outside Git.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any

from .sessions import (
    MAX_SESSION_BYTES, make_capture_session, validate_capture_session,
    CaptureSessionError,
)

_SESSION_ID = re.compile(r"capsession_[0-9a-f]{64}\Z")
_BOUND = "handoff"
_PLAN = "plan"
_LIMIT = MAX_SESSION_BYTES + 1


class SessionCheckpointError(RuntimeError):
    """Non-sensitive, fixed-code failure for private checkpoint operations."""


def _fail(code: str) -> None:
    raise SessionCheckpointError("Session checkpoint refused: " + code)


def _is_link(path: Path, info: os.stat_result) -> bool:
    return (
        stat.S_ISLNK(info.st_mode)
        or bool(
            getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        )
    )


def _root(root: Path | str) -> tuple[Path, tuple[int, int]]:
    """Require a pre-existing, non-linked directory outside a Git checkout."""
    try:
        path = Path(root)
        if (not path.is_absolute() or ".." in path.parts
                or path == Path(path.anchor)):
            _fail("root-scope")
        for ancestor in (path, *path.parents):
            info = ancestor.lstat()
            if not stat.S_ISDIR(info.st_mode) or _is_link(ancestor, info):
                _fail("root-unsafe")
            if (ancestor / ".git").exists() or (ancestor / ".git").is_symlink():
                _fail("root-in-checkout")
        info = path.lstat()
        return path, (info.st_dev, info.st_ino)
    except SessionCheckpointError:
        raise
    except (OSError, TypeError, ValueError):
        _fail("root-unavailable")


def _assert_root_identity(root: Path, expected: tuple[int, int]) -> None:
    observed, identity = _root(root)
    if observed != root or identity != expected:
        _fail("root-changed")


def _path(root: Path, session_id: str, stage: str) -> Path:
    if (type(session_id) is not str
            or not _SESSION_ID.fullmatch(session_id)):
        _fail("session-id")
    if stage not in {_PLAN, _BOUND}:
        _fail("stage")
    return root / f"{session_id}.{stage}.json"


def _canonical_bytes(session: Any) -> bytes:
    try:
        snapshot = validate_capture_session(session)
        data = (json.dumps(
            snapshot, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ) + "\n").encode("utf-8")
        if len(data) > _LIMIT:
            _fail("size")
        return data
    except SessionCheckpointError:
        raise
    except (CaptureSessionError, ValueError, TypeError,
            UnicodeError, RecursionError, OverflowError):
        _fail("invalid-session")


def _read_file(path: Path) -> dict:
    """Read bounded bytes and recheck file identity before interpreting."""
    try:
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode) or _is_link(path, before)
                or before.st_nlink != 1 or before.st_size > _LIMIT):
            _fail("file-unsafe")
        with path.open("rb") as handle:
            data = handle.read(_LIMIT + 1)
        after = path.lstat()
        original = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        now = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if (original != now or len(data) != before.st_size
                or len(data) > _LIMIT or _is_link(path, after)
                or after.st_nlink != 1):
            _fail("file-changed")
        from .sessions import load_capture_session
        session = load_capture_session(data)
        if _canonical_bytes(session) != data:
            _fail("file-noncanonical")
        return session
    except SessionCheckpointError:
        raise
    except (OSError, CaptureSessionError, TypeError, ValueError,
            UnicodeError, RecursionError):
        _fail("file-unreadable")


def _existing(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _publish(root: Path, identity: tuple[int, int], path: Path, data: bytes) -> bool:
    """Publish an already-fsynced regular file with a no-replace hardlink."""
    if _existing(path):
        if _canonical_bytes(_read_file(path)) != data:
            _fail("content-conflict")
        return False
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".session-", suffix=".partial", dir=root,
        )
    except OSError:
        _fail("write-unavailable")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _assert_root_identity(root, identity)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if _canonical_bytes(_read_file(path)) != data:
                _fail("content-conflict")
            return False
        except OSError:
            _fail("write-unavailable")
        return True
    finally:
        temporary.unlink(missing_ok=True)


def _load_plan(root: Path, session_id: str) -> dict:
    path = _path(root, session_id, _PLAN)
    if not _existing(path):
        _fail("missing-plan")
    plan = _read_file(path)
    if plan["session_id"] != session_id or plan["handoff"] is not None:
        _fail("plan-inconsistent")
    return plan


def _expected_plan(session: dict) -> dict:
    try:
        return make_capture_session(
            session["plan"]["sources"],
            session["plan"]["requested_capabilities"],
            purpose=session["purpose"],
        )
    except (CaptureSessionError, TypeError, KeyError, ValueError):
        _fail("invalid-session")


def save_capture_session_checkpoint(root: Path | str, session: Any) -> dict[str, Any]:
    """Save plan or bound stage, never replacing existing source/evidence bytes.

    Existing root is an explicit owner-private directory outside source trees.
    Returns only fixed status and digest of persisted bytes; no paths or content.
    A bound handoff requires an earlier exact plan snapshot and cannot overwrite
    an existing divergent bound result.
    """
    data = _canonical_bytes(session)
    validated = validate_capture_session(session)
    stage = _BOUND if validated["handoff"] is not None else _PLAN
    directory, identity = _root(root)
    path = _path(directory, validated["session_id"], stage)
    if stage == _BOUND:
        original = _load_plan(directory, validated["session_id"])
        if original != _expected_plan(validated):
            _fail("plan-conflict")
    _assert_root_identity(directory, identity)
    created = _publish(directory, identity, path, data)
    return {
        "stage": stage,
        "status": "created" if created else "unchanged",
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def load_capture_session_checkpoint(root: Path | str, session_id: str) -> dict:
    """Reload the newest complete, immutable stage from a private directory."""
    directory, identity = _root(root)
    _path(directory, session_id, _PLAN)  # Refuse path or ID injection.
    plan = _load_plan(directory, session_id)
    bound_path = _path(directory, session_id, _BOUND)
    if not _existing(bound_path):
        _assert_root_identity(directory, identity)
        return plan
    bound = _read_file(bound_path)
    if (bound["handoff"] is None or bound["session_id"] != session_id
            or _expected_plan(bound) != plan):
        _fail("handoff-inconsistent")
    _assert_root_identity(directory, identity)
    return bound

def inspect_capture_session_checkpoint(
    root: Path | str, session_id: str, *, expected_plan: Any = None,
) -> dict[str, Any]:
    """Read-only canonical checkpoint digests for private reconciliation.

    Uses the existing bounded, no-follow, create-only checkpoint *reader*.
    SHA values describe the verified-on-read canonical file bytes, not
    signatures, review authentication, file leases, or execution permission.
    An optional independently constructed plan must match exactly.
    """
    latest = load_capture_session_checkpoint(root, session_id)
    plan = _expected_plan(latest)
    if expected_plan is not None:
        try:
            checked = validate_capture_session(expected_plan)
        except (CaptureSessionError, TypeError, ValueError, RecursionError):
            _fail("expected-plan-invalid")
        if checked["handoff"] is not None or checked != plan:
            _fail("plan-conflict")
    bound = latest["handoff"] is not None
    return {
        "session_id": latest["session_id"],
        "checkpoint_stage": _BOUND if bound else _PLAN,
        "session_status": latest["status"],
        "plan_sha256": hashlib.sha256(_canonical_bytes(plan)).hexdigest(),
        "handoff_sha256": (
            hashlib.sha256(_canonical_bytes(latest)).hexdigest()
            if bound else None
        ),
        "requires_review": True,
        "execution_authorized": False,
        "delivery_authorized": False,
    }
