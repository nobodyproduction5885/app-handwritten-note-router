"""Opt-in attachment of an existing managed text capture to a passive session.

This is an HNR-owned *producer identity adapter*, not a Folio interface.
It never reads the original inbox path, invokes a recognition provider,
interprets text, changes operational route state, or creates a destination
receipt. Real image/page geometry is not available from HNR's capture row.
"""
from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import TYPE_CHECKING, Any

from .pipeline import IngestionError, _bounded_sha256, _is_unsafe_file, _media_type
from .store import StoreError
from ..evidence import (
    CaptureSessionError, SessionCheckpointError,
    make_capture_session, save_capture_session_checkpoint,
    load_capture_session_checkpoint, bind_semantic_handoff,
    inspect_capture_session_checkpoint,
)

if TYPE_CHECKING:
    from .pipeline import OperationalRouter

_CAPTURE_ID = re.compile(r"cap_[0-9a-f]{24}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_ALLOWED_EXTENSIONS = {".txt", ".md"}
_TEXT_MEDIA = {"text/plain", "text/markdown"}
_SOURCE_AUTHORITY = "handwritten-note-router"


class CaptureAttachmentError(ValueError):
    """Fixed-code refusal; never include an absolute path or private text."""


def _refuse(reason: str) -> None:
    raise CaptureAttachmentError("Managed capture attachment refused: " + reason)


def _within(candidate: Path, owner: Path) -> bool:
    return candidate == owner or owner in candidate.parents


def _prepared_text_plan(
    router: OperationalRouter,
    capture_id: str,
    checkpoint_root: str | Path,
    requested_capabilities: list[str],
    purpose: str,
) -> tuple[dict[str, Any], Path]:
    """Verify existing managed source and derive a passive, inert session.

    No source path from the inbox is read; any missing or conflicting managed
    byte identity stops both first-stage and later reviewed-result bindings.
    """
    if type(capture_id) is not str or not _CAPTURE_ID.fullmatch(capture_id):
        _refuse("capture-id")

    # The existing runtime is the sole source of capture identity. Never
    # resolve or read the user-supplied source_path: it may have changed.
    try:
        capture = router.store.get_capture(capture_id)
    except (OSError, ValueError, sqlite3.Error, StoreError):
        _refuse("capture-unavailable")
    if capture is None:
        _refuse("capture-unknown")
    if capture.get("status") == "processing":
        _refuse("capture-in-progress")

    digest = capture.get("sha256")
    if type(digest) is not str or not _DIGEST.fullmatch(digest):
        _refuse("capture-digest")
    if capture_id != "cap_" + digest[:24]:
        _refuse("capture-identity")

    raw_path = capture.get("managed_path")
    media_type = capture.get("media_type")
    if type(raw_path) is not str or type(media_type) is not str:
        _refuse("managed-source")
    try:
        managed = Path(raw_path)
    except (TypeError, ValueError):
        _refuse("managed-source")
    if (not managed.is_absolute() or managed.suffix.lower() not in _ALLOWED_EXTENSIONS
            or media_type not in _TEXT_MEDIA):
        _refuse("unsupported-media")

    # The recorded managed location must match the runtime's exact immutable
    # original location, not the inbox, a derivative or an arbitrary file.
    expected = router.config.originals_dir / (capture_id + managed.suffix.lower())
    if managed != expected or managed.parent != router.config.originals_dir:
        _refuse("managed-location")
    if (_media_type(managed) != media_type
            or _is_unsafe_file(router.config.data_dir)
            or _is_unsafe_file(router.config.originals_dir)):
        _refuse("managed-location")
    try:
        if managed.stat().st_nlink != 1:
            _refuse("managed-link")
        actual, _ = _bounded_sha256(managed, router.config.max_file_bytes)
    except CaptureAttachmentError:
        raise
    except (OSError, IngestionError, ValueError):
        _refuse("managed-bytes")
    if actual != digest:
        _refuse("managed-digest-conflict")

    # An external checkpoint folder must not overlap an active runtime or
    # watched inbox. The checkpoint store itself rejects linked roots, Git
    # checkout descendants and malformed JSON.
    try:
        root = Path(checkpoint_root)
    except (TypeError, ValueError):
        _refuse("checkpoint-root")
    if not root.is_absolute() or ".." in root.parts:
        _refuse("checkpoint-root")
    if (_within(root, router.config.data_dir)
            or _within(root, router.config.inbox_dir)
            or _within(router.config.data_dir, root)
            or _within(router.config.inbox_dir, root)):
        _refuse("checkpoint-overlap")

    source = {
        "source_id": capture_id,
        "authority": _SOURCE_AUTHORITY,
        "media_type": media_type,
        "revision": "sha256-" + digest,
        "coordinate_basis": {"units": "none"},
        "content_hash": {"algorithm": "sha256", "digest": digest},
    }
    try:
        plan = make_capture_session(
            [source], requested_capabilities, purpose=purpose,
        )
    except (CaptureSessionError, ValueError, TypeError, RecursionError):
        _refuse("checkpoint-rejected")
    return plan, root


def checkpoint_existing_text_capture(
    router: OperationalRouter,
    capture_id: str,
    checkpoint_root: str | Path,
    requested_capabilities: list[str],
    *,
    purpose: str = "evaluation",
) -> dict[str, Any]:
    """Save an inert session plan for an existing verified managed text source.

    This remains an explicit opt-in operation and never triggers a processor,
    source recognition, route approval or destination delivery.
    """
    plan, root = _prepared_text_plan(
        router, capture_id, checkpoint_root, requested_capabilities, purpose,
    )
    try:
        saved = save_capture_session_checkpoint(root, plan)
    except (CaptureSessionError, SessionCheckpointError, OSError, ValueError):
        _refuse("checkpoint-rejected")

    # Treat the resulting identity as private correlation metadata, not an
    # authenticated source signature or a downstream delivery receipt.
    return {
        "session_id": plan["session_id"],
        "checkpoint_status": saved["status"],
        "checkpoint_stage": saved["stage"],
        "session_status": plan["status"],
        "requires_review": True,
        "execution_authorized": False,
        "delivery_authorized": False,
    }


def checkpoint_reviewed_text_handoff(
    router: OperationalRouter,
    capture_id: str,
    checkpoint_root: str | Path,
    requested_capabilities: list[str],
    request: Any,
    result: Any,
    *,
    purpose: str = "evaluation",
) -> dict[str, Any]:
    """Bind a separately supplied reviewed semantic result without executing.

    A prior, exact source-plan checkpoint is REQUIRED. Producer-declared text
    review is a contract condition, not independently authenticated human
    consent; the result remains review-required and cannot authorize routing.
    """
    plan, root = _prepared_text_plan(
        router, capture_id, checkpoint_root, requested_capabilities, purpose,
    )
    try:
        previous = load_capture_session_checkpoint(root, plan["session_id"])
    except (SessionCheckpointError, CaptureSessionError, OSError, ValueError):
        _refuse("checkpoint-not-ready")
    if (previous["session_id"] != plan["session_id"]
            or previous["plan"] != plan["plan"]
            or previous["purpose"] != plan["purpose"]):
        _refuse("checkpoint-plan-conflict")
    try:
        updated = bind_semantic_handoff(previous, request, result)
    except (CaptureSessionError, ValueError, TypeError, RecursionError):
        _refuse("handoff-invalid-or-conflicting")
    try:
        saved = save_capture_session_checkpoint(root, updated)
    except (SessionCheckpointError, CaptureSessionError, OSError, ValueError):
        _refuse("handoff-checkpoint-rejected")
    return {
        "session_id": updated["session_id"],
        "checkpoint_status": saved["status"],
        "checkpoint_stage": saved["stage"],
        "session_status": updated["status"],
        "requires_review": True,
        "execution_authorized": False,
        "delivery_authorized": False,
    }

def inspect_existing_text_capture_checkpoint(
    router: OperationalRouter,
    capture_id: str,
    checkpoint_root: str | Path,
    requested_capabilities: list[str],
    *,
    purpose: str = "evaluation",
) -> dict[str, Any]:
    """Reconcile immutable HNR-managed text against private stage bytes.

    This explicit, read-only operation does not register or transition a
    session, authenticate a review, launch a processor, or grant delivery.
    The returned digests are private checkpoint observations for a later,
    separately authorized operational-state reconciliation.
    """
    plan, root = _prepared_text_plan(
        router, capture_id, checkpoint_root, requested_capabilities, purpose,
    )
    try:
        observed = inspect_capture_session_checkpoint(
            root, plan["session_id"], expected_plan=plan,
        )
    except (CaptureSessionError, SessionCheckpointError, OSError, ValueError):
        _refuse("checkpoint-not-ready")
    source = plan["plan"]["sources"][0]
    return {
        "capture_id": capture_id,
        "source_sha256": source["content_hash"]["digest"],
        "session_id": observed["session_id"],
        "checkpoint_stage": observed["checkpoint_stage"],
        "session_status": observed["session_status"],
        "plan_sha256": observed["plan_sha256"],
        "handoff_sha256": observed["handoff_sha256"],
        "requires_review": True,
        "execution_authorized": False,
        "delivery_authorized": False,
    }
