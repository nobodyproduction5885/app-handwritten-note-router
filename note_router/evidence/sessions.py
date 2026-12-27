"""Passive, source-bound capture-session handoff bookkeeping.

No filesystem access, specialist dispatch, OCR, text verification, approval,
routing, or delivery. These snapshots are *not* authenticated receipts.
Private source IDs, hashes, and processor IDs must stay outside Git.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import re
from typing import Any

from .capabilities import CapabilityPlanError, plan_capture_capabilities
from .contract import ContractError, MAX_JSON_BYTES, validate_request, validate_result

SESSION_VERSION = "capture-session-v0"
MAX_SESSION_BYTES = MAX_JSON_BYTES
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MAX_ID = 256


class CaptureSessionError(ValueError):
    """Fixed-field error; never interpolate private source IDs or note text."""


def _invalid(field: str) -> None:
    raise CaptureSessionError(f"Invalid capture session field: {field}")


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _status(plan: dict, handoff: dict | None) -> str:
    if handoff is not None:
        return "semantic_review_required"
    steps = [step for step in plan["steps"] if step["capability"] == "semantic_interpretation"]
    if not steps:
        return "needs_capability_selection" if not plan["requested_capabilities"] else "no_semantic_handoff_requested"
    if all(step["status"] == "blocked_unsupported_source_type" for step in steps):
        return "unsupported_source"
    return "awaiting_verified_evidence"


def make_capture_session(
    sources: Any,
    requested_capabilities: Any,
    *,
    purpose: str = "evaluation",
) -> dict:
    """Create an inert, deterministic metadata snapshot of an explicit plan.

    purpose='capture' describes proposed future use, not authority to run OCR
    or create a destination object. No on-disk store is implemented in this slice.
    """
    if type(purpose) is not str or purpose not in {"evaluation", "capture"}:
        _invalid("purpose")
    try:
        plan = plan_capture_capabilities(sources, requested_capabilities)
    except (CapabilityPlanError, ValueError, TypeError):
        _invalid("plan")
    session_id = "capsession_" + _fingerprint([SESSION_VERSION, purpose, plan["plan_id"]])
    return {
        "session_version": SESSION_VERSION,
        "session_id": session_id,
        "purpose": purpose,
        "plan": plan,
        "handoff": None,
        "status": _status(plan, None),
        "requires_review": True,
        "execution_authorized": False,
        "delivery_authorized": False,
    }


def validate_capture_session(value: Any) -> dict:
    """Validate and detach a serializable session without treating it as consent."""
    if type(value) is not dict or set(value) != {
        "session_version", "session_id", "purpose", "plan", "handoff",
        "status", "requires_review", "execution_authorized", "delivery_authorized",
    }:
        _invalid("keys")
    if value["session_version"] != SESSION_VERSION:
        _invalid("session_version")
    purpose = value["purpose"]
    if type(purpose) is not str or purpose not in {"evaluation", "capture"}:
        _invalid("purpose")
    plan = value["plan"]
    if type(plan) is not dict or set(plan) != {
        "plan_version", "plan_id", "sources", "requested_capabilities",
        "steps", "status", "requires_review", "execution_authorized",
        "delivery_authorized",
    }:
        _invalid("plan")
    try:
        expected_plan = plan_capture_capabilities(plan["sources"], plan["requested_capabilities"])
    except (CapabilityPlanError, KeyError, TypeError, ValueError):
        _invalid("plan")
    if plan != expected_plan:
        _invalid("plan_snapshot")
    expected_id = "capsession_" + _fingerprint([SESSION_VERSION, purpose, expected_plan["plan_id"]])
    if value["session_id"] != expected_id:
        _invalid("session_id")
    if (value["requires_review"] is not True
            or value["execution_authorized"] is not False
            or value["delivery_authorized"] is not False):
        _invalid("authorization")
    handoff = value["handoff"]
    if handoff is not None:
        if type(handoff) is not dict or set(handoff) != {
            "contract_version", "request_id", "correlation_id", "result_id",
            "request_sha256", "result_sha256", "result_status",
            "evidence_count", "interpretation_count", "failure_count",
        }:
            _invalid("handoff")
        if handoff["contract_version"] != "capture-evidence-v0":
            _invalid("handoff.contract_version")
        for field in ("request_id", "correlation_id", "result_id"):
            identifier = handoff[field]
            if type(identifier) is not str or not (1 <= len(identifier) <= _MAX_ID):
                _invalid("handoff." + field)
        for field in ("request_sha256", "result_sha256"):
            if type(handoff[field]) is not str or not _SHA256.fullmatch(handoff[field]):
                _invalid("handoff." + field)
        if (type(handoff["result_status"]) is not str
                or handoff["result_status"] not in {"completed", "needs_review", "partial", "failed"}):
            _invalid("handoff.result_status")
        for field, bound in (("evidence_count", 1024), ("interpretation_count", 4096), ("failure_count", 1025)):
            count = handoff[field]
            if type(count) is not int or not 0 <= count <= bound:
                _invalid("handoff." + field)
        if "semantic_interpretation" not in expected_plan["requested_capabilities"]:
            _invalid("handoff.capability")
    if value["status"] != _status(expected_plan, handoff):
        _invalid("status")
    detached = deepcopy(value)
    try:
        size = len(json.dumps(detached, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (ValueError, TypeError, UnicodeError, RecursionError, OverflowError):
        _invalid("json")
    if size > MAX_SESSION_BYTES:
        _invalid("size")
    return detached


def bind_semantic_handoff(session: Any, request: Any, result: Any) -> dict:
    """Record verified *contract shapes* without implying the result is trusted.

    Full source snapshots must exactly match the caller's passive plan.
    Region text must have an explicit producer text-review state of 'verified'.
    The validator does not authenticate that claim or permit any next action.
    """
    current = validate_capture_session(session)
    steps = [step for step in current["plan"]["steps"] if step["capability"] == "semantic_interpretation"]
    if not steps or any(step["status"] == "blocked_unsupported_source_type" for step in steps):
        _invalid("handoff.capability")
    try:
        checked_request = validate_request(request)
        checked_result = validate_result(result, request=checked_request)
    except (ContractError, ValueError, TypeError, RecursionError, OverflowError):
        _invalid("handoff.contract")
    if checked_request["sources"] != current["plan"]["sources"]:
        _invalid("handoff.source_snapshot")
    evidence = checked_request["evidence"]
    if not evidence or any(fragment["review_state"]["text_review"] != "verified" for fragment in evidence):
        _invalid("handoff.verified_evidence")
    # The result timestamp is not semantic material; a deterministic processor
    # retry may produce the same result at another created_at.
    result_material = dict(checked_result)
    result_material.pop("created_at", None)
    candidate = {
        "contract_version": "capture-evidence-v0",
        "request_id": checked_request["request_id"],
        "correlation_id": checked_request["correlation_id"],
        "result_id": checked_result["result_id"],
        "request_sha256": _fingerprint(checked_request),
        "result_sha256": _fingerprint(result_material),
        "result_status": checked_result["status"],
        "evidence_count": len(evidence),
        "interpretation_count": len(checked_result["interpretations"]),
        "failure_count": len(checked_result["failures"]),
    }
    existing = current["handoff"]
    if existing is not None:
        if existing != candidate:
            _invalid("handoff.conflict")
        return current
    current["handoff"] = candidate
    current["status"] = _status(current["plan"], candidate)
    return validate_capture_session(current)


def load_capture_session(payload: str | bytes) -> dict:
    """Strict JSON load for a private stored snapshot; never performs storage I/O."""
    if type(payload) not in (str, bytes):
        _invalid("json")
    try:
        encoded = payload.encode("utf-8") if isinstance(payload, str) else payload
    except UnicodeError:
        _invalid("json")
    if len(encoded) > MAX_SESSION_BYTES:
        _invalid("size")
    try:
        def reject_duplicate_pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, member in items:
                if key in result:
                    _invalid("json")
                result[key] = member
            return result

        def reject_constant(_: str) -> None:
            _invalid("json")

        parsed = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=reject_duplicate_pairs,
            parse_constant=reject_constant,
        )
    except (UnicodeError, ValueError, TypeError, RecursionError, OverflowError):
        _invalid("json")
    return validate_capture_session(parsed)
