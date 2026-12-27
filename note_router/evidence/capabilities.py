"""Pure source-independent capability planning, not dispatch or delivery.

SourceRef is the only source model. Caller-specified requested capabilities are
proposals for human review, never evidence that a source contains particular
content or permission to invoke a processor. Audio/video coordinate support
requires a future reviewed interchange contract.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, TypedDict

from .contract import ContractError, MAX_SOURCES, SourceRef, validate_source_ref

PLAN_VERSION = "capture-capability-plan-v0"

CAPABILITY_OWNERS: dict[str, str] = {
    "page_text_recognition": "app-document-ocr-workspace",
    "page_structure_review": "app-document-ocr-workspace",
    "semantic_interpretation": "app-handwritten-note-router",
}

_STATUS_PROPOSED = "proposed_for_review"
_STATUS_NEEDS_EVIDENCE = "blocked_needs_verified_evidence"
_STATUS_UNSUPPORTED = "blocked_unsupported_source_type"


class CapabilityPlanError(ValueError):
    """Fail-closed, fixed-field diagnostic; never echoes private input."""


class CapabilityStep(TypedDict):
    step_id: str
    source_id: str
    authority: str
    capability: str
    specialist: str
    status: Literal[
        "proposed_for_review",
        "blocked_needs_verified_evidence",
        "blocked_unsupported_source_type",
    ]
    prerequisite: str


class CapabilityPlan(TypedDict):
    plan_version: Literal["capture-capability-plan-v0"]
    plan_id: str
    sources: list[SourceRef]
    requested_capabilities: list[str]
    steps: list[CapabilityStep]
    status: Literal["needs_capability_selection", "review_required", "blocked"]
    requires_review: Literal[True]
    execution_authorized: Literal[False]
    delivery_authorized: Literal[False]


def _invalid(field: str) -> None:
    raise CapabilityPlanError(f"Invalid capture capability plan field: {field}")


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                   allow_nan=False).encode("utf-8")
    ).hexdigest()


def _proposal_state(source: SourceRef, capability: str) -> tuple[str, str]:
    media = source["media_type"]
    image = media.startswith("image/") and source["coordinate_basis"]["units"] == "source_pixel"
    text = media.startswith("text/") and source["coordinate_basis"]["units"] == "none"

    if capability in {"page_text_recognition", "page_structure_review"}:
        if image:
            return _STATUS_PROPOSED, "owner_review_before_processor_invocation"
        return _STATUS_UNSUPPORTED, "requires_source_pixel_image"

    if capability == "semantic_interpretation":
        # The source reference contains no verified text or fragment evidence.
        # An IMAGE is not automatically a note; a TEXT source is not automatically
        # a task. Both require an independently reviewed evidence request.
        if image or text:
            return _STATUS_NEEDS_EVIDENCE, "verified_evidence_request_required"
        return _STATUS_UNSUPPORTED, "supported_text_or_image_source_required"

    raise AssertionError("Capability was not prevalidated")


def plan_capture_capabilities(
    sources: Any,
    requested_capabilities: Any,
) -> CapabilityPlan:
    """Plan independent specialist capabilities without inspecting media or executing.

    Both arguments are explicit user/producer input. Empty requested capabilities
    are a first-class needs-selection outcome. Unknown capabilities and malformed
    source references fail closed rather than silently dropping work.

    Result snapshots are detached; returned plan IDs bind to the exact source
    descriptor snapshots and the caller's ordered capability requests.
    """
    if type(sources) is not list or not (1 <= len(sources) <= MAX_SOURCES):
        _invalid("sources")
    if type(requested_capabilities) is not list or len(requested_capabilities) > len(CAPABILITY_OWNERS):
        _invalid("requested_capabilities")

    requested: list[str] = []
    for capability in requested_capabilities:
        if type(capability) is not str or capability not in CAPABILITY_OWNERS:
            _invalid("requested_capabilities")
        if capability in requested:
            _invalid("duplicate_requested_capability")
        requested.append(capability)

    validated: list[SourceRef] = []
    source_ids: set[str] = set()
    for original in sources:
        try:
            source = validate_source_ref(original)
        except (ContractError, TypeError, ValueError):
            _invalid("sources.source_ref")
        if source["source_id"] in source_ids:
            _invalid("duplicate_source_id")
        source_ids.add(source["source_id"])
        validated.append(source)

    plan_id = "cap_" + _fingerprint([PLAN_VERSION, validated, requested])
    steps: list[CapabilityStep] = []
    for source in validated:
        for capability in requested:
            state, prerequisite = _proposal_state(source, capability)
            step_id = "capstep_" + _fingerprint([
                PLAN_VERSION, plan_id, source["authority"],
                source["source_id"], source["revision"], capability,
            ])[:32]
            steps.append({
                "step_id": step_id,
                "source_id": source["source_id"],
                "authority": source["authority"],
                "capability": capability,
                "specialist": CAPABILITY_OWNERS[capability],
                "status": state,
                "prerequisite": prerequisite,
            })

    if not requested:
        status = "needs_capability_selection"
    elif any(step["status"] == _STATUS_PROPOSED for step in steps):
        status = "review_required"
    else:
        status = "blocked"

    return {
        "plan_version": PLAN_VERSION,
        "plan_id": plan_id,
        "sources": validated,
        "requested_capabilities": requested,
        "steps": steps,
        "status": status,
        "requires_review": True,
        "execution_authorized": False,
        "delivery_authorized": False,
    }
