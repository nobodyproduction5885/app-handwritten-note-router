"""Evaluation-only, source-bound scoring for advisory Folio region grouping.

Nothing here reads or writes files, modifies saved evidence, approves grouping,
interprets notes, or delivers to destinations. Owner truth is an asserted local
record, not an authenticated attestation; missing truth remains unmeasured.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .contract import MAX_FRAGMENTS, validate_request
from .grouping import GROUPING_RULESET_VERSION, suggest_fragment_groups

PILOT_REPORT_VERSION = "grouping-pilot-report-v0"
PILOT_TRUTH_VERSION = "grouping-pilot-truth-v0"


class GroupingPilotError(ValueError):
    """Fixed-field diagnostics; never interpolate source text or private IDs."""


def _require(ok: bool, field: str) -> None:
    if not ok:
        raise GroupingPilotError(f"Invalid grouping pilot field: {field}")


def _fingerprint(request: dict) -> str:
    serialized = json.dumps(
        request, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _eligible(fragment: dict) -> bool:
    locator = fragment.get("spatial_locator") or {}
    return (
        fragment["kind"] == "text_region"
        and fragment["review_state"]["text_review"] == "verified"
        and locator.get("geometry_provenance") in {"ocr", "manual"}
        and bool(fragment["text"].strip())
    )


def _approved_truth(truth: Any, request: dict, fingerprint: str) -> tuple[set[str], set[tuple[str, ...]], str]:
    _require(type(truth) is dict, "truth")
    _require(set(truth) == {
        "schema_version", "request_fingerprint", "review_state", "owner_decision_ref",
        "reviewed_fragment_ids", "expected_groups",
    }, "truth.keys")
    _require(truth["schema_version"] == PILOT_TRUTH_VERSION, "truth.schema_version")
    _require(truth["request_fingerprint"] == fingerprint, "truth.request_fingerprint")
    _require(truth["review_state"] == "approved", "truth.review_state")
    # A request with already-approved manual groups suppresses those suggestions.
    # It is not a fair baseline for measuring what the helper would propose.
    _require(
        not request.get("options", {}).get("fragment_groups"),
        "truth.preexisting_fragment_groups",
    )
    decision_ref = truth["owner_decision_ref"]
    _require(
        type(decision_ref) is str and bool(re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", decision_ref)),
        "truth.owner_decision_ref",
    )
    reviewed = truth["reviewed_fragment_ids"]
    _require(
        type(reviewed) is list and 2 <= len(reviewed) <= MAX_FRAGMENTS
        and all(type(ref) is str for ref in reviewed),
        "truth.reviewed_fragment_ids",
    )
    scope = set(reviewed)
    _require(len(scope) == len(reviewed), "truth.duplicate_reviewed_fragment")
    fragments = {fragment["fragment_id"]: fragment for fragment in request["evidence"]}
    _require(scope <= fragments.keys(), "truth.unknown_reviewed_fragment")
    # Only source-owned verified region text + measured geometry + reading order
    # is an eligible scored denominator. Other cases can still be proposed
    # without truth, but cannot be silently counted as negative evidence.
    _require(
        all(_eligible(fragments[ref]) and "order" in fragments[ref] for ref in scope),
        "truth.verified_region_geometry_order",
    )

    groups = truth["expected_groups"]
    _require(type(groups) is list and len(groups) <= MAX_FRAGMENTS, "truth.expected_groups")
    expected: set[tuple[str, ...]] = set()
    used: set[str] = set()
    for group in groups:
        _require(
            type(group) is list and 2 <= len(group) <= MAX_FRAGMENTS
            and all(type(ref) is str for ref in group),
            "truth.expected_group",
        )
        members = tuple(group)
        _require(len(set(members)) == len(members), "truth.duplicate_group_member")
        _require(set(members) <= scope, "truth.outside_reviewed_scope")
        _require(not used.intersection(members), "truth.overlapping_groups")
        _require(
            len({fragments[ref]["source_id"] for ref in members}) == 1,
            "truth.cross_page_group_unsupported",
        )
        used.update(members)
        expected.add(members)
    return scope, expected, decision_ref


def evaluate_grouping_pilot(value: Any, *, truth: Any = None) -> dict:
    """Make detached review proposals, scoring only explicit local approved truth.

    The report intentionally contains no OCR text, image, raw source path,
    destination, provider command, or delivery receipt. Saved proposal IDs and
    fragment IDs can still be private and must never be committed to GitHub.
    """
    request = validate_request(value)
    fingerprint = _fingerprint(request)
    proposals = suggest_fragment_groups(request)
    eligibility = sum(_eligible(fragment) for fragment in request["evidence"])
    summary = {
        "source_count": len(request["sources"]),
        "fragment_count": len(request["evidence"]),
        "verified_measured_text_region_count": eligibility,
        "proposal_count": len(proposals),
    }
    if truth is None:
        scoring = {
            "status": "unmeasured_no_approved_truth",
            "reviewed_fragment_count": None,
            "approved_group_count": None,
            "scored_proposal_count": None,
            "unscored_proposal_count": len(proposals),
            "true_positive_groups": None,
            "false_proposals": None,
            "missed_approved_groups": None,
            "precision": None,
            "recall": None,
            "owner_decision_ref": None,
        }
    else:
        scope, expected, decision_ref = _approved_truth(truth, request, fingerprint)
        scored = {
            tuple(proposal["fragment_ids"])
            for proposal in proposals if set(proposal["fragment_ids"]) <= scope
        }
        tp = len(scored & expected)
        scoring = {
            "status": "local_approved_truth_scored_not_authenticated",
            "reviewed_fragment_count": len(scope),
            "approved_group_count": len(expected),
            "scored_proposal_count": len(scored),
            "unscored_proposal_count": len(proposals) - len(scored),
            "true_positive_groups": tp,
            "false_proposals": len(scored - expected),
            "missed_approved_groups": len(expected - scored),
            "precision": tp / len(scored) if scored else None,
            "recall": tp / len(expected) if expected else None,
            "owner_decision_ref": decision_ref,
        }
    return {
        "schema_version": PILOT_REPORT_VERSION,
        "ruleset": GROUPING_RULESET_VERSION,
        "request_fingerprint": fingerprint,
        "request_id": request["request_id"],
        "correlation_id": request["correlation_id"],
        "summary": summary,
        "proposals": proposals,
        "scoring": scoring,
        "requires_review": True,
        "execution_authorized": False,
        "delivery_authorized": False,
    }
