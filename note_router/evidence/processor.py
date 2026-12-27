"""Deterministic semantic proposals; deliberately independent of OperationalRouter."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from typing import Any

from note_router.operational.pipeline import interpret

from .contract import (
    CONTRACT_VERSION, MAX_INTERPRETATIONS, MAX_TEXT, ProcessingResult,
    validate_request, validate_result,
)

# Bump when processor semantics change so old/new proposals cannot share identity.
PROCESSOR = {"application": "capture-router", "component": "semantic_interpretation", "version": "1"}


def process_semantic_interpretation(value: Any, *, created_at: str | None = None) -> ProcessingResult:
    """Consume reviewed evidence or legacy text without registering captures/delivering.

    Explicit ordered fragment_groups are proposed thoughts, not approvals. Geometry
    alone never invents relationships. Ungrouped fragments retain line semantics.
    Equal validated request bytes and processor version produce equal result/item IDs.
    The caller owns request persistence and must allocate a new request for corrections.
    """
    request = validate_request(value)
    digest = hashlib.sha256(json.dumps(
        [PROCESSOR, request], sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    options = request.get("options", {})
    fragments = {item["fragment_id"]: item for item in request["evidence"]}
    groups = options.get("fragment_groups", [])
    grouped = {ref for group in groups for ref in group}
    # Each unit carries only derived text; the original request snapshots are untouched.
    units: list[tuple[list[str], str, float]] = []
    if not fragments:
        units.append(([], options["text"], options.get("confidence", 0.0)))
    else:
        emitted: set[str] = set()
        membership = {ref: group for group in groups for ref in group}
        for fragment in request["evidence"]:
            ref = fragment["fragment_id"]
            if ref in emitted:
                continue
            refs = membership[ref] if ref in grouped else [ref]
            emitted.update(refs)
            texts = [fragments[item]["text"] for item in refs]
            text = " ".join(" ".join(text.split()) for text in texts) if len(refs) > 1 else texts[0]
            confidence = min(fragments[item].get("confidence", 0.0) for item in refs)
            units.append((refs, text, confidence))
    interpretations, failures = [], []
    for unit_index, (refs, text, confidence) in enumerate(units):
        # A blank grouped region cannot disappear behind the other regions' text.
        empty_refs = [ref for ref in refs if not fragments[ref]["text"].strip()]
        if empty_refs and text.strip():
            failures.append({"code": "empty_text", "evidence_fragment_ids": empty_refs})
        if len(text) > MAX_TEXT:
            failures.append({"code": "output_limit", "evidence_fragment_ids": refs})
            continue
        objects = interpret(digest + ":" + str(unit_index), text, confidence)
        if not objects:
            failures.append({"code": "no_interpretation" if text.strip() else "empty_text", "evidence_fragment_ids": refs})
            continue
        if len(interpretations) + len(objects) > MAX_INTERPRETATIONS:
            failures.append({"code": "output_limit", "evidence_fragment_ids": refs})
            continue
        for obj in objects:
            interpretations.append({
                "interpretation_id": "int_" + hashlib.sha256((digest + obj.id).encode()).hexdigest(),
                "request_id": request["request_id"],
                "correlation_id": request["correlation_id"],
                "kind": obj.kind,
                "content": obj.content,
                "evidence_fragment_ids": list(refs),
                "confidence": min(obj.confidence, confidence) if refs else obj.confidence,
                "review_state": {"meaning_review": "pending", "routing_review": "pending"},
                "revision": "1",
            })
    status = "partial" if interpretations and failures else "needs_review" if interpretations else "failed"
    result = {
        "contract_version": CONTRACT_VERSION,
        "record_type": "processing_result",
        "result_id": "res_" + digest,
        "request_id": request["request_id"],
        "correlation_id": request["correlation_id"],
        "processor": dict(PROCESSOR),
        "status": status,
        "sources": request["sources"],
        "evidence": request["evidence"],
        "interpretations": interpretations,
        "failures": failures,
        "created_at": created_at if created_at is not None else datetime.now(timezone.utc).isoformat(),
        "delivery_authorized": False,
    }
    if "parent_request_id" in request:
        result["parent_request_id"] = request["parent_request_id"]
    return validate_result(result, request=request)
