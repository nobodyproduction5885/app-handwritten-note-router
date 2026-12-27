"""Strict, bounded JSON records for docs/INTERCHANGE_CONTRACT_DRAFT.md.

TypedDicts describe wire records. Validators are the runtime boundary and return
detached snapshots, never normalized or truncated producer evidence. Nested
records inherit their envelope's contract version. No external dependency or I/O.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
import math
import re
from typing import Any, Literal, NotRequired, TypedDict, cast
from uuid import UUID

CONTRACT_VERSION = "capture-evidence-v0"
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_SOURCES = 64
MAX_FRAGMENTS = 1024
MAX_TEXT = 32768
MAX_INTERPRETATIONS = 4096


class CoordinateBasis(TypedDict):
    units: Literal["source_pixel", "none"]
    width: NotRequired[int]
    height: NotRequired[int]
    page_id: NotRequired[str]
    page_ordinal: NotRequired[int]


class SourceRef(TypedDict):
    source_id: str
    authority: str
    media_type: str
    coordinate_basis: CoordinateBasis
    revision: str
    label: NotRequired[str]
    content_hash: NotRequired[dict[str, str]]
    safe_access_ref: NotRequired[str]


class SpatialLocator(TypedDict):
    page_id: str
    bbox: dict[str, float]
    width: int
    height: int
    units: Literal["source_pixel"]
    geometry_provenance: Literal["ocr", "manual", "estimated", "unknown"]


class Provenance(TypedDict, total=False):
    processor_id: str
    provider_version: str
    evidence_run_ids: list[str]
    model_fingerprint: str
    runtime_fingerprint: str
    created_at: str
    reviewed_at: str
    reviewer_id: str
    decision_refs: list[str]


class TextReview(TypedDict):
    text_review: Literal["verified", "unverified", "needs_review"]


class MeaningAndRoutingReview(TypedDict):
    meaning_review: Literal["pending", "approved", "rejected"]
    routing_review: Literal["pending", "approved", "rejected"]


class EvidenceFragment(TypedDict):
    fragment_id: str
    source_id: str
    authority: str
    kind: Literal["text_region", "text_span"]
    review_state: TextReview
    revision: str
    provenance: Provenance
    text: str
    raw_text: NotRequired[str]
    language: NotRequired[str]
    confidence: NotRequired[float]
    region_type: NotRequired[str]
    order: NotRequired[int]
    spatial_locator: NotRequired[SpatialLocator]


class ProcessorOptions(TypedDict, total=False):
    text: str
    confidence: float
    logical_note_id: str
    fragment_groups: list[list[str]]


class ProcessingRequest(TypedDict):
    contract_version: Literal["capture-evidence-v0"]
    record_type: Literal["processing_request"]
    request_id: str
    correlation_id: str
    origin: str
    capability: Literal["semantic_interpretation"]
    sources: list[SourceRef]
    evidence: list[EvidenceFragment]
    created_at: str
    delivery_authorized: NotRequired[Literal[False]]
    parent_request_id: NotRequired[str]
    options: NotRequired[ProcessorOptions]


class Interpretation(TypedDict):
    interpretation_id: str
    request_id: str
    correlation_id: str
    kind: Literal["task", "idea", "prompt", "question", "reference"]
    content: str
    evidence_fragment_ids: list[str]
    confidence: float
    review_state: MeaningAndRoutingReview
    revision: str


class ProcessorIdentity(TypedDict):
    application: str
    component: str
    version: str


class ProcessingFailure(TypedDict):
    code: Literal["empty_text", "no_interpretation", "output_limit"]
    evidence_fragment_ids: list[str]


class ProcessingResult(TypedDict):
    contract_version: Literal["capture-evidence-v0"]
    record_type: Literal["processing_result"]
    result_id: str
    request_id: str
    correlation_id: str
    processor: ProcessorIdentity
    status: Literal["completed", "needs_review", "failed", "partial"]
    sources: list[SourceRef]
    evidence: list[EvidenceFragment]
    interpretations: list[Interpretation]
    failures: list[ProcessingFailure]
    created_at: str
    delivery_authorized: Literal[False]
    parent_request_id: NotRequired[str]


class ContractError(ValueError):
    """Safe diagnostics name contract fields, never private payload values."""


def _require(condition: bool, field: str) -> None:
    if not condition:
        raise ContractError(f"Invalid capture-evidence-v0 field: {field}")


def _record(value: Any, required: str, optional: str = "") -> dict:
    _require(type(value) is dict, "record")
    required_keys, optional_keys = set(required.split()), set(optional.split())
    _require(required_keys <= value.keys() <= required_keys | optional_keys, "record keys")
    return value


def _string(value: Any, field: str, maximum: int = 256, *, empty: bool = False) -> None:
    _require(type(value) is str, field)
    _require(len(value) <= maximum and (empty or bool(value.strip())), field)
    _require(not any(ord(char) < 32 and char not in "\n\r\t" for char in value), field)


def _id(value: Any, field: str) -> None:
    _string(value, field)
    _require(value == value.strip() and not any(char.isspace() for char in value), field)


def _uuid(value: Any, field: str) -> None:
    _id(value, field)
    try:
        parsed = UUID(value)
    except ValueError:
        raise ContractError(f"Invalid capture-evidence-v0 field: {field}") from None
    _require(str(parsed) == value and parsed.int != 0, field)


def _choice(value: Any, choices: set[str], field: str) -> None:
    _require(type(value) is str and value in choices, field)


def _number(value: Any, field: str, minimum: float = 0, maximum: float = 1) -> None:
    _require(type(value) in (int, float), field)
    _require(minimum <= value <= maximum and math.isfinite(value), field)


def _integer(value: Any, field: str, minimum: int = 1, maximum: int = 1000000) -> None:
    _require(type(value) is int and minimum <= value <= maximum, field)


def _array(value: Any, field: str, maximum: int, minimum: int = 0) -> None:
    _require(type(value) is list and minimum <= len(value) <= maximum, field)


def _ids(value: Any, field: str, maximum: int = MAX_FRAGMENTS) -> None:
    _array(value, field, maximum)
    for item in value:
        _id(item, field)
    _require(len(set(value)) == len(value), field)


def _timestamp(value: Any, field: str) -> None:
    _string(value, field, 40)
    _require(bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})", value)), field)
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ContractError(f"Invalid capture-evidence-v0 field: {field}") from None
    _require(parsed.utcoffset() is not None, field)


def _snapshot(value: Any) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError, UnicodeError, OverflowError):
        raise ContractError("Invalid capture-evidence-v0 JSON") from None
    _require(len(encoded) <= MAX_JSON_BYTES, "JSON size")
    try:
        return deepcopy(value)
    except RecursionError:
        raise ContractError("Invalid capture-evidence-v0 JSON nesting") from None


def _source(value: Any) -> None:
    source = _record(value, "source_id authority media_type coordinate_basis revision",
                     "label content_hash safe_access_ref")
    for key in ("source_id", "authority", "revision"):
        _id(source[key], key)
    _string(source["media_type"], "media_type", 100)
    _require(bool(re.fullmatch(r"[a-z0-9.+-]+/[a-z0-9.+-]+", source["media_type"])), "media_type")
    basis = _record(source["coordinate_basis"], "units", "width height page_id page_ordinal")
    _choice(basis["units"], {"source_pixel", "none"}, "coordinate_basis.units")
    if basis["units"] == "source_pixel":
        _require({"width", "height", "page_id"} <= basis.keys(), "coordinate_basis")
        for key in ("width", "height"):
            _integer(basis[key], key, maximum=100000)
        _id(basis["page_id"], "page_id")
        if "page_ordinal" in basis:
            _integer(basis["page_ordinal"], "page_ordinal")
    else:
        _require(set(basis) == {"units"}, "coordinate_basis")
        _require(source["media_type"].startswith("text/"), "coordinate_basis.units")
    if "label" in source:
        _string(source["label"], "label", 500)
    if "safe_access_ref" in source:
        _id(source["safe_access_ref"], "safe_access_ref")
        # Opaque authority token only: never dereferenced here or interpreted as a path/URL.
        _require(bool(re.fullmatch(r"[A-Za-z0-9_.-]+", source["safe_access_ref"])), "safe_access_ref")
    if "content_hash" in source:
        digest = _record(source["content_hash"], "algorithm digest")
        _choice(digest["algorithm"], {"sha256"}, "content_hash.algorithm")
        _require(type(digest["digest"]) is str and bool(re.fullmatch(r"[a-f0-9]{64}", digest["digest"])), "content_hash.digest")


def _fragment(value: Any) -> None:
    fragment = _record(value, "fragment_id source_id authority kind review_state revision provenance text",
                       "raw_text language confidence region_type order spatial_locator")
    for key in ("fragment_id", "source_id", "authority", "revision"):
        _id(fragment[key], key)
    _choice(fragment["kind"], {"text_region", "text_span"}, "kind")
    review = _record(fragment["review_state"], "text_review")
    _choice(review["text_review"], {"verified", "unverified", "needs_review"}, "text_review")
    _string(fragment["text"], "text", MAX_TEXT, empty=True)
    if "raw_text" in fragment:
        _string(fragment["raw_text"], "raw_text", MAX_TEXT, empty=True)
    for key in ("language", "region_type"):
        if key in fragment:
            _string(fragment[key], key, 80)
    if "confidence" in fragment:
        _number(fragment["confidence"], "confidence")
    if "order" in fragment:
        _integer(fragment["order"], "order")
    provenance = _record(fragment["provenance"], "", "processor_id provider_version evidence_run_ids model_fingerprint runtime_fingerprint created_at reviewed_at reviewer_id decision_refs")
    for key, item in provenance.items():
        if key in {"evidence_run_ids", "decision_refs"}:
            _ids(item, key, 64)
        elif key in {"created_at", "reviewed_at"}:
            _timestamp(item, key)
        else:
            _id(item, key)
    if fragment["kind"] == "text_span":
        _require("spatial_locator" not in fragment, "text_span.spatial_locator")
        return
    _require("spatial_locator" in fragment, "text_region.spatial_locator")
    locator = _record(fragment["spatial_locator"], "page_id bbox width height units geometry_provenance")
    _id(locator["page_id"], "page_id")
    _choice(locator["units"], {"source_pixel"}, "spatial_locator.units")
    _choice(locator["geometry_provenance"], {"ocr", "manual", "estimated", "unknown"}, "geometry_provenance")
    for key in ("width", "height"):
        _integer(locator[key], key, maximum=100000)
    bbox = _record(locator["bbox"], "x y w h")
    for key in bbox:
        _number(bbox[key], "bbox." + key, maximum=100000)
    _require(bbox["w"] > 0 and bbox["h"] > 0, "bbox size")
    _require(bbox["x"] + bbox["w"] <= locator["width"] and bbox["y"] + bbox["h"] <= locator["height"], "bbox bounds")


def _evidence_set(value: dict) -> dict[str, dict]:
    _array(value["sources"], "sources", MAX_SOURCES, 1)
    sources: dict[str, dict] = {}
    for source in value["sources"]:
        _source(source)
        _require(source["source_id"] not in sources, "duplicate source_id")
        sources[source["source_id"]] = source
    _array(value["evidence"], "evidence", MAX_FRAGMENTS)
    fragments: dict[str, dict] = {}
    for fragment in value["evidence"]:
        _fragment(fragment)
        _require(fragment["fragment_id"] not in fragments, "duplicate fragment_id")
        fragments[fragment["fragment_id"]] = fragment
        _require(fragment["source_id"] in sources, "fragment.source_id")
        source = sources[fragment["source_id"]]
        _require(fragment["authority"] == source["authority"], "fragment.authority")
        if fragment["kind"] == "text_region":
            basis, locator = source["coordinate_basis"], fragment["spatial_locator"]
            _require(all(basis.get(key) == locator[key] for key in ("units", "width", "height", "page_id")), "spatial coordinate basis")
    return fragments


def _envelope(value: dict, record_type: str) -> None:
    _choice(value["contract_version"], {CONTRACT_VERSION}, "contract_version")
    _choice(value["record_type"], {record_type}, "record_type")
    for key in ("request_id", "correlation_id"):
        _uuid(value[key], key)
    if "parent_request_id" in value:
        _uuid(value["parent_request_id"], "parent_request_id")
        _require(value["parent_request_id"] != value["request_id"], "parent_request_id")
    _timestamp(value["created_at"], "created_at")
    _require(value.get("delivery_authorized", False) is False, "delivery_authorized")


def validate_source_ref(value: Any) -> SourceRef:
    value = _snapshot(value)
    _source(value)
    return cast(SourceRef, value)


def validate_evidence_fragment(value: Any) -> EvidenceFragment:
    value = _snapshot(value)
    _fragment(value)
    return cast(EvidenceFragment, value)


def validate_request(value: Any) -> ProcessingRequest:
    value = _snapshot(value)
    request = _record(value, "contract_version record_type request_id correlation_id origin capability sources evidence created_at",
                      "delivery_authorized parent_request_id options")
    _envelope(request, "processing_request")
    _id(request["origin"], "origin")
    _choice(request["capability"], {"semantic_interpretation"}, "capability")
    fragments = _evidence_set(request)
    options = _record(request.get("options", {}), "", "text confidence logical_note_id fragment_groups")
    if "logical_note_id" in options:
        _id(options["logical_note_id"], "logical_note_id")
    if fragments:
        _require(not ({"text", "confidence"} & options.keys()), "ambiguous text input")
    else:
        _require("text" in options and len(request["sources"]) == 1, "line-only source/text")
        _string(options["text"], "options.text", MAX_TEXT, empty=True)
        if "confidence" in options:
            _number(options["confidence"], "options.confidence")
    if "fragment_groups" in options:
        groups = options["fragment_groups"]
        _array(groups, "fragment_groups", MAX_FRAGMENTS, 1)
        used: set[str] = set()
        for group in groups:
            _ids(group, "fragment_groups")
            _require(len(group) >= 2, "fragment_groups size")
            _require(all(item in fragments for item in group), "fragment_groups references")
            _require(not used.intersection(group), "overlapping fragment_groups")
            _require(all(fragments[item]["kind"] == "text_region" for item in group), "fragment_groups geometry")
            used.update(group)
            if len({fragments[item]["source_id"] for item in group}) > 1:
                _require("logical_note_id" in options, "multi-page logical_note_id")
    request.setdefault("delivery_authorized", False)
    return cast(ProcessingRequest, request)


def _interpretation(value: Any) -> None:
    item = _record(value, "interpretation_id request_id correlation_id kind content evidence_fragment_ids confidence review_state revision")
    for key in ("interpretation_id", "revision"):
        _id(item[key], key)
    for key in ("request_id", "correlation_id"):
        _uuid(item[key], key)
    _choice(item["kind"], {"task", "idea", "prompt", "question", "reference"}, "interpretation.kind")
    _string(item["content"], "content", MAX_TEXT)
    _ids(item["evidence_fragment_ids"], "evidence_fragment_ids")
    _number(item["confidence"], "confidence")
    review = _record(item["review_state"], "meaning_review routing_review")
    for key in review:
        _choice(review[key], {"pending", "approved", "rejected"}, key)


def validate_interpretation(value: Any) -> Interpretation:
    value = _snapshot(value)
    _interpretation(value)
    return cast(Interpretation, value)


def validate_result(value: Any, *, request: Any = None) -> ProcessingResult:
    value = _snapshot(value)
    result = _record(value, "contract_version record_type result_id request_id correlation_id processor status sources evidence interpretations failures created_at delivery_authorized", "parent_request_id")
    _envelope(result, "processing_result")
    _id(result["result_id"], "result_id")
    processor = _record(result["processor"], "application component version")
    for key in processor:
        _id(processor[key], "processor." + key)
    _choice(result["status"], {"completed", "needs_review", "failed", "partial"}, "status")
    fragments = _evidence_set(result)
    _array(result["interpretations"], "interpretations", MAX_INTERPRETATIONS)
    seen: set[str] = set()
    covered: set[str] = set()
    for item in result["interpretations"]:
        _interpretation(item)
        _require(item["interpretation_id"] not in seen, "duplicate interpretation_id")
        seen.add(item["interpretation_id"])
        _require(all(item[key] == result[key] for key in ("request_id", "correlation_id")), "interpretation lineage")
        refs = item["evidence_fragment_ids"]
        _require(all(ref in fragments for ref in refs) and (not fragments or bool(refs)), "interpretation evidence")
        covered.update(refs)
    _array(result["failures"], "failures", MAX_FRAGMENTS + 1)
    for failure in result["failures"]:
        _record(failure, "code evidence_fragment_ids")
        _choice(failure["code"], {"empty_text", "no_interpretation", "output_limit"}, "failure.code")
        refs = failure["evidence_fragment_ids"]
        _ids(refs, "failure.evidence_fragment_ids")
        _require(all(ref in fragments for ref in refs), "failure evidence")
        covered.update(refs)
    _require(covered == fragments.keys(), "unaccounted evidence")
    has_items, has_failures = bool(result["interpretations"]), bool(result["failures"])
    status = result["status"]
    if status == "failed":
        _require(not has_items and has_failures, "failed status")
    elif status == "partial":
        _require(has_items and has_failures, "partial status")
    else:
        _require(has_items and not has_failures, "success status")
        if status == "completed":
            _require(all(item["review_state"]["meaning_review"] == "approved" for item in result["interpretations"]), "completed meaning_review")
            _require(all(item["review_state"]["text_review"] == "verified" for item in fragments.values()), "completed text_review")
    if request is not None:
        expected = validate_request(request)
        for key in ("request_id", "correlation_id", "sources", "evidence"):
            _require(result[key] == expected[key], "result/request " + key)
        _require(result.get("parent_request_id") == expected.get("parent_request_id"), "result/request parent_request_id")
    return cast(ProcessingResult, result)


def _load(payload: str | bytes) -> Any:
    _require(type(payload) in (str, bytes), "JSON input")
    try:
        encoded = payload.encode("utf-8") if isinstance(payload, str) else payload
        _require(len(encoded) <= MAX_JSON_BYTES, "JSON size")

        def pairs(items: list[tuple[str, Any]]) -> dict:
            result: dict = {}
            for key, value in items:
                _require(key not in result, "duplicate JSON key")
                result[key] = value
            return result

        return json.loads(encoded.decode("utf-8"), object_pairs_hook=pairs)
    except (UnicodeError, RecursionError, ValueError):
        raise ContractError("Invalid capture-evidence-v0 JSON") from None


def load_request(payload: str | bytes) -> ProcessingRequest:
    return validate_request(_load(payload))


def load_result(payload: str | bytes, *, request: Any = None) -> ProcessingResult:
    return validate_result(_load(payload), request=request)
