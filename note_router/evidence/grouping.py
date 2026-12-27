"""Advisory, deterministic suggestions for grouping reviewed handwritten-note regions.

This module does not modify capture-evidence-v0, perform interpretation, change
producer evidence, authorize delivery, or apply any suggestion. Suggestions are
untrusted candidates for explicit human review and a new saved request.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, TypedDict

from .contract import validate_request

# Deliberately small, high-precision cues. Geometry supports *review suggestions*,
# not inferred semantics or destination authority.
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)")
_EXPLICIT_MARKER = re.compile(
    r"^\s*(?:#[TIPK]\b|(?:task|todo|to-do|idea|prompt|note|reference|ref):)",
    re.IGNORECASE,
)
_START_CUE = re.compile(
    r"^(?:add|ask|book|bring|build|buy|call|check|clean|contact|create|"
    r"email|finish|fix|go|install|make|pay|prepare|read|remind|renew|"
    r"repair|replace|review|schedule|send|shower|submit|take|tell|"
    r"test|update|wash|work|write|"
    r"can|could|do|does|how|is|are|should|what|when|where|why|would)\b",
    re.IGNORECASE,
)
_TERMINAL = re.compile(r"""[.!?;:]["')\]]*$""")
# These are *visible transcription cues*, not a claim that arbitrary drawn arrows
# or strike-throughs can be detected without actual visual evidence.
_AMBIGUOUS_MARK = re.compile(
    r"[\u2190-\u21ff\u27f0-\u27ff]|~~|\[(?:crossed|cancelled|deleted)[^\]]*\]",
    re.IGNORECASE,
)
_NO_GROUP_REGION_TYPES = {
    "title", "heading-1", "heading-2", "heading-3",
    "header", "footer", "page-number", "table", "caption",
    "footnote", "blockquote",
}
_MAX_SUGGESTION_MEMBERS = 8
GROUPING_RULESET_VERSION = "review-first-grouping-v2"


class GroupSuggestion(TypedDict):
    proposal_id: str
    source_id: str
    fragment_ids: list[str]
    signals: list[str]
    requires_review: bool


def _has_new_item_marker(text: str) -> bool:
    return bool(_LIST_MARKER.match(text) or _EXPLICIT_MARKER.match(text))


def _may_start_thought(fragment: dict) -> bool:
    text = fragment["text"].strip()
    if not text or _AMBIGUOUS_MARK.search(text):
        return False
    if _LIST_MARKER.match(text) or _EXPLICIT_MARKER.match(text):
        return True
    return bool(_START_CUE.match(text))


def _reviewable(fragment: dict) -> bool:
    if fragment["kind"] != "text_region":
        return False
    if fragment["review_state"]["text_review"] != "verified":
        return False
    if fragment.get("region_type") in _NO_GROUP_REGION_TYPES:
        return False
    if not fragment["text"].strip() or _AMBIGUOUS_MARK.search(fragment["text"]):
        return False
    return fragment["spatial_locator"]["geometry_provenance"] in {"ocr", "manual"}


def _same_adjacent_rows(first: dict, previous: dict, candidate: dict) -> bool:
    if candidate["source_id"] != previous["source_id"] or first["source_id"] != previous["source_id"]:
        return False
    # Do not let array position/geometry contradict producer reading order, or
    # bridge an omitted region. With no ordinals, retain the request sequence.
    previous_order, candidate_order = previous.get("order"), candidate.get("order")
    if previous_order is not None or candidate_order is not None:
        if previous_order is None or candidate_order != previous_order + 1:
            return False
    a = previous["spatial_locator"]["bbox"]
    b = candidate["spatial_locator"]["bbox"]
    anchor = first["spatial_locator"]["bbox"]
    # Separate physical rows, close vertically, with allowance for hanging indent.
    top_step = b["y"] - a["y"]
    line_height = max(a["h"], b["h"])
    if top_step < a["h"] * 0.65 or top_step > line_height * 2.6:
        return False
    page_width = previous["spatial_locator"]["width"]
    horizontal_tolerance = max(line_height * 3.0, page_width * 0.12)
    if abs(b["x"] - anchor["x"]) > horizontal_tolerance:
        return False
    return True


def _continuation_signal(first: dict, previous: dict, candidate: dict, group_size: int) -> str | None:
    if not _reviewable(candidate) or _has_new_item_marker(candidate["text"]):
        return None
    if _TERMINAL.search(previous["text"].rstrip()):
        return None
    if not _same_adjacent_rows(first, previous, candidate):
        return None
    text = candidate["text"].lstrip()
    first_alpha = next((char for char in text if char.isalpha()), "")
    if not first_alpha:
        return None
    # A new action/question cue is a competing thought, even if unmarked.
    if _START_CUE.match(text):
        return None
    if first_alpha.islower():
        return "lowercase_continuation"
    # A third line beginning with a capital may be continuation, but is much
    # weaker evidence. Never present it as an automatic grouping decision.
    if group_size >= 2 and first_alpha.isupper():
        return "capitalized_continuation_uncertain"
    return None


def suggest_fragment_groups(value: Any) -> list[GroupSuggestion]:
    """Suggest review-only, same-page adjacent continuation groups.

    Never changes the request, existing explicit groups, producer fragments or
    interpretation/routing state. Returned IDs and reason codes are local review
    data; do not publish owner source/fragment identities to GitHub.

    Cross-page groupings remain explicit Folio/user decisions. This helper also
    cannot subdivide several physical lines inside one canonical region.
    """
    request = validate_request(value)
    sources = {source["source_id"]: source for source in request["sources"]}
    excluded = {
        fragment_id
        for group in request.get("options", {}).get("fragment_groups", [])
        for fragment_id in group
    }
    proposed: list[GroupSuggestion] = []
    current: list[dict] = []
    signals: list[str] = []

    def finish() -> None:
        if len(current) < 2:
            return
        ids = [fragment["fragment_id"] for fragment in current]
        fingerprint = json.dumps(
            [GROUPING_RULESET_VERSION, request["contract_version"],
             request["request_id"], sources[current[0]["source_id"]], current],
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )
        proposal_id = "grp_" + hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:32]
        proposed.append({
            "proposal_id": proposal_id,
            "source_id": current[0]["source_id"],
            "fragment_ids": ids,
            "signals": list(dict.fromkeys(signals)),
            "requires_review": True,
        })

    for fragment in request["evidence"]:
        if fragment["fragment_id"] in excluded or not _reviewable(fragment):
            finish()
            current, signals = [], []
            continue

        signal = (
            _continuation_signal(current[0], current[-1], fragment, len(current))
            if current and len(current) < _MAX_SUGGESTION_MEMBERS
            else None
        )
        if signal is not None:
            current.append(fragment)
            signals.append(signal)
            continue

        finish()
        current, signals = [], []
        if _may_start_thought(fragment):
            current.append(fragment)

    finish()
    return proposed
