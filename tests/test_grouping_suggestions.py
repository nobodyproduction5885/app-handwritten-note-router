"""Synthetic regressions for advisory, review-first note grouping.

No user-corpus files, external OCR, Folio checkout, or destination adapter used.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from note_router.evidence import process_semantic_interpretation
from note_router.evidence.grouping import suggest_fragment_groups

FIXTURE = Path(__file__).resolve().parents[1] / "samples" / "folio-evidence-request-v0.sample.json"


def request_for(*texts: str) -> dict:
    template = json.loads(FIXTURE.read_text(encoding="utf-8"))
    template.pop("options", None)
    template.pop("parent_request_id", None)
    source = template["sources"][0]
    template["sources"] = [source]
    original = template["evidence"][0]
    fragments = []
    for index, text in enumerate(texts):
        fragment = deepcopy(original)
        fragment["fragment_id"] = f"synthetic-line-{index + 1}"
        fragment["text"] = text
        fragment["raw_text"] = text
        fragment["order"] = index + 1
        fragment["confidence"] = 0.92
        fragment["review_state"] = {"text_review": "verified"}
        fragment["spatial_locator"]["bbox"] = {
            "x": 120, "y": 220 + index * 90, "w": 700, "h": 60,
        }
        fragments.append(fragment)
    template["evidence"] = fragments
    return template


class ReviewFirstGroupingTests(unittest.TestCase):
    def test_wrapped_action_suggests_three_lines_without_modifying_request(self) -> None:
        request = request_for("* Make a", "dumb note, or two,", "for handwritten project.")
        original = deepcopy(request)
        proposals = suggest_fragment_groups(request)
        self.assertEqual(request, original)
        self.assertEqual(len(proposals), 1)
        self.assertEqual(
            proposals[0]["fragment_ids"],
            ["synthetic-line-1", "synthetic-line-2", "synthetic-line-3"],
        )
        self.assertEqual(proposals[0]["signals"], ["lowercase_continuation"])
        self.assertTrue(proposals[0]["requires_review"])
        self.assertEqual(proposals, suggest_fragment_groups(request))
        self.assertTrue(proposals[0]["proposal_id"].startswith("grp_"))

    def test_proposal_identity_changes_when_source_evidence_changes(self) -> None:
        request = request_for("Make a", "small project note")
        first = suggest_fragment_groups(request)
        self.assertEqual(len(first), 1)
        changed = deepcopy(request)
        # Even if a misbehaving producer reuses the same revision string,
        # a changed reviewed text snapshot must not reuse the proposal ID.
        changed["evidence"][1]["text"] = "small updated project note"
        second = suggest_fragment_groups(changed)
        self.assertEqual(len(second), 1)
        self.assertNotEqual(first[0]["proposal_id"], second[0]["proposal_id"])
        self.assertEqual(first, suggest_fragment_groups(request))

    def test_owner_selection_is_required_before_any_semantic_grouping(self) -> None:
        request = request_for("* Make a", "dumb note, or two,", "for handwritten project.")
        original = deepcopy(request)
        suggestion = suggest_fragment_groups(request)[0]
        before = process_semantic_interpretation(
            request, created_at="2026-10-07T00:00:00Z",
        )
        self.assertEqual(request, original)
        self.assertEqual(len(before["interpretations"]), 3)
        self.assertFalse(before["delivery_authorized"])

        # This is a *new reviewed request* conceptually. Production Folio owns
        # request ID/parent/correlation persistence when the user accepts a group.
        accepted = deepcopy(request)
        accepted["request_id"] = "fe0d1234-1234-4234-8234-000000000071"
        accepted["parent_request_id"] = request["request_id"]
        accepted["options"] = {"fragment_groups": [suggestion["fragment_ids"]]}
        grouped = process_semantic_interpretation(
            accepted, created_at="2026-10-07T00:00:00Z",
        )
        self.assertEqual(len(grouped["interpretations"]), 1)
        self.assertEqual(grouped["interpretations"][0]["kind"], "task")
        self.assertEqual(
            grouped["interpretations"][0]["content"],
            "Make a dumb note, or two, for handwritten project.",
        )
        self.assertEqual(
            grouped["interpretations"][0]["evidence_fragment_ids"],
            suggestion["fragment_ids"],
        )
        self.assertEqual(grouped["evidence"], original["evidence"])
        self.assertEqual(grouped["sources"], original["sources"])
        self.assertEqual(
            grouped["interpretations"][0]["review_state"],
            {"meaning_review": "pending", "routing_review": "pending"},
        )
        self.assertFalse(grouped["delivery_authorized"])

    def test_proposal_identity_includes_source_snapshot(self) -> None:
        request = request_for("Repair the", "garden gate")
        first = suggest_fragment_groups(request)[0]["proposal_id"]
        for key, value in (
            ("revision", "updated-source-revision"),
            ("content_hash", {"algorithm": "sha256", "digest": "b" * 64}),
        ):
            with self.subTest(source_field=key):
                changed = deepcopy(request)
                changed["sources"][0][key] = value
                self.assertNotEqual(
                    first, suggest_fragment_groups(changed)[0]["proposal_id"],
                )
        reordered = json.loads(json.dumps(request, sort_keys=True))
        self.assertEqual(first, suggest_fragment_groups(reordered)[0]["proposal_id"])

    def test_conflicting_or_incomplete_reading_order_is_withheld(self) -> None:
        for orders in ((2, 1), (1, 1), (1, 3), (None, 2), (1, None)):
            with self.subTest(orders=orders):
                request = request_for("Repair the", "garden gate")
                for fragment, order in zip(request["evidence"], orders):
                    if order is None:
                        fragment.pop("order")
                    else:
                        fragment["order"] = order
                original = deepcopy(request)
                self.assertEqual(suggest_fragment_groups(request), [])
                self.assertEqual(request, original)

    def test_optional_reading_order_uses_request_sequence_when_absent(self) -> None:
        request = request_for("Repair the", "garden gate")
        for fragment in request["evidence"]:
            fragment.pop("order")
        original = deepcopy(request)
        self.assertEqual(len(suggest_fragment_groups(request)), 1)
        self.assertEqual(request, original)

    def test_wrapped_question_remains_question_not_prompt(self) -> None:
        request = request_for("Could the rain barrel", "supply the greenhouse?")
        groups = suggest_fragment_groups(request)
        self.assertEqual(len(groups), 1)
        request["options"] = {"fragment_groups": [groups[0]["fragment_ids"]]}
        result = process_semantic_interpretation(
            request, created_at="2026-10-07T00:00:00Z",
        )
        self.assertEqual(len(result["interpretations"]), 1)
        self.assertEqual(result["interpretations"][0]["kind"], "question")
        self.assertNotIn("destination", result["interpretations"][0])

    def test_two_independent_bullets_are_not_grouped(self) -> None:
        request = request_for("• Buy a notebook", "• Fix the shed")
        self.assertEqual(suggest_fragment_groups(request), [])

    def test_numbered_list_items_are_separate(self) -> None:
        request = request_for("1. Install the light", "2. Check the battery")
        self.assertEqual(suggest_fragment_groups(request), [])

    def test_punctuation_prevents_false_joins(self) -> None:
        for start in ("Shower today!", "Finish the list.", "Would that work?"):
            with self.subTest(start=start):
                request = request_for(start, "for the project")
                self.assertEqual(suggest_fragment_groups(request), [])

    def test_plain_reference_and_heading_do_not_create_suggestion(self) -> None:
        request = request_for("Biology", "classification of plants")
        self.assertEqual(suggest_fragment_groups(request), [])
        request = request_for("Work on the data plan", "for the new sample")
        request["evidence"][0]["region_type"] = "heading-1"
        self.assertEqual(suggest_fragment_groups(request), [])

    def test_document_only_table_regions_are_not_grouped_as_note_thoughts(self) -> None:
        request = request_for("• Buy a notebook", "for the week")
        request["evidence"][0]["region_type"] = "table"
        self.assertEqual(suggest_fragment_groups(request), [])
        request["evidence"][0]["region_type"] = "caption"
        self.assertEqual(suggest_fragment_groups(request), [])

    def test_capitalized_third_line_is_explicitly_uncertain(self) -> None:
        request = request_for("• Tell spouse she is", "beautiful and you", "Love her.")
        groups = suggest_fragment_groups(request)
        self.assertEqual(len(groups), 1)
        self.assertEqual(
            groups[0]["signals"],
            ["lowercase_continuation", "capitalized_continuation_uncertain"],
        )
        self.assertTrue(groups[0]["requires_review"])
        self.assertEqual(len(groups[0]["fragment_ids"]), 3)

    def test_unverified_and_estimated_geometry_are_withheld(self) -> None:
        for key, value in (
            ("review", {"text_review": "unverified"}),
            ("geometry", "estimated"),
            ("geometry", "unknown"),
        ):
            with self.subTest(key=key, value=value):
                request = request_for("Make a", "small garden note")
                if key == "review":
                    request["evidence"][1]["review_state"] = value
                else:
                    request["evidence"][1]["spatial_locator"]["geometry_provenance"] = value
                self.assertEqual(suggest_fragment_groups(request), [])

    def test_visual_uncertainty_text_cues_do_not_auto_group(self) -> None:
        for first in ("Make a → note", "Make a ~~cancelled~~ note", "Make a [crossed out]"):
            with self.subTest(first=first):
                request = request_for(first, "small project note")
                self.assertEqual(suggest_fragment_groups(request), [])

    def test_no_cross_page_suggestion_even_with_logical_note_id(self) -> None:
        request = request_for("Make a", "small project note")
        second = json.loads(FIXTURE.read_text(encoding="utf-8"))["sources"][1]
        request["sources"].append(second)
        request["evidence"][1]["source_id"] = second["source_id"]
        request["evidence"][1]["revision"] = second["revision"]
        request["evidence"][1]["spatial_locator"]["page_id"] = second["source_id"]
        request["options"] = {"logical_note_id": "synthetic-two-page-note"}
        self.assertEqual(suggest_fragment_groups(request), [])

    def test_same_row_or_large_gap_does_not_imply_continuation(self) -> None:
        for y in (225, 490):
            with self.subTest(next_y=y):
                request = request_for("Make a", "small project note")
                request["evidence"][1]["spatial_locator"]["bbox"]["y"] = y
                self.assertEqual(suggest_fragment_groups(request), [])

    def test_unrelated_horizontal_column_is_not_grouped(self) -> None:
        request = request_for("Make a", "small project note")
        request["evidence"][1]["spatial_locator"]["bbox"]["x"] = 420
        self.assertEqual(suggest_fragment_groups(request), [])

    def test_existing_explicit_group_remains_authoritative_and_unmodified(self) -> None:
        request = request_for("Make a", "small project note", "for the list")
        request["options"] = {"fragment_groups": [["synthetic-line-1", "synthetic-line-2"]]}
        before = deepcopy(request)
        self.assertEqual(suggest_fragment_groups(request), [])
        self.assertEqual(request, before)

    def test_single_region_with_multiline_text_is_not_silently_rewritten(self) -> None:
        request = request_for("Make a\nsmall project note")
        self.assertEqual(suggest_fragment_groups(request), [])
        self.assertEqual(request["evidence"][0]["text"], "Make a\nsmall project note")

    def test_result_and_request_envelopes_are_unmodified_by_suggestions(self) -> None:
        request = request_for("Make a", "small project note")
        before = process_semantic_interpretation(
            request, created_at="2026-10-07T00:00:00Z",
        )
        suggest_fragment_groups(request)
        after = process_semantic_interpretation(
            request, created_at="2026-10-07T00:00:00Z",
        )
        self.assertEqual(before, after)
        self.assertEqual(before["record_type"], "processing_result")
        self.assertFalse(before["delivery_authorized"])


if __name__ == "__main__":
    unittest.main()
