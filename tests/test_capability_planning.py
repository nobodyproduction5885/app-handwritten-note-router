"""Synthetic acceptance for passive, source-owned capability plans.

No private corpus, OCR engine, host process, filesystem runtime or destination
adapter is involved. No test claims actual processor execution.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import unittest

from note_router.evidence.capabilities import (
    CAPABILITY_OWNERS, PLAN_VERSION, CapabilityPlanError,
    plan_capture_capabilities,
)

FIXTURE = Path(__file__).resolve().parents[1] / "samples" / "folio-evidence-request-v0.sample.json"


def image_source() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["sources"][0]


def text_source() -> dict:
    return {
        "source_id": "synthetic-typed-text",
        "authority": "synthetic-local",
        "media_type": "text/plain",
        "coordinate_basis": {"units": "none"},
        "revision": "1",
    }


def plan(source: dict, requested: list[str]) -> dict:
    return plan_capture_capabilities([source], requested)


class PassiveCapabilityPlanningTests(unittest.TestCase):
    def test_no_requested_capabilities_preserves_source_and_needs_selection(self) -> None:
        source = image_source()
        result = plan(source, [])
        self.assertEqual(result["plan_version"], PLAN_VERSION)
        self.assertEqual(result["sources"], [source])
        self.assertEqual(result["requested_capabilities"], [])
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["status"], "needs_capability_selection")
        self.assertTrue(result["requires_review"])
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["delivery_authorized"])

    def test_page_ocr_is_only_proposed_with_explicit_owner_choice(self) -> None:
        result = plan(image_source(), ["page_text_recognition"])
        self.assertEqual(result["status"], "review_required")
        self.assertEqual(len(result["steps"]), 1)
        step = result["steps"][0]
        self.assertEqual(step["specialist"], "app-document-ocr-workspace")
        self.assertEqual(step["status"], "proposed_for_review")
        self.assertEqual(step["prerequisite"], "owner_review_before_processor_invocation")

    def test_multiple_capabilities_fan_out_without_invoking_any(self) -> None:
        wanted = ["page_text_recognition", "page_structure_review", "semantic_interpretation"]
        result = plan(image_source(), wanted)
        self.assertEqual(result["requested_capabilities"], wanted)
        self.assertEqual([s["capability"] for s in result["steps"]], wanted)
        self.assertEqual(
            [s["specialist"] for s in result["steps"]],
            ["app-document-ocr-workspace", "app-document-ocr-workspace",
             "app-handwritten-note-router"],
        )
        self.assertEqual(
            [s["status"] for s in result["steps"]],
            ["proposed_for_review", "proposed_for_review",
             "blocked_needs_verified_evidence"],
        )
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["delivery_authorized"])
        self.assertEqual(len(set(s["step_id"] for s in result["steps"])), 3)

    def test_no_image_is_assumed_to_be_a_handwritten_note_or_task(self) -> None:
        result = plan(image_source(), ["semantic_interpretation"])
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["steps"][0]["status"], "blocked_needs_verified_evidence")
        self.assertEqual(result["steps"][0]["prerequisite"], "verified_evidence_request_required")
        self.assertNotIn("task", json.dumps(result))

    def test_text_source_semantics_still_needs_verified_evidence(self) -> None:
        result = plan(text_source(), ["semantic_interpretation"])
        self.assertEqual(result["steps"][0]["status"], "blocked_needs_verified_evidence")
        self.assertEqual(result["steps"][0]["specialist"], "app-handwritten-note-router")

    def test_text_source_does_not_trigger_visual_ocr_or_layout(self) -> None:
        result = plan(text_source(), ["page_text_recognition", "page_structure_review"])
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(
            [s["status"] for s in result["steps"]],
            ["blocked_unsupported_source_type", "blocked_unsupported_source_type"],
        )
        self.assertEqual(
            {s["prerequisite"] for s in result["steps"]},
            {"requires_source_pixel_image"},
        )

    def test_unsupported_other_media_remains_blocked_not_dropped(self) -> None:
        other = image_source()
        other["media_type"] = "application/pdf"
        result = plan(other, ["page_text_recognition", "semantic_interpretation"])
        self.assertEqual(len(result["steps"]), 2)
        self.assertTrue(all(s["status"] == "blocked_unsupported_source_type" for s in result["steps"]))

    def test_exact_source_snapshot_is_detached_and_unchanged(self) -> None:
        original = image_source()
        before = deepcopy(original)
        result = plan(original, ["page_structure_review"])
        self.assertEqual(original, before)
        self.assertEqual(result["sources"], [before])
        result["sources"][0]["coordinate_basis"]["width"] = 1
        self.assertEqual(original, before)

    def test_keys_and_json_serialization_order_do_not_change_plan_identity(self) -> None:
        original = image_source()
        first = plan(original, ["page_text_recognition", "semantic_interpretation"])
        reordered = json.loads(json.dumps(original, sort_keys=True))
        second = plan(reordered, ["page_text_recognition", "semantic_interpretation"])
        self.assertEqual(first, second)
        self.assertTrue(first["plan_id"].startswith("cap_"))

    def test_source_revision_and_content_hash_change_plan_and_step_identity(self) -> None:
        source = image_source()
        baseline = plan(source, ["page_text_recognition"])
        for key, value in (
            ("revision", "new-revision"),
            ("content_hash", {"algorithm": "sha256", "digest": "a" * 64}),
        ):
            with self.subTest(key=key):
                updated = deepcopy(source)
                updated[key] = value
                changed = plan(updated, ["page_text_recognition"])
                self.assertNotEqual(baseline["plan_id"], changed["plan_id"])
                self.assertNotEqual(baseline["steps"][0]["step_id"], changed["steps"][0]["step_id"])

    def test_requested_order_is_preserved_and_changes_plan_identity(self) -> None:
        source = image_source()
        first = plan(source, ["page_text_recognition", "page_structure_review"])
        second = plan(source, ["page_structure_review", "page_text_recognition"])
        self.assertNotEqual(first["plan_id"], second["plan_id"])
        self.assertEqual(first["steps"][0]["capability"], "page_text_recognition")
        self.assertEqual(second["steps"][0]["capability"], "page_structure_review")

    def test_multiple_sources_keep_correlation_of_steps_without_cross_source_merging(self) -> None:
        a, b = image_source(), text_source()
        result = plan_capture_capabilities([a, b], ["page_text_recognition", "semantic_interpretation"])
        self.assertEqual(len(result["sources"]), 2)
        self.assertEqual(len(result["steps"]), 4)
        self.assertEqual(
            [(s["source_id"], s["capability"]) for s in result["steps"]],
            [(a["source_id"], "page_text_recognition"), (a["source_id"], "semantic_interpretation"),
             (b["source_id"], "page_text_recognition"), (b["source_id"], "semantic_interpretation")],
        )
        self.assertEqual(result["steps"][2]["status"], "blocked_unsupported_source_type")
        self.assertEqual(result["steps"][3]["status"], "blocked_needs_verified_evidence")
        self.assertEqual(len({s["step_id"] for s in result["steps"]}), 4)

    def test_duplicate_source_id_even_with_different_authority_is_rejected(self) -> None:
        a = image_source()
        b = deepcopy(a)
        b["authority"] = "another-authority"
        with self.assertRaises(CapabilityPlanError):
            plan_capture_capabilities([a, b], ["page_text_recognition"])

    def test_duplicate_requested_capability_is_rejected(self) -> None:
        with self.assertRaises(CapabilityPlanError):
            plan(image_source(), ["page_text_recognition", "page_text_recognition"])

    def test_unknown_requested_capabilities_are_not_silently_dropped(self) -> None:
        for invalid in ("media_transcription", "automatic_delivery", "", None, 1, True, {}):
            with self.subTest(capability=type(invalid).__name__):
                with self.assertRaises(CapabilityPlanError):
                    plan(image_source(), [invalid])

    def test_malformed_source_and_argument_shapes_fail_closed(self) -> None:
        for sources in (None, {}, "a", [], [None], [image_source()] * 65):
            with self.subTest(sources_type=type(sources).__name__):
                with self.assertRaises(CapabilityPlanError):
                    plan_capture_capabilities(sources, ["page_text_recognition"])
        for requested in (None, {}, "", "page_text_recognition", ["page_text_recognition"] * 4):
            with self.subTest(request_type=type(requested).__name__):
                with self.assertRaises(CapabilityPlanError):
                    plan_capture_capabilities([image_source()], requested)

    def test_source_validation_rejects_paths_malformed_ids_and_unknown_fields(self) -> None:
        source = image_source()
        for mutation in (
            lambda s: s.update(source_id=""),
            lambda s: s.update(coordinate_basis={"units": "milliseconds"}),
            lambda s: s.update(secret_value="do-not-persist"),
            lambda s: s.update(safe_access_ref="../private/file.jpg"),
        ):
            with self.subTest(mutation=mutation.__code__.co_firstlineno):
                candidate = deepcopy(source)
                mutation(candidate)
                with self.assertRaises(CapabilityPlanError):
                    plan(candidate, ["page_text_recognition"])

    def test_error_diagnostics_never_echo_private_input(self) -> None:
        source = image_source()
        source["safe_access_ref"] = "C:\\PRIVATE-CORPUS\\personal.jpg"
        with self.assertRaises(CapabilityPlanError) as err:
            plan(source, ["semantic_interpretation"])
        self.assertNotIn("PRIVATE-CORPUS", str(err.exception))
        self.assertNotIn("personal.jpg", str(err.exception))

    def test_no_network_database_or_delivery_contract_fields(self) -> None:
        source = image_source()
        result = plan(source, ["page_text_recognition", "semantic_interpretation"])
        self.assertFalse(result["execution_authorized"])
        self.assertFalse(result["delivery_authorized"])
        for prohibited in ("destination", "route_key", "delivery_receipt",
                           "executed_at", "external_url", "api_key"):
            self.assertNotIn(prohibited, result)
        self.assertEqual(set(CAPABILITY_OWNERS), {
            "page_text_recognition", "page_structure_review", "semantic_interpretation",
        })


if __name__ == "__main__":
    unittest.main()
