from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from note_router.evidence import (
    ContractError, load_request, load_result, process_semantic_interpretation,
    validate_evidence_fragment, validate_interpretation, validate_request,
    validate_result, validate_source_ref,
)
from note_router.evidence.contract import MAX_FRAGMENTS, MAX_JSON_BYTES, MAX_TEXT
from note_router.operational.pipeline import interpret

FIXTURE = Path(__file__).resolve().parents[1] / "samples" / "folio-evidence-request-v0.sample.json"
RESULT_TIME = "2026-10-06T12:01:00Z"


def fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def line_request(text: str = "#T Buy a notebook\nCould it fit?", confidence: float = 0.6) -> dict:
    request = fixture()
    request["sources"] = [{
        "source_id": "text-synthetic", "authority": "synthetic-producer",
        "media_type": "text/plain", "coordinate_basis": {"units": "none"}, "revision": "1",
    }]
    request["evidence"] = []
    request["options"] = {"text": text, "confidence": confidence}
    return request


def process(request: dict) -> dict:
    return process_semantic_interpretation(request, created_at=RESULT_TIME)


class EvidenceContractTests(unittest.TestCase):
    def test_all_five_records_validate_and_json_round_trip(self) -> None:
        request = fixture()
        self.assertEqual(load_request(FIXTURE.read_bytes()), request)
        self.assertEqual(validate_request(request), request)
        for source in request["sources"]:
            self.assertEqual(validate_source_ref(source), source)
        for fragment in request["evidence"]:
            self.assertEqual(validate_evidence_fragment(fragment), fragment)
        result = process(request)
        self.assertEqual(validate_result(result, request=request), result)
        self.assertEqual(load_result(json.dumps(result).encode(), request=request), result)
        for item in result["interpretations"]:
            self.assertEqual(validate_interpretation(item), item)

    def test_default_delivery_authorization_is_false_without_mutating_input(self) -> None:
        request = fixture()
        del request["delivery_authorized"]
        self.assertIs(validate_request(request)["delivery_authorized"], False)
        self.assertNotIn("delivery_authorized", request)
        self.assertEqual(process(request), process(fixture()))

    def test_required_fields_cannot_be_dropped(self) -> None:
        request = fixture()
        result = process(request)
        records = (
            (request, validate_request, {"delivery_authorized", "parent_request_id", "options"}),
            (request["sources"][0], validate_source_ref, {"label"}),
            (request["evidence"][0], validate_evidence_fragment,
             {"raw_text", "language", "confidence", "region_type", "order"}),
            (result, validate_result, {"parent_request_id"}),
            (result["interpretations"][0], validate_interpretation, set()),
        )
        for record, validator, optional in records:
            for key in record.keys() - optional:
                with self.subTest(record=validator.__name__, key=key):
                    invalid = deepcopy(record)
                    del invalid[key]
                    with self.assertRaises(ContractError):
                        validator(invalid)

    def test_closed_envelopes_versions_types_and_capability(self) -> None:
        for key, replacement in (
            ("contract_version", "capture-evidence-v1"),
            ("record_type", "source_capture"), ("capability", "ocr"),
            ("request_id", "not-a-uuid"), ("request_id", "00000000-0000-0000-0000-000000000000"),
            ("correlation_id", 123), ("origin", ""), ("created_at", "2026-10-06"),
            ("created_at", "2026-02-30T12:00:00Z"), ("created_at", "2026-10-06T12:00:00"),
            ("delivery_authorized", True), ("delivery_authorized", 0),
            ("evidence", None), ("sources", []), ("capture_id", "new-capture"),
            ("options", {"page_grammar": "app_idea_v1"}),
        ):
            with self.subTest(key=key, replacement=replacement):
                invalid = fixture()
                invalid[key] = replacement
                with self.assertRaises(ContractError):
                    validate_request(invalid)
        request = fixture()
        request["parent_request_id"] = request["request_id"]
        with self.assertRaises(ContractError):
            validate_request(request)

    def test_nested_unknown_fields_rejected_without_echoing_private_values(self) -> None:
        for path in (
            ("sources", 0), ("sources", 0, "coordinate_basis"),
            ("evidence", 0), ("evidence", 0, "provenance"),
            ("evidence", 0, "review_state"), ("evidence", 0, "spatial_locator"),
            ("evidence", 0, "spatial_locator", "bbox"), ("options",),
        ):
            with self.subTest(path=path):
                request = fixture()
                target = request
                for key in path:
                    target = target[key]
                target["synthetic-secret-field"] = "synthetic-private-diagnostic"
                with self.assertRaises(ContractError) as error:
                    validate_request(request)
                self.assertNotIn("synthetic-secret-field", str(error.exception))
                self.assertNotIn("synthetic-private-diagnostic", str(error.exception))

    def test_source_and_fragment_identity_constraints(self) -> None:
        for mutation in (
            lambda r: r["sources"].append(deepcopy(r["sources"][0])),
            lambda r: r["evidence"].append(deepcopy(r["evidence"][0])),
            lambda r: r["evidence"][0].update(source_id="unknown-page"),
            lambda r: r["evidence"][0].update(authority="other-authority"),
            lambda r: r["evidence"][0].update(kind="time_segment"),
            lambda r: r["sources"][0].update(coordinate_basis={"units": "milliseconds"}),
        ):
            request = fixture()
            mutation(request)
            with self.assertRaises(ContractError):
                validate_request(request)

    def test_geometry_units_dimensions_page_and_bounds_are_strict(self) -> None:
        for key, replacement in (
            ("units", "normalized"), ("page_id", "other-page"),
            ("width", 1300), ("height", 1700), ("width", True),
            ("height", 1600.0), ("geometry_provenance", "measured"),
        ):
            with self.subTest(key=key, value=replacement):
                request = fixture()
                request["evidence"][0]["spatial_locator"][key] = replacement
                with self.assertRaises(ContractError):
                    validate_request(request)
        for key, replacement in (("x", -1), ("y", 1600), ("w", 0), ("h", 2000),
                                 ("x", True), ("y", "5"), ("w", float("inf"))):
            with self.subTest(key=key, value=replacement):
                request = fixture()
                request["evidence"][0]["spatial_locator"]["bbox"][key] = replacement
                with self.assertRaises(ContractError):
                    validate_request(request)

    def test_fragment_confidence_order_text_and_provenance_bounds(self) -> None:
        for key, replacement in (
            ("confidence", -0.01), ("confidence", 94), ("confidence", True),
            ("confidence", float("nan")), ("order", 0), ("order", 1.5),
            ("text", "x" * (MAX_TEXT + 1)), ("raw_text", None),
            ("review_state", {"text_review": "approved"}),
            ("provenance", {"evidence_run_ids": ["run-1", "run-1"]}),
            ("provenance", {"evidence_run_ids": ["run"] * 65}),
            ("provenance", {"reviewed_at": "yesterday"}),
        ):
            with self.subTest(key=key):
                fragment = fixture()["evidence"][0]
                fragment[key] = replacement
                with self.assertRaises(ContractError):
                    validate_evidence_fragment(fragment)

    def test_opaque_access_and_sha256_support(self) -> None:
        source = fixture()["sources"][0]
        source["safe_access_ref"] = "local-source-token-1"
        source["content_hash"] = {"algorithm": "sha256", "digest": "a" * 64}
        self.assertEqual(validate_source_ref(source), source)
        for value in ("C:\\private\\source.png", "/sample/demo/image.png", "https://example.com/image", "../image.png"):
            source["safe_access_ref"] = value
            with self.assertRaises(ContractError):
                validate_source_ref(source)
        del source["safe_access_ref"]
        source["content_hash"]["digest"] = "not-a-hash"
        with self.assertRaises(ContractError):
            validate_source_ref(source)

    def test_groups_require_existing_unique_region_ids_and_explicit_multi_page_note(self) -> None:
        for groups in ([], [["region-synthetic-1"]], [["unknown", "region-synthetic-1"]],
                       [["region-synthetic-1", "region-synthetic-1"]],
                       [["region-synthetic-1", "region-synthetic-2"],
                        ["region-synthetic-2", "region-synthetic-3"]]):
            with self.subTest(groups=groups):
                request = fixture()
                request["options"]["fragment_groups"] = groups
                with self.assertRaises(ContractError):
                    validate_request(request)
        request = fixture()
        del request["options"]["logical_note_id"]
        with self.assertRaises(ContractError):
            validate_request(request)
        request["options"]["fragment_groups"] = [["region-synthetic-1", "region-synthetic-2"]]
        validate_request(request)  # same-page grouping does not need a multi-page assertion
        request["evidence"][0]["kind"] = "text_span"
        del request["evidence"][0]["spatial_locator"]
        with self.assertRaises(ContractError):
            validate_request(request)

    def test_line_only_input_is_unambiguous(self) -> None:
        for mutation in (
            lambda r: r["options"].update(text="extra untracked text"),
            lambda r: r["options"].update(confidence=1.0),
        ):
            request = fixture()
            mutation(request)
            with self.assertRaises(ContractError):
                validate_request(request)
        request = line_request()
        del request["options"]["text"]
        with self.assertRaises(ContractError):
            validate_request(request)
        request = line_request()
        request["sources"].append(fixture()["sources"][0])
        with self.assertRaises(ContractError):
            validate_request(request)

    def test_json_duplicate_keys_malformed_nonfinite_and_size(self) -> None:
        for payload in ('{"request_id":"a","request_id":"b"}', '{"x":{"a":1,"a":2}}',
                        b"\xff", "{invalid", "[" * 2000, "x" * (MAX_JSON_BYTES + 1)):
            with self.subTest(payload_length=len(payload)):
                with self.assertRaises(ContractError):
                    load_request(payload)
        request = fixture()
        request["evidence"][0]["confidence"] = float("nan")
        with self.assertRaises(ContractError):
            load_request(json.dumps(request))
        request = fixture()
        request["evidence"] *= MAX_FRAGMENTS
        with self.assertRaises(ContractError):
            validate_request(request)

    def test_deep_in_memory_record_and_huge_json_integer_fail_safely(self) -> None:
        nested = {}
        for _ in range(600):
            nested = {"nested": nested}
        with self.assertRaises(ContractError):
            validate_request(nested)
        with self.assertRaises(ContractError):
            load_request('{"number":' + "1" * 5000 + "}")


class EvidenceProcessorTests(unittest.TestCase):
    def test_three_regions_across_two_pages_support_one_question(self) -> None:
        request = fixture()
        result = process(request)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["failures"], [])
        self.assertEqual(len(result["interpretations"]), 1)
        item = result["interpretations"][0]
        self.assertEqual(item["kind"], "question")
        self.assertEqual(item["content"], "Could a small rain barrel supply the greenhouse during a dry week?")
        self.assertEqual(item["evidence_fragment_ids"], [f["fragment_id"] for f in request["evidence"]])
        self.assertEqual(item["confidence"], 0.88)
        self.assertNotIn("title", item)
        self.assertNotIn("destination", item)
        self.assertNotIn("priority", item)

    def test_exact_evidence_and_lineage_survive_without_aliasing(self) -> None:
        request = fixture()
        before = deepcopy(request)
        evidence_json = json.dumps(request["evidence"], ensure_ascii=False)
        result = process(request)
        self.assertEqual(request, before)
        self.assertEqual(json.dumps(result["evidence"], ensure_ascii=False), evidence_json)
        for key in ("request_id", "correlation_id", "parent_request_id", "sources", "evidence"):
            self.assertEqual(result[key], before[key])
        result["evidence"][0]["text"] = "local result mutation"
        result["sources"][0]["coordinate_basis"]["width"] = 1
        self.assertEqual(request, before)
        snapshot = validate_request(request)
        request["evidence"][0]["provenance"]["evidence_run_ids"].append("new-run")
        self.assertEqual(snapshot, before)

    def test_geometry_provenance_is_never_upgraded(self) -> None:
        for provenance in ("ocr", "manual", "estimated", "unknown"):
            request = fixture()
            request["evidence"][0]["spatial_locator"]["geometry_provenance"] = provenance
            self.assertEqual(process(request)["evidence"], request["evidence"])

    def test_explicit_group_order_is_preserved_without_reordering_original_evidence(self) -> None:
        request = fixture()
        request["options"]["fragment_groups"][0].reverse()
        result = process(request)
        self.assertEqual(result["evidence"], request["evidence"])
        self.assertEqual(result["interpretations"][0]["content"],
                         "during a dry week? supply the greenhouse Could a small rain barrel")
        self.assertEqual(result["interpretations"][0]["evidence_fragment_ids"],
                         request["options"]["fragment_groups"][0])

    def test_ungrouped_regions_are_kept_and_geometry_does_not_invent_groups(self) -> None:
        request = fixture()
        del request["options"]
        result = process(request)
        self.assertEqual(len(result["interpretations"]), 3)
        self.assertEqual([item["evidence_fragment_ids"] for item in result["interpretations"]],
                         [[fragment["fragment_id"]] for fragment in request["evidence"]])
        request["options"] = {"fragment_groups": [["region-synthetic-1", "region-synthetic-2"]]}
        result = process(request)
        self.assertEqual(len(result["interpretations"]), 2)
        self.assertEqual(result["interpretations"][1]["evidence_fragment_ids"], ["region-synthetic-3"])

    def test_reviewed_text_never_approves_meaning_or_routing_or_delivery(self) -> None:
        request = fixture()
        for review_state in ("verified", "unverified", "needs_review"):
            request["evidence"][0]["review_state"]["text_review"] = review_state
            result = process(request)
            self.assertIs(result["delivery_authorized"], False)
            self.assertEqual(result["status"], "needs_review")
            item = result["interpretations"][0]
            self.assertEqual(item["review_state"], {"meaning_review": "pending", "routing_review": "pending"})
            item["review_state"]["meaning_review"] = "approved"
            validate_result(result, request=request)
            self.assertEqual(item["review_state"]["routing_review"], "pending")
            self.assertIs(result["delivery_authorized"], False)
            self.assertNotIn("receipt", result)
        result = process(fixture())
        result["interpretations"][0]["review_state"]["meaning_review"] = "approved"
        result["status"] = "completed"
        validate_result(result)
        self.assertIs(result["delivery_authorized"], False)
        result["delivery_authorized"] = True
        with self.assertRaises(ContractError):
            validate_result(result)

    def test_retries_are_idempotent_and_cannot_register_captures_or_deliver(self) -> None:
        with patch("note_router.operational.pipeline.OperationalRouter") as router, \
             patch("note_router.operational.pipeline.OperationalStore") as store, \
             patch("note_router.operational.pipeline.AdapterRegistry") as adapters:
            first = process(fixture())
            second = process(fixture())
            self.assertEqual(first, second)
            later = process_semantic_interpretation(fixture(), created_at="2026-10-06T13:00:00Z")
            self.assertEqual(first["result_id"], later["result_id"])
            self.assertEqual(first["interpretations"], later["interpretations"])
            router.assert_not_called()
            store.assert_not_called()
            adapters.assert_not_called()

    def test_json_key_order_does_not_change_identity(self) -> None:
        request = fixture()
        reordered = json.loads(json.dumps(request, sort_keys=True))
        self.assertEqual(process(request), process(reordered))

    def test_result_is_rejected_as_a_request_even_if_discriminator_is_changed(self) -> None:
        result = process(fixture())
        with self.assertRaises(ContractError):
            process(result)
        result["record_type"] = "processing_request"
        with self.assertRaises(ContractError):
            load_request(json.dumps(result))

    def test_revisions_change_result_identity_without_rewriting_old_evidence(self) -> None:
        request = fixture()
        first = process(request)
        revised = deepcopy(request)
        revised["request_id"] = "fe0d1234-1234-4234-8234-000000000004"
        revised["parent_request_id"] = request["request_id"]
        revised["sources"][0]["revision"] = "canonical-synthetic-1-revised"
        revised["evidence"][0]["revision"] = "canonical-synthetic-1-revised"
        revised["evidence"][0]["text"] = "Could a large rain barrel"
        second = process(revised)
        self.assertNotEqual(first["result_id"], second["result_id"])
        self.assertNotEqual(first["interpretations"][0]["interpretation_id"], second["interpretations"][0]["interpretation_id"])
        self.assertEqual(first["evidence"], request["evidence"])
        self.assertEqual(second["correlation_id"], first["correlation_id"])
        self.assertEqual(second["parent_request_id"], first["request_id"])
        with self.assertRaises(ContractError):
            validate_result(second, request=request)

    def test_low_and_missing_confidence_are_retained_for_review(self) -> None:
        request = fixture()
        request["evidence"][0]["confidence"] = 0.05
        self.assertEqual(process(request)["interpretations"][0]["confidence"], 0.05)
        del request["evidence"][0]["confidence"]
        result = process(request)
        self.assertEqual(result["interpretations"][0]["confidence"], 0.0)
        self.assertNotIn("confidence", result["evidence"][0])

    def test_blank_region_is_explicit_partial_failure_and_preserved(self) -> None:
        request = fixture()
        request["evidence"][1]["text"] = " \t"
        result = process(request)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["failures"], [{"code": "empty_text", "evidence_fragment_ids": ["region-synthetic-2"]}])
        self.assertEqual(result["evidence"], request["evidence"])
        for fragment in request["evidence"]:
            fragment["text"] = ""
        result = process(request)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["failures"]), 1)

    def test_empty_or_nonsemantic_line_only_input_reports_failure(self) -> None:
        for text, code in ((" \n", "empty_text"), ("#T", "no_interpretation")):
            result = process(line_request(text))
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["failures"], [{"code": code, "evidence_fragment_ids": []}])

    def test_oversized_group_is_reported_without_truncating_evidence(self) -> None:
        request = fixture()
        for fragment in request["evidence"]:
            fragment["text"] = "x" * MAX_TEXT
        result = process(request)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failures"][0]["code"], "output_limit")
        self.assertEqual(result["evidence"], request["evidence"])

    def test_interpretation_limit_is_an_explicit_failure(self) -> None:
        result = process(line_request("x\n" * 4097))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failures"], [{"code": "output_limit", "evidence_fragment_ids": []}])

    def test_all_blank_ungrouped_fragments_fit_failure_bound(self) -> None:
        request = fixture()
        del request["options"]
        prototype = request["evidence"][0]
        request["evidence"] = []
        for index in range(MAX_FRAGMENTS):
            fragment = deepcopy(prototype)
            fragment.update(fragment_id=f"blank-{index}", text="")
            request["evidence"].append(fragment)
        result = process(request)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(len(result["failures"]), MAX_FRAGMENTS)
        self.assertEqual(result["evidence"], request["evidence"])

    def test_result_rejects_broken_lineage_evidence_and_status(self) -> None:
        for mutation in (
            lambda r: r.update(request_id="fe0d1234-1234-4234-8234-000000000005"),
            lambda r: r["evidence"][0].update(text="silently changed"),
            lambda r: r["evidence"][0].update(revision="different"),
            lambda r: r["evidence"][0]["spatial_locator"]["bbox"].update(x=121),
            lambda r: r["sources"][0].update(authority="different"),
            lambda r: r["interpretations"][0].update(evidence_fragment_ids=["unknown"]),
            lambda r: r["interpretations"][0].update(evidence_fragment_ids=[]),
            lambda r: r["interpretations"].append(deepcopy(r["interpretations"][0])),
            lambda r: r.update(status="completed"),
            lambda r: r.update(status="failed"),
            lambda r: r.update(status="partial"),
            lambda r: r.update(failures=[{"code": "arbitrary-private-diagnostic", "evidence_fragment_ids": []}]),
            lambda r: r["interpretations"][0].update(review_state={"approved": True}),
            lambda r: r.update(interpretations=[]),
        ):
            result = process(fixture())
            mutation(result)
            with self.assertRaises(ContractError):
                validate_result(result, request=fixture())


class LineOnlyCompatibilityTests(unittest.TestCase):
    def test_existing_interpreter_keeps_ids_content_confidence_and_payload(self) -> None:
        text = "#T Buy a notebook\nUpdate the garden plan\nwith a planting schedule\nCould it fit?\nCall Stack"
        result = interpret("capture_synthetic", text, 0.6)
        kinds = ["task", "task", "reference", "question", "reference"]
        contents = ["Buy a notebook", "Update the garden plan", "with a planting schedule", "Could it fit?", "Call Stack"]
        for index, (item, kind, content, raw) in enumerate(zip(result, kinds, contents, text.splitlines())):
            expected_id = "obj_" + hashlib.sha256(f"capture_synthetic\0{index}\0{kind}\0{content}".encode()).hexdigest()[:24]
            expected_payload = {"source_line": raw, "line_index": index, "explicit_tag": "#T" if index == 0 else None, "inference": index != 0}
            if index == 1:
                expected_payload["inferred_action"] = True
            self.assertEqual(asdict(item), {
                "id": expected_id, "capture_id": "capture_synthetic", "kind": kind,
                "title": content.rstrip("?"), "content": content,
                "confidence": 0.98 if index == 0 else 0.6, "payload": expected_payload,
            })
        self.assertEqual(len(result), 5)

    def test_no_fragment_bridge_uses_existing_line_classification_and_confidence(self) -> None:
        text = "#T Buy a notebook\n#I Seed tray\n#P Draft a garden story\n#K Call stack\nCould it fit?\nUpdate the garden plan\nwith a planting schedule"
        for confidence in (0, 0.4, 1.0):
            expected = interpret("legacy", text, confidence)
            result = process(line_request(text, confidence))
            self.assertEqual([(i["kind"], i["content"], i["confidence"]) for i in result["interpretations"]],
                             [(i.kind, i.content, i.confidence) for i in expected])
            self.assertTrue(all(i["evidence_fragment_ids"] == [] for i in result["interpretations"]))

    def test_no_geometry_spans_remain_line_oriented(self) -> None:
        request = line_request()
        del request["options"]
        fragment = {
            "fragment_id": "span-1", "source_id": "text-synthetic", "authority": "synthetic-producer",
            "kind": "text_span", "review_state": {"text_review": "unverified"}, "revision": "1",
            "provenance": {}, "text": "Update the garden plan\nwith a planting schedule", "confidence": 0.6,
        }
        request["evidence"] = [fragment]
        result = process(request)
        self.assertEqual([i["kind"] for i in result["interpretations"]], ["task", "reference"])
        self.assertEqual([i["content"] for i in result["interpretations"]], fragment["text"].splitlines())
        self.assertTrue(all(i["evidence_fragment_ids"] == ["span-1"] for i in result["interpretations"]))
        self.assertEqual(result["evidence"], [fragment])


if __name__ == "__main__":
    unittest.main()
