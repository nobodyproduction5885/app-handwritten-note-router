"""Synthetic, source-bound acceptance for private evaluation-only grouping pilot."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from note_router.evidence.pilot import (
    GroupingPilotError, PILOT_REPORT_VERSION, PILOT_TRUTH_VERSION,
    evaluate_grouping_pilot,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "samples" / "folio-evidence-request-v0.sample.json"
CLI = ROOT / "tools" / "grouping_pilot.py"


def request_fixture(*texts: str) -> dict:
    value = json.loads(FIXTURE.read_text(encoding="utf-8"))
    value.pop("parent_request_id", None)
    value["sources"] = value["sources"][:1]
    value.pop("options", None)
    source = value["evidence"][0]
    value["evidence"] = []
    for index, text in enumerate(texts):
        fragment = deepcopy(source)
        fragment["fragment_id"] = f"synthetic-region-{index + 1}"
        fragment["text"] = text
        fragment["raw_text"] = text
        fragment["order"] = index + 1
        fragment["review_state"] = {"text_review": "verified"}
        fragment["spatial_locator"]["geometry_provenance"] = "manual"
        fragment["spatial_locator"]["bbox"] = {
            "x": 120, "y": 220 + 90 * index, "w": 700, "h": 60,
        }
        value["evidence"].append(fragment)
    return value


def synthetic() -> dict:
    return request_fixture("* Make a", "small local plan", "• Fix gate", "before weekend")


def approved(request: dict, reviewed: list[str] | None = None, groups: list[list[str]] | None = None) -> dict:
    fingerprint = evaluate_grouping_pilot(request)["request_fingerprint"]
    refs = [f["fragment_id"] for f in request["evidence"]]
    return {
        "schema_version": PILOT_TRUTH_VERSION,
        "request_fingerprint": fingerprint,
        "review_state": "approved",
        "owner_decision_ref": "synthetic-owner-review-1",
        "reviewed_fragment_ids": refs if reviewed is None else reviewed,
        "expected_groups": [refs[:2], refs[2:]] if groups is None else groups,
    }


class PilotPureTests(unittest.TestCase):
    def test_no_truth_cannot_be_presented_as_measured(self) -> None:
        request = synthetic()
        prior = deepcopy(request)
        report = evaluate_grouping_pilot(request)
        self.assertEqual(request, prior)
        self.assertEqual(report["schema_version"], PILOT_REPORT_VERSION)
        self.assertEqual(report["summary"]["proposal_count"], 2)
        self.assertEqual(report["summary"]["verified_measured_text_region_count"], 4)
        self.assertEqual(report["scoring"]["status"], "unmeasured_no_approved_truth")
        self.assertIsNone(report["scoring"]["precision"])
        self.assertIsNone(report["scoring"]["recall"])
        self.assertIsNone(report["scoring"]["approved_group_count"])
        self.assertEqual(report["scoring"]["unscored_proposal_count"], 2)
        self.assertTrue(report["requires_review"])
        self.assertFalse(report["execution_authorized"])
        self.assertFalse(report["delivery_authorized"])
        self.assertNotIn("Make a", json.dumps(report))
        self.assertNotIn("before weekend", json.dumps(report))

    def test_approved_exact_ordered_membership_yields_two_true_positives(self) -> None:
        request = synthetic()
        truth = approved(request)
        before_request, before_truth = deepcopy(request), deepcopy(truth)
        report = evaluate_grouping_pilot(request, truth=truth)
        self.assertEqual(report["scoring"]["status"], "local_approved_truth_scored_not_authenticated")
        self.assertEqual(report["scoring"]["true_positive_groups"], 2)
        self.assertEqual(report["scoring"]["false_proposals"], 0)
        self.assertEqual(report["scoring"]["missed_approved_groups"], 0)
        self.assertEqual(report["scoring"]["precision"], 1.0)
        self.assertEqual(report["scoring"]["recall"], 1.0)
        self.assertEqual(request, before_request)
        self.assertEqual(truth, before_truth)

    def test_partial_owner_expectation_does_not_assume_other_proposals_approved(self) -> None:
        request = synthetic()
        refs = [f["fragment_id"] for f in request["evidence"]]
        truth = approved(request, groups=[refs[:2]])
        scores = evaluate_grouping_pilot(request, truth=truth)["scoring"]
        self.assertEqual(scores["scored_proposal_count"], 2)
        self.assertEqual(scores["true_positive_groups"], 1)
        self.assertEqual(scores["false_proposals"], 1)
        self.assertEqual(scores["precision"], 0.5)
        self.assertEqual(scores["recall"], 1.0)

    def test_missed_boundary_is_explicit_not_silently_fixed(self) -> None:
        request = synthetic()
        refs = [f["fragment_id"] for f in request["evidence"]]
        scores = evaluate_grouping_pilot(
            request, truth=approved(request, groups=[refs[:3]]),
        )["scoring"]
        self.assertEqual(scores["true_positive_groups"], 0)
        self.assertEqual(scores["false_proposals"], 2)
        self.assertEqual(scores["missed_approved_groups"], 1)
        self.assertEqual(scores["precision"], 0.0)
        self.assertEqual(scores["recall"], 0.0)

    def test_explicit_reviewed_no_group_is_valid_negative_evidence(self) -> None:
        request = request_fixture("• Fix roof", "• Check gate", "• Buy seeds")
        report = evaluate_grouping_pilot(request, truth=approved(request, groups=[]))
        scores = report["scoring"]
        self.assertEqual(report["summary"]["proposal_count"], 0)
        self.assertEqual(scores["reviewed_fragment_count"], 3)
        self.assertEqual(scores["approved_group_count"], 0)
        self.assertEqual(scores["false_proposals"], 0)
        self.assertIsNone(scores["precision"])
        self.assertIsNone(scores["recall"])

    def test_review_scope_excludes_unreviewed_groups_without_counting_negative(self) -> None:
        request = synthetic()
        refs = [f["fragment_id"] for f in request["evidence"]]
        truth = approved(request, reviewed=refs[:2], groups=[refs[:2]])
        scores = evaluate_grouping_pilot(request, truth=truth)["scoring"]
        self.assertEqual(scores["scored_proposal_count"], 1)
        self.assertEqual(scores["unscored_proposal_count"], 1)
        self.assertEqual(scores["precision"], 1.0)
        self.assertEqual(scores["recall"], 1.0)

    def test_out_of_scope_cross_boundary_proposals_are_unscored(self) -> None:
        request = synthetic()
        refs = [f["fragment_id"] for f in request["evidence"]]
        truth = approved(request, reviewed=refs[1:3], groups=[])
        scores = evaluate_grouping_pilot(request, truth=truth)["scoring"]
        self.assertEqual(scores["scored_proposal_count"], 0)
        self.assertEqual(scores["unscored_proposal_count"], 2)
        self.assertIsNone(scores["precision"])
        self.assertIsNone(scores["recall"])

    def test_already_grouped_request_is_not_a_fair_proposal_denominator(self) -> None:
        request = synthetic()
        refs = [f["fragment_id"] for f in request["evidence"]]
        request["options"] = {"fragment_groups": [refs[:2]]}
        truth = approved(request, groups=[refs[:2]])
        with self.assertRaisesRegex(GroupingPilotError, "truth.preexisting_fragment_groups"):
            evaluate_grouping_pilot(request, truth=truth)

    def test_stale_request_fingerprint_cannot_score_new_evidence(self) -> None:
        request = synthetic()
        truth = approved(request)
        changed = deepcopy(request)
        changed["evidence"][1]["text"] = "small updated plan"
        with self.assertRaisesRegex(GroupingPilotError, "truth.request_fingerprint"):
            evaluate_grouping_pilot(changed, truth=truth)

    def test_key_reordering_does_not_change_request_fingerprint(self) -> None:
        request = synthetic()
        reordered = json.loads(json.dumps(request, sort_keys=True))
        self.assertEqual(
            evaluate_grouping_pilot(request)["request_fingerprint"],
            evaluate_grouping_pilot(reordered)["request_fingerprint"],
        )

    def test_missing_approved_state_unknown_fields_and_bad_decision_ref_fail_closed(self) -> None:
        request = synthetic()
        for mutation in (
            lambda d: d.update(review_state="pending"),
            lambda d: d.update(other_field="unexpected"),
            lambda d: d.pop("expected_groups"),
            lambda d: d.update(owner_decision_ref="../private/local.txt"),
        ):
            with self.subTest(mutation=mutation.__code__.co_firstlineno):
                truth = approved(request)
                mutation(truth)
                with self.assertRaises(GroupingPilotError):
                    evaluate_grouping_pilot(request, truth=truth)

    def test_unknown_duplicate_and_overlapping_truth_members_fail_closed(self) -> None:
        request = synthetic()
        refs = [f["fragment_id"] for f in request["evidence"]]
        for groups in (
            [[refs[0], "missing-region"]],
            [[refs[0], refs[0]]],
            [[refs[0], refs[1]], [refs[1], refs[2]]],
            [[refs[0]]],
        ):
            with self.subTest(groups=groups):
                with self.assertRaises(GroupingPilotError):
                    evaluate_grouping_pilot(request, truth=approved(request, groups=groups))
        truth = approved(request, reviewed=[refs[0], refs[0]], groups=[])
        with self.assertRaises(GroupingPilotError):
            evaluate_grouping_pilot(request, truth=truth)

    def test_unverified_unknown_geometry_and_missing_order_cannot_be_scored(self) -> None:
        for mutation in (
            lambda f: f["review_state"].update(text_review="unverified"),
            lambda f: f["spatial_locator"].update(geometry_provenance="estimated"),
            lambda f: f.pop("order"),
        ):
            with self.subTest(mutation=mutation.__code__.co_firstlineno):
                request = synthetic()
                truth = approved(request)
                mutation(request["evidence"][1])
                # Bind the local truth to the changed source, to isolate the
                # *measurability* gate from the stale-fingerprint gate.
                truth["request_fingerprint"] = evaluate_grouping_pilot(request)["request_fingerprint"]
                with self.assertRaisesRegex(GroupingPilotError, "truth.verified_region_geometry_order"):
                    evaluate_grouping_pilot(request, truth=truth)

    def test_cross_page_group_truth_is_not_measured_as_same_page_recall(self) -> None:
        request = synthetic()
        second = json.loads(FIXTURE.read_text(encoding="utf-8"))["sources"][1]
        request["sources"].append(second)
        altered = request["evidence"][1]
        altered["source_id"] = second["source_id"]
        altered["revision"] = second["revision"]
        altered["spatial_locator"]["page_id"] = second["source_id"]
        truth = approved(request, groups=[
            [request["evidence"][0]["fragment_id"], altered["fragment_id"]],
        ])
        with self.assertRaisesRegex(GroupingPilotError, "truth.cross_page_group_unsupported"):
            evaluate_grouping_pilot(request, truth=truth)

    def test_evaluation_does_not_call_semantic_processor(self) -> None:
        request = synthetic()
        with patch("note_router.evidence.processor.process_semantic_interpretation",
                   side_effect=AssertionError("semantic interpreter must not execute")) as proc:
            report = evaluate_grouping_pilot(request)
            proc.assert_not_called()
            self.assertFalse(report["delivery_authorized"])


class PilotCliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(CLI), *args],
            cwd=ROOT, capture_output=True, text=True, timeout=15, check=False,
        )

    def test_private_create_only_report_has_no_source_text_in_json_or_stdout(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            request = root / "saved-request.json"
            output = root / "new-review-report.json"
            request.write_text(json.dumps(synthetic()), encoding="utf-8")
            process = self.run_cli("--request", str(request), "--report", str(output))
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertTrue(output.is_file())
            self.assertIn("unmeasured_no_approved_truth", process.stdout)
            self.assertNotIn("Make a", output.read_text(encoding="utf-8"))
            self.assertNotIn("before weekend", output.read_text(encoding="utf-8"))
            first = output.read_bytes()
            duplicate = self.run_cli("--request", str(request), "--report", str(output))
            self.assertEqual(duplicate.returncode, 2)
            self.assertEqual(first, output.read_bytes())

    def test_true_owner_truth_requires_explicit_file_and_never_auto_approves(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            request = root / "saved-request.json"
            truth = root / "owner-truth.json"
            output = root / "report.json"
            source = synthetic()
            request.write_text(json.dumps(source), encoding="utf-8")
            truth.write_text(json.dumps(approved(source)), encoding="utf-8")
            process = self.run_cli(
                "--request", str(request), "--truth", str(truth), "--report", str(output),
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            value = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(value["scoring"]["true_positive_groups"], 2)
            self.assertFalse(value["execution_authorized"])
            self.assertFalse(value["delivery_authorized"])

    def test_invalid_duplicate_truth_key_fails_without_a_report(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            request, truth, output = (root / name for name in ("request.json", "truth.json", "report.json"))
            request.write_text(json.dumps(synthetic()), encoding="utf-8")
            truth.write_text('{"review_state":"approved","review_state":"approved"}', encoding="utf-8")
            process = self.run_cli(
                "--request", str(request), "--truth", str(truth), "--report", str(output),
            )
            self.assertEqual(process.returncode, 2)
            self.assertFalse(output.exists())
            self.assertNotIn("synthetic-region", process.stderr)

    def test_stale_private_truth_prints_only_fixed_field_reason(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            request, truth, output = (
                root / "saved-request.json", root / "owner-truth.json", root / "new-report.json"
            )
            original = synthetic()
            truth.write_text(json.dumps(approved(original)), encoding="utf-8")
            original["evidence"][1]["text"] = "PRIVATE_SENTINEL_CHANGED_WORDING"
            request.write_text(json.dumps(original), encoding="utf-8")
            process = self.run_cli(
                "--request", str(request), "--truth", str(truth), "--report", str(output),
            )
            self.assertEqual(process.returncode, 2)
            self.assertIn("truth.request_fingerprint", process.stderr)
            self.assertNotIn("PRIVATE_SENTINEL_CHANGED_WORDING", process.stderr)
            self.assertFalse(output.exists())

    def test_tracked_checkout_report_path_is_rejected_before_write(self) -> None:
        with TemporaryDirectory() as folder:
            request = Path(folder) / "request.json"
            request.write_text(json.dumps(synthetic()), encoding="utf-8")
            output = ROOT / "unexpected-private-grouping-report.json"
            self.assertFalse(output.exists(), "Fixture path must not already exist")
            process = self.run_cli("--request", str(request), "--report", str(output))
            self.assertEqual(process.returncode, 2)
            self.assertFalse(output.exists())

    def test_invalid_request_does_not_echo_private_value(self) -> None:
        with TemporaryDirectory() as folder:
            root = Path(folder)
            request, output = root / "request.json", root / "report.json"
            value = synthetic()
            value["secret_unrecognized"] = "PRIVATE_SENTINEL_NO_PRINT"
            request.write_text(json.dumps(value), encoding="utf-8")
            process = self.run_cli("--request", str(request), "--report", str(output))
            self.assertEqual(process.returncode, 2)
            self.assertFalse(output.exists())
            self.assertNotIn("PRIVATE_SENTINEL_NO_PRINT", process.stderr)
            self.assertNotIn("PRIVATE_SENTINEL_NO_PRINT", process.stdout)


if __name__ == "__main__":
    unittest.main()
