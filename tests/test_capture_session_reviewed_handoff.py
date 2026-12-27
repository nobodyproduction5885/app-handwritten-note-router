"""Synthetic-only, opt-in text evidence binding to HNR-owned checkpoints.

These tests exercise a DECLARED review state in a constructed source-bound
capture-evidence-v0 request. The declaration is not authenticated evidence
of a real human review, OCR quality or permission to execute a processor.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest

from note_router.evidence import (
    load_capture_session_checkpoint, process_semantic_interpretation,
)
from note_router.operational.capture_sessions import CaptureAttachmentError
from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter


def _fingerprints(directory: Path) -> dict[str, str]:
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in directory.iterdir() if f.is_file()
    }


class ReviewedTextHandoffTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = OperationalConfig.from_paths(
            self.root / "runtime", self.root / "inbox", stable_seconds=0,
        )
        self.router = OperationalRouter(self.config)
        self.private = self.root / "reviewed-checkpoints"
        self.private.mkdir()
        self.source = self.config.inbox_dir / "synthetic.txt"
        self.source.write_text("#T Synthetic source line", encoding="utf-8")
        self.capture_id = self.router.process_path(self.source).capture_id
        self.capabilities = ["semantic_interpretation"]

    def plan(self, *, capabilities: list[str] | None = None, purpose: str = "evaluation") -> dict:
        selected = self.capabilities if capabilities is None else capabilities
        receipt = self.router.checkpoint_existing_text_capture(
            self.capture_id, self.private, selected, purpose=purpose,
        )
        return load_capture_session_checkpoint(self.private, receipt["session_id"])

    def request_result(
        self, *, source: dict | None = None, text_review: str = "verified",
    ) -> tuple[dict, dict]:
        """Create a local synthetic producer report, not a genuine consent record."""
        row = self.router.store.get_capture(self.capture_id)
        self.assertIsNotNone(row)
        assert row is not None
        if source is None:
            source = {
                "source_id": self.capture_id,
                "authority": "handwritten-note-router",
                "media_type": "text/plain",
                "revision": "sha256-" + row["sha256"],
                "coordinate_basis": {"units": "none"},
                "content_hash": {"algorithm": "sha256", "digest": row["sha256"]},
            }
        request = {
            "contract_version": "capture-evidence-v0",
            "record_type": "processing_request",
            "request_id": "11111111-1111-4111-8111-111111111111",
            "correlation_id": "22222222-2222-4222-8222-222222222222",
            "origin": "synthetic-owner-text-review",
            "capability": "semantic_interpretation",
            "sources": [deepcopy(source)],
            "evidence": [{
                "fragment_id": "synthetic-text-span-1",
                "source_id": source["source_id"],
                "authority": source["authority"],
                "kind": "text_span",
                "review_state": {"text_review": text_review},
                "revision": "synthetic-reviewed-1",
                "provenance": {
                    "reviewer_id": "synthetic-reviewer-not-authenticated",
                    "reviewed_at": "2026-10-16T12:00:00Z",
                },
                "text": "#T Synthetic verified claim, not real consent",
                "confidence": 0.9,
            }],
            "created_at": "2026-10-16T12:01:00Z",
            "delivery_authorized": False,
        }
        result = process_semantic_interpretation(
            request, created_at="2026-10-16T12:02:00Z",
        )
        return request, result

    def bind(
        self, request: dict, result: dict,
        *, purpose: str = "evaluation", capabilities: list[str] | None = None,
    ) -> dict:
        return self.router.checkpoint_reviewed_text_handoff(
            self.capture_id, self.private,
            self.capabilities if capabilities is None else capabilities,
            request, result, purpose=purpose,
        )

    def test_verified_declaration_attaches_metadata_only_and_requires_review(self) -> None:
        original = self.plan()
        request, result = self.request_result()
        old_files = _fingerprints(self.private)
        receipt = self.bind(request, result)
        self.assertEqual(receipt["checkpoint_status"], "created")
        self.assertEqual(receipt["checkpoint_stage"], "handoff")
        self.assertEqual(receipt["session_status"], "semantic_review_required")
        self.assertTrue(receipt["requires_review"])
        self.assertFalse(receipt["execution_authorized"])
        self.assertFalse(receipt["delivery_authorized"])
        self.assertEqual(receipt["session_id"], original["session_id"])
        final = load_capture_session_checkpoint(self.private, receipt["session_id"])
        self.assertEqual(final["handoff"]["contract_version"], "capture-evidence-v0")
        self.assertEqual(final["handoff"]["evidence_count"], 1)
        self.assertEqual(final["handoff"]["request_id"], request["request_id"])
        self.assertIsNotNone(final["handoff"]["result_sha256"])
        self.assertEqual(final["plan"], original["plan"])
        for filename, digest in old_files.items():
            self.assertEqual(_fingerprints(self.private)[filename], digest)
        payload = json.dumps(final)
        self.assertNotIn("Synthetic verified claim", payload)
        self.assertNotIn(str(self.root), payload)

    def test_requires_a_preexisting_plan_without_implicit_first_write(self) -> None:
        request, result = self.request_result()
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-not-ready"):
            self.bind(request, result)
        self.assertEqual(_fingerprints(self.private), {})

    def test_idempotent_replay_preserves_both_stage_file_hashes(self) -> None:
        self.plan()
        request, result = self.request_result()
        first = self.bind(request, result)
        before = _fingerprints(self.private)
        second = self.bind(request, result)
        self.assertEqual(second["checkpoint_status"], "unchanged")
        self.assertEqual(first["session_id"], second["session_id"])
        self.assertEqual(before, _fingerprints(self.private))

    def test_restart_validates_existing_capture_and_bound_result(self) -> None:
        self.plan()
        request, result = self.request_result()
        first = self.bind(request, result)
        before = _fingerprints(self.private)
        self.router = OperationalRouter(self.config)
        repeated = self.bind(request, result)
        self.assertEqual(repeated["session_id"], first["session_id"])
        self.assertEqual(repeated["checkpoint_status"], "unchanged")
        self.assertEqual(before, _fingerprints(self.private))

    def test_result_timestamp_only_retry_is_idempotent(self) -> None:
        self.plan()
        request, result = self.request_result()
        self.bind(request, result)
        before = _fingerprints(self.private)
        updated = deepcopy(result)
        updated["created_at"] = "2026-10-16T12:04:00Z"
        self.assertEqual(self.bind(request, updated)["checkpoint_status"], "unchanged")
        self.assertEqual(before, _fingerprints(self.private))

    def test_conflicting_result_is_rejected_without_overwrite(self) -> None:
        plan = self.plan()
        request, result = self.request_result()
        self.bind(request, result)
        before = _fingerprints(self.private)
        altered = deepcopy(result)
        altered["interpretations"][0]["content"] = "Different synthetic proposal"
        with self.assertRaisesRegex(CaptureAttachmentError, "handoff-invalid-or-conflicting"):
            self.bind(request, altered)
        self.assertEqual(before, _fingerprints(self.private))
        self.assertIsNotNone(load_capture_session_checkpoint(self.private, plan["session_id"])["handoff"])

    def test_source_revision_mismatch_refuses_handoff(self) -> None:
        plan = self.plan()
        source = deepcopy(plan["plan"]["sources"][0])
        source["revision"] = "sha256-" + "0" * 64
        request, result = self.request_result(source=source)
        with self.assertRaisesRegex(CaptureAttachmentError, "handoff-invalid-or-conflicting"):
            self.bind(request, result)
        self.assertIsNone(load_capture_session_checkpoint(self.private, plan["session_id"])["handoff"])

    def test_falsely_matched_correlation_or_request_id_refused(self) -> None:
        plan = self.plan()
        request, result = self.request_result()
        result["correlation_id"] = "33333333-3333-4333-8333-333333333333"
        with self.assertRaisesRegex(CaptureAttachmentError, "handoff-invalid-or-conflicting"):
            self.bind(request, result)
        self.assertIsNone(load_capture_session_checkpoint(self.private, plan["session_id"])["handoff"])

    def test_unverified_text_declaration_cannot_be_bound(self) -> None:
        plan = self.plan()
        request, result = self.request_result(text_review="unverified")
        with self.assertRaisesRegex(CaptureAttachmentError, "handoff-invalid-or-conflicting"):
            self.bind(request, result)
        self.assertIsNone(load_capture_session_checkpoint(self.private, plan["session_id"])["handoff"])

    def test_cannot_bind_without_semantic_capability(self) -> None:
        selected = ["page_text_recognition"]
        plan = self.plan(capabilities=selected)
        request, result = self.request_result()
        with self.assertRaisesRegex(CaptureAttachmentError, "handoff-invalid-or-conflicting"):
            self.bind(request, result, capabilities=selected)
        self.assertIsNone(load_capture_session_checkpoint(self.private, plan["session_id"])["handoff"])

    def test_changed_original_bytes_block_binding_after_plan(self) -> None:
        plan = self.plan()
        request, result = self.request_result()
        before = _fingerprints(self.private)
        row = self.router.store.get_capture(self.capture_id)
        assert row is not None
        Path(row["managed_path"]).write_text("Mutated managed original", encoding="utf-8")
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-digest-conflict"):
            self.bind(request, result)
        self.assertEqual(before, _fingerprints(self.private))
        self.assertIsNone(load_capture_session_checkpoint(self.private, plan["session_id"])["handoff"])

    def test_missing_managed_original_blocks_binding_after_plan(self) -> None:
        self.plan()
        request, result = self.request_result()
        row = self.router.store.get_capture(self.capture_id)
        assert row is not None
        Path(row["managed_path"]).unlink()
        before = _fingerprints(self.private)
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-bytes"):
            self.bind(request, result)
        self.assertEqual(before, _fingerprints(self.private))

    def test_corrupt_checkpoint_plan_fails_without_untrusted_recovery(self) -> None:
        plan = self.plan()
        request, result = self.request_result()
        plan_file = self.private / (plan["session_id"] + ".plan.json")
        plan_file.write_bytes(b"invalid")
        before = _fingerprints(self.private)
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-not-ready"):
            self.bind(request, result)
        self.assertEqual(before, _fingerprints(self.private))
        self.assertEqual(len(list(self.private.glob("*.handoff.json"))), 0)

    def test_explicit_capture_purpose_still_disables_execution_and_delivery(self) -> None:
        plan = self.plan(purpose="capture")
        request, result = self.request_result()
        bound = self.bind(request, result, purpose="capture")
        self.assertEqual(bound["session_id"], plan["session_id"])
        self.assertTrue(bound["requires_review"])
        self.assertFalse(bound["execution_authorized"])
        self.assertFalse(bound["delivery_authorized"])
        self.assertFalse(load_capture_session_checkpoint(self.private, plan["session_id"])["execution_authorized"])

    def test_no_changes_to_operational_database_routes_outboxes_or_originals(self) -> None:
        self.plan()
        request, result = self.request_result()
        before_db = self.config.database_path.read_bytes()
        before_outbox = sorted(
            (str(f.relative_to(self.config.outbox_dir)), hashlib.sha256(f.read_bytes()).hexdigest())
            for f in self.config.outbox_dir.rglob("*") if f.is_file()
        )
        row_before = self.router.store.get_capture(self.capture_id)
        original_hash = hashlib.sha256(Path(row_before["managed_path"]).read_bytes()).hexdigest()
        self.bind(request, result)
        self.assertEqual(self.config.database_path.read_bytes(), before_db)
        self.assertEqual(self.router.store.get_capture(self.capture_id), row_before)
        self.assertEqual(hashlib.sha256(Path(row_before["managed_path"]).read_bytes()).hexdigest(), original_hash)
        after_outbox = sorted(
            (str(f.relative_to(self.config.outbox_dir)), hashlib.sha256(f.read_bytes()).hexdigest())
            for f in self.config.outbox_dir.rglob("*") if f.is_file()
        )
        self.assertEqual(after_outbox, before_outbox)
