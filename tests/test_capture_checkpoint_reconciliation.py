"""Read-only original/checkpoint reconciliation using disposable synthetic fixtures.

A checkpoint SHA identifies canonical bytes observed on read; it cannot prove
authenticity, review consent, future file availability or execution permission.
No Folio, provider, destination API or owner-private corpus is used here.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import unittest

from note_router.evidence import (
    inspect_capture_session_checkpoint, load_capture_session_checkpoint,
    make_capture_session, process_semantic_interpretation,
)
from note_router.evidence.session_files import SessionCheckpointError
from note_router.operational.capture_sessions import CaptureAttachmentError
from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter


def _files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


class ReadOnlyTextCheckpointReconciliationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.root = Path(self._temp.name)
        self.config = OperationalConfig.from_paths(
            self.root / "runtime", self.root / "inbox", stable_seconds=0,
        )
        self.router = OperationalRouter(self.config)
        self.private = self.root / "private-checkpoints"
        self.private.mkdir()
        self.source = self.config.inbox_dir / "synthetic-note.txt"
        self.source.write_text("#T Preserve synthetic origin", encoding="utf-8")
        self.capture_id = self.router.process_path(self.source).capture_id
        self.capabilities = ["semantic_interpretation"]

    def plan(self, *, purpose: str = "evaluation") -> dict:
        return self.router.checkpoint_existing_text_capture(
            self.capture_id, self.private, self.capabilities, purpose=purpose,
        )

    def inspect(self, *, purpose: str = "evaluation", capabilities: list[str] | None = None) -> dict:
        return self.router.inspect_existing_text_capture_checkpoint(
            self.capture_id, self.private,
            self.capabilities if capabilities is None else capabilities,
            purpose=purpose,
        )

    def bind(self) -> dict:
        saved = self.plan()
        plan = load_capture_session_checkpoint(self.private, saved["session_id"])
        source = deepcopy(plan["plan"]["sources"][0])
        request = {
            "contract_version": "capture-evidence-v0",
            "record_type": "processing_request",
            "request_id": "11111111-1111-4111-8111-111111111111",
            "correlation_id": "22222222-2222-4222-8222-222222222222",
            "origin": "synthetic-review-fixture",
            "capability": "semantic_interpretation",
            "sources": [source],
            "evidence": [{
                "fragment_id": "synthetic-text-span-a",
                "source_id": source["source_id"],
                "authority": source["authority"],
                "kind": "text_span",
                "review_state": {"text_review": "verified"},
                "revision": "synthetic-revision-a",
                "provenance": {"reviewer_id": "synthetic-not-authenticated"},
                "text": "#T Keep synthetic handoff",
                "confidence": 0.9,
            }],
            "created_at": "2026-10-19T12:00:00Z",
            "delivery_authorized": False,
        }
        result = process_semantic_interpretation(
            request, created_at="2026-10-19T12:01:00Z",
        )
        return self.router.checkpoint_reviewed_text_handoff(
            self.capture_id, self.private, self.capabilities, request, result,
        )

    def test_missing_plan_never_created_by_read_only_inspection(self) -> None:
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-not-ready"):
            self.inspect()
        self.assertEqual(_files(self.private), {})

    def test_plan_stage_reports_exact_canonical_bytes_and_no_authority(self) -> None:
        created = self.plan()
        file = self.private / (created["session_id"] + ".plan.json")
        initial = _files(self.private)
        checked = self.inspect()
        self.assertEqual(checked["session_id"], created["session_id"])
        self.assertEqual(checked["capture_id"], self.capture_id)
        self.assertEqual(checked["checkpoint_stage"], "plan")
        self.assertEqual(checked["source_sha256"], self.router.store.get_capture(self.capture_id)["sha256"])
        self.assertEqual(checked["plan_sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
        self.assertIsNone(checked["handoff_sha256"])
        self.assertTrue(checked["requires_review"])
        self.assertFalse(checked["execution_authorized"])
        self.assertFalse(checked["delivery_authorized"])
        self.assertEqual(_files(self.private), initial)
        self.assertNotIn("Preserve synthetic origin", json.dumps(checked))
        self.assertNotIn(str(self.root), json.dumps(checked))

    def test_generic_inspector_agrees_with_source_bound_api(self) -> None:
        planned = self.plan()
        source = load_capture_session_checkpoint(self.private, planned["session_id"])
        generic = inspect_capture_session_checkpoint(
            self.private, planned["session_id"], expected_plan=source,
        )
        operational = self.inspect()
        for key in ("plan_sha256", "handoff_sha256", "checkpoint_stage",
                    "session_status", "execution_authorized", "delivery_authorized"):
            self.assertEqual(generic[key], operational[key])

    def test_handoff_stage_reports_exact_two_file_hashes(self) -> None:
        handoff = self.bind()
        before = _files(self.private)
        checked = self.inspect()
        plan_path = self.private / (handoff["session_id"] + ".plan.json")
        bound_path = self.private / (handoff["session_id"] + ".handoff.json")
        self.assertEqual(checked["checkpoint_stage"], "handoff")
        self.assertEqual(checked["session_status"], "semantic_review_required")
        self.assertEqual(checked["plan_sha256"], hashlib.sha256(plan_path.read_bytes()).hexdigest())
        self.assertEqual(checked["handoff_sha256"], hashlib.sha256(bound_path.read_bytes()).hexdigest())
        self.assertFalse(checked["delivery_authorized"])
        self.assertFalse(checked["execution_authorized"])
        self.assertEqual(_files(self.private), before)
        self.assertNotIn("Keep synthetic handoff", json.dumps(checked))

    def test_same_checkpoint_and_restart_reconcile_identically(self) -> None:
        self.bind()
        initial = self.inspect()
        original_files = _files(self.private)
        for _ in range(2):
            self.assertEqual(self.inspect(), initial)
        self.router = OperationalRouter(self.config)
        self.assertEqual(self.inspect(), initial)
        self.assertEqual(_files(self.private), original_files)

    def test_deleted_inbox_source_does_not_affect_managed_identity(self) -> None:
        self.plan()
        self.source.unlink()
        self.assertEqual(self.inspect()["checkpoint_stage"], "plan")
        self.assertFalse(self.source.exists())

    def test_changed_managed_original_refused_before_checkpoint_read(self) -> None:
        self.plan()
        row = self.router.store.get_capture(self.capture_id)
        original = Path(row["managed_path"])
        original.write_bytes(b"tampered synthetic source")
        files = _files(self.private)
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-digest-conflict"):
            self.inspect()
        self.assertEqual(_files(self.private), files)

    def test_missing_managed_original_is_not_recovered_from_inbox(self) -> None:
        self.plan()
        managed = Path(self.router.store.get_capture(self.capture_id)["managed_path"])
        managed.unlink()
        self.assertTrue(self.source.exists())
        before = _files(self.private)
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-bytes"):
            self.inspect()
        self.assertEqual(_files(self.private), before)

    def test_wrong_capability_or_purpose_does_not_rebind_existing_checkpoint(self) -> None:
        self.plan()
        before = _files(self.private)
        for selected, purpose in (
            (["page_text_recognition", "semantic_interpretation"], "evaluation"),
            (["semantic_interpretation"], "capture"),
        ):
            with self.subTest(purpose=purpose, caps=selected), self.assertRaisesRegex(
                CaptureAttachmentError, "checkpoint-not-ready",
            ):
                self.inspect(capabilities=selected, purpose=purpose)
        self.assertEqual(_files(self.private), before)

    def test_corrupt_plan_fails_closed_without_repair(self) -> None:
        planned = self.plan()
        path = self.private / (planned["session_id"] + ".plan.json")
        path.write_bytes(b"{")
        before = _files(self.private)
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-not-ready"):
            self.inspect()
        self.assertEqual(_files(self.private), before)

    def test_corrupt_handoff_fails_closed_and_keeps_plan(self) -> None:
        bound = self.bind()
        path = self.private / (bound["session_id"] + ".handoff.json")
        path.write_bytes(b"invalid bound stage")
        before = _files(self.private)
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-not-ready"):
            self.inspect()
        self.assertEqual(_files(self.private), before)

    def test_generic_inspector_rejects_conflicting_expected_plan(self) -> None:
        created = self.plan()
        plan = load_capture_session_checkpoint(self.private, created["session_id"])
        wrong = make_capture_session(
            plan["plan"]["sources"], self.capabilities, purpose="capture",
        )
        with self.assertRaisesRegex(SessionCheckpointError, "plan-conflict"):
            inspect_capture_session_checkpoint(
                self.private, created["session_id"], expected_plan=wrong,
            )
        self.assertIsNone(inspect_capture_session_checkpoint(
            self.private, created["session_id"],
        )["handoff_sha256"])

    def test_generic_inspector_refuses_invalid_expected_plan_and_session_id(self) -> None:
        created = self.plan()
        with self.assertRaisesRegex(SessionCheckpointError, "expected-plan-invalid"):
            inspect_capture_session_checkpoint(
                self.private, created["session_id"], expected_plan={"foo": "bar"},
            )
        with self.assertRaisesRegex(SessionCheckpointError, "session-id"):
            inspect_capture_session_checkpoint(self.private, "../not-a-session")

    def test_root_scope_violations_and_missing_directory_do_not_create_files(self) -> None:
        self.plan()
        initial = _files(self.private)
        for invalid in (
            self.config.data_dir,
            self.config.inbox_dir,
            self.root,
            self.root / "uncreated-checkpoint-dir",
            Path(__file__).resolve().parents[1],
        ):
            with self.subTest(root=invalid), self.assertRaises(CaptureAttachmentError):
                self.router.inspect_existing_text_capture_checkpoint(
                    self.capture_id, invalid, self.capabilities,
                )
        self.assertEqual(_files(self.private), initial)
        self.assertFalse((self.root / "uncreated-checkpoint-dir").exists())

    def test_linked_checkpoint_target_refused_when_hardlinks_are_supported(self) -> None:
        created = self.plan()
        plan = self.private / (created["session_id"] + ".plan.json")
        link = self.root / "synthetic-hardlink-plan"
        try:
            os.link(plan, link)
        except OSError:
            return  # Host does not support this negative fixture.
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-not-ready"):
            self.inspect()

    def test_inspection_never_mutates_capture_route_or_outbox(self) -> None:
        self.bind()
        source_before = self.router.store.get_capture(self.capture_id)
        outbox_before = _files(self.config.outbox_dir)
        checkpoints_before = _files(self.private)
        for _ in range(2):
            self.inspect()
        self.assertEqual(self.router.store.get_capture(self.capture_id), source_before)
        self.assertEqual(_files(self.config.outbox_dir), outbox_before)
        self.assertEqual(_files(self.private), checkpoints_before)
