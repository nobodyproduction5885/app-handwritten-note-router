"""Opt-in operational capture -> private passive session integration contracts.

All captures and checkpoint directories are synthetic and disposable. These
tests never use private images, runtime profiles, credentials or real delivery.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from note_router.evidence import load_capture_session_checkpoint
from note_router.operational.capture_sessions import CaptureAttachmentError
from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter

_SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "samples" / "ocr_sample.png"


def _files(root: Path) -> dict[str, str]:
    return {
        str(file.relative_to(root)): hashlib.sha256(file.read_bytes()).hexdigest()
        for file in root.rglob("*") if file.is_file()
    }


class TextCaptureAttachmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.config = OperationalConfig.from_paths(
            self.root / "runtime", self.root / "inbox",
            stable_seconds=0,
        )
        self.router = OperationalRouter(self.config)
        self.checkpoints = self.root / "private-checkpoints"
        self.checkpoints.mkdir()

    def tearDown(self) -> None:
        self._temp.cleanup()

    def capture(self, text: str = "#T Keep the synthetic receipt", name: str = "note.txt") -> tuple[str, Path]:
        source = self.config.inbox_dir / name
        source.write_text(text, encoding="utf-8")
        result = self.router.process_path(source)
        self.assertIn(result.status, {"routed", "needs_review"})
        return result.capture_id, source

    def attach(self, capture_id: str, **changes: object) -> dict:
        return self.router.checkpoint_existing_text_capture(
            capture_id,
            changes.get("checkpoint_root", self.checkpoints),
            changes.get("requested_capabilities", ["semantic_interpretation"]),
            purpose=changes.get("purpose", "evaluation"),
        )

    def test_real_managed_text_identity_produces_inert_private_plan(self) -> None:
        capture_id, _ = self.capture()
        existing = self.router.store.get_capture(capture_id)
        assert existing is not None
        status = self.attach(capture_id)
        self.assertEqual(status["checkpoint_status"], "created")
        self.assertEqual(status["checkpoint_stage"], "plan")
        self.assertEqual(status["session_status"], "awaiting_verified_evidence")
        self.assertTrue(status["requires_review"])
        self.assertFalse(status["execution_authorized"])
        self.assertFalse(status["delivery_authorized"])
        session = load_capture_session_checkpoint(
            self.checkpoints, status["session_id"],
        )
        self.assertEqual(session["purpose"], "evaluation")
        self.assertEqual(session["status"], "awaiting_verified_evidence")
        source = session["plan"]["sources"][0]
        self.assertEqual(source["source_id"], capture_id)
        self.assertEqual(source["authority"], "handwritten-note-router")
        self.assertEqual(source["media_type"], "text/plain")
        self.assertEqual(source["revision"], "sha256-" + existing["sha256"])
        self.assertEqual(source["content_hash"]["digest"], existing["sha256"])
        self.assertEqual(source["coordinate_basis"], {"units": "none"})
        self.assertNotIn("Keep the synthetic receipt", json.dumps(session))
        self.assertNotIn(str(self.root), json.dumps(session))

    def test_no_new_operational_delivery_objects_or_database_mutation(self) -> None:
        capture_id, _ = self.capture()
        originals = _files(self.config.originals_dir)
        outbox = _files(self.config.outbox_dir)
        before = self.router.store.get_capture(capture_id)
        db_bytes = self.config.database_path.read_bytes()
        status = self.attach(capture_id)
        self.assertEqual(status["checkpoint_status"], "created")
        self.assertEqual(self.router.store.get_capture(capture_id), before)
        self.assertEqual(self.config.database_path.read_bytes(), db_bytes)
        self.assertEqual(_files(self.config.originals_dir), originals)
        self.assertEqual(_files(self.config.outbox_dir), outbox)

    def test_no_reprocessing_of_missing_original_inbox_source(self) -> None:
        capture_id, inbox_path = self.capture()
        inbox_path.unlink()
        first = self.attach(capture_id)
        self.assertEqual(first["checkpoint_status"], "created")
        self.assertEqual(self.attach(capture_id)["checkpoint_status"], "unchanged")
        self.assertFalse(inbox_path.exists())

    def test_restart_readback_is_stable_and_idempotent(self) -> None:
        capture_id, _ = self.capture()
        first = self.attach(capture_id)
        old_files = _files(self.checkpoints)
        resumed = OperationalRouter(self.config)
        same = resumed.checkpoint_existing_text_capture(
            capture_id, self.checkpoints, ["semantic_interpretation"],
        )
        self.assertEqual(same["session_id"], first["session_id"])
        self.assertEqual(same["checkpoint_status"], "unchanged")
        self.assertEqual(_files(self.checkpoints), old_files)

    def test_different_captured_source_hash_creates_distinct_session(self) -> None:
        first_id, path = self.capture()
        first = self.attach(first_id)
        path.write_text("#T Keep another synthetic note", encoding="utf-8")
        new_id = self.router.process_path(path).capture_id
        second = self.attach(new_id)
        self.assertNotEqual(first_id, new_id)
        self.assertNotEqual(first["session_id"], second["session_id"])
        self.assertEqual(len(list(self.checkpoints.glob("*.plan.json"))), 2)
        self.assertEqual(
            load_capture_session_checkpoint(self.checkpoints, first["session_id"])["plan"]["sources"][0]["source_id"],
            first_id,
        )

    def test_managed_source_byte_conflict_fails_closed(self) -> None:
        capture_id, _ = self.capture()
        managed = Path(self.router.store.get_capture(capture_id)["managed_path"])
        managed.write_bytes(b"#T Tampered after preservation")
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-digest-conflict"):
            self.attach(capture_id)
        self.assertEqual(_files(self.checkpoints), {})

    def test_missing_managed_bytes_fails_without_fallback_to_inbox(self) -> None:
        capture_id, source = self.capture()
        managed = Path(self.router.store.get_capture(capture_id)["managed_path"])
        managed.unlink()
        self.assertTrue(source.is_file())
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-bytes"):
            self.attach(capture_id)
        self.assertEqual(_files(self.checkpoints), {})

    def test_image_sidecar_does_not_masquerade_as_verified_page_regions(self) -> None:
        photo = self.config.inbox_dir / "photo.png"
        photo.write_bytes(_SAMPLE_IMAGE.read_bytes())
        photo.with_suffix(".txt").write_text("#T Synthetic photo note", encoding="utf-8")
        result = self.router.process_path(photo)
        with self.assertRaisesRegex(CaptureAttachmentError, "unsupported-media"):
            self.attach(result.capture_id)
        self.assertEqual(_files(self.checkpoints), {})

    def test_missing_or_invalid_capture_id_is_rejected(self) -> None:
        for capture_id in ("", "cap_fake", "../escape", "cap_" + "f" * 24, None):
            with self.subTest(capture_id=capture_id), self.assertRaises(CaptureAttachmentError):
                self.attach(capture_id)
        self.assertEqual(_files(self.checkpoints), {})

    def test_bad_capability_and_run_purpose_do_not_authorize(self) -> None:
        capture_id, _ = self.capture()
        for kwargs in (
            {"requested_capabilities": ["unknown-processor"]},
            {"requested_capabilities": ["semantic_interpretation", "semantic_interpretation"]},
            {"purpose": "auto-run"},
        ):
            with self.subTest(case=kwargs), self.assertRaisesRegex(
                CaptureAttachmentError, "checkpoint-rejected"
            ):
                self.attach(capture_id, **kwargs)
        self.assertEqual(_files(self.checkpoints), {})

    def test_explicit_text_capabilities_never_run_unrequested_specialists(self) -> None:
        capture_id, _ = self.capture()
        status = self.attach(capture_id, requested_capabilities=[
            "page_text_recognition", "semantic_interpretation",
        ])
        plan = load_capture_session_checkpoint(self.checkpoints, status["session_id"])
        steps = plan["plan"]["steps"]
        self.assertEqual(steps[0]["capability"], "page_text_recognition")
        self.assertEqual(steps[0]["status"], "blocked_unsupported_source_type")
        self.assertEqual(steps[1]["status"], "blocked_needs_verified_evidence")
        self.assertFalse(plan["execution_authorized"])

    def test_runtime_and_watched_inbox_cannot_be_checkpoint_directories(self) -> None:
        capture_id, _ = self.capture()
        for target in (
            self.config.data_dir,
            self.config.data_dir / "subfolder",
            self.config.inbox_dir,
            self.config.inbox_dir / "subfolder",
            self.root,
        ):
            with self.subTest(target=target), self.assertRaisesRegex(
                CaptureAttachmentError, "checkpoint-overlap"
            ):
                self.attach(capture_id, checkpoint_root=target)
        self.assertEqual(_files(self.checkpoints), {})

    def test_checkpoint_directory_must_exist_and_remain_outside_git(self) -> None:
        capture_id, _ = self.capture()
        missing = self.root / "missing"
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-rejected"):
            self.attach(capture_id, checkpoint_root=missing)
        self.assertFalse(missing.exists())
        checkout = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(CaptureAttachmentError, "checkpoint-rejected"):
            self.attach(capture_id, checkpoint_root=checkout)

    def test_recorded_managed_path_cannot_be_redirected(self) -> None:
        capture_id, original = self.capture()
        self.router.store.update_capture(
            capture_id, managed_path=str(original), updated_at="2026-10-16T00:00:00Z",
        )
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-location"):
            self.attach(capture_id)
        self.assertEqual(_files(self.checkpoints), {})

    def test_processing_capture_state_does_not_qualify(self) -> None:
        capture_id, _ = self.capture()
        self.router.store.update_capture(
            capture_id, status="processing", updated_at="2026-10-16T00:00:00Z",
        )
        with self.assertRaisesRegex(CaptureAttachmentError, "capture-in-progress"):
            self.attach(capture_id)
        self.assertEqual(_files(self.checkpoints), {})

    def test_linked_managed_file_refused_when_hardlinks_available(self) -> None:
        capture_id, _ = self.capture()
        managed = Path(self.router.store.get_capture(capture_id)["managed_path"])
        alias = self.root / "same-physical-bytes.txt"
        try:
            os.link(managed, alias)
        except OSError:
            return  # No hardlink support; existing checksum guards still apply.
        with self.assertRaisesRegex(CaptureAttachmentError, "managed-link"):
            self.attach(capture_id)
        self.assertEqual(_files(self.checkpoints), {})
