"""Synthetic acceptance for explicit owner-private session checkpoint persistence.

Uses only temporary directories and the repository's existing synthetic Folio
fixture. Does not touch an operational .data root, private corpus, destination
API, native OCR, model, or network.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from note_router.evidence import (
    bind_semantic_handoff, make_capture_session, process_semantic_interpretation,
)
from note_router.evidence.session_files import (
    SessionCheckpointError, load_capture_session_checkpoint,
    save_capture_session_checkpoint,
)

REQUEST = Path(__file__).resolve().parents[1] / "samples" / "folio-evidence-request-v0.sample.json"
WHEN = "2026-10-06T12:01:00Z"


def fixture() -> tuple[dict, dict, dict]:
    request = json.loads(REQUEST.read_text(encoding="utf-8"))
    planned = make_capture_session(
        request["sources"], ["page_text_recognition", "semantic_interpretation"],
    )
    result = process_semantic_interpretation(request, created_at=WHEN)
    return request, planned, bind_semantic_handoff(planned, request, result)


def private_root(temporary: str) -> Path:
    path = Path(temporary) / "owner-private-session-checkpoints"
    path.mkdir()
    return path


def inventory(root: Path) -> dict[str, str]:
    return {
        child.name: hashlib.sha256(child.read_bytes()).hexdigest()
        for child in root.iterdir()
        if child.is_file()
    }


class SessionCheckpointTests(unittest.TestCase):
    def test_created_plan_survives_fresh_load_with_false_authorization(self) -> None:
        _, plan, _ = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            created = save_capture_session_checkpoint(root, plan)
            self.assertEqual(created["stage"], "plan")
            self.assertEqual(created["status"], "created")
            restored = load_capture_session_checkpoint(root, plan["session_id"])
            self.assertEqual(restored, plan)
            self.assertFalse(restored["execution_authorized"])
            self.assertFalse(restored["delivery_authorized"])
            self.assertIsNone(restored["handoff"])

    def test_bound_stage_reloads_without_clearing_original_plan(self) -> None:
        _, plan, bound = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            first = inventory(root)
            saved = save_capture_session_checkpoint(root, bound)
            self.assertEqual(saved["stage"], "handoff")
            self.assertEqual(saved["status"], "created")
            self.assertGreater(len(inventory(root)), len(first))
            for name, digest in first.items():
                self.assertEqual(inventory(root)[name], digest)
            restored = load_capture_session_checkpoint(root, plan["session_id"])
            self.assertEqual(restored, bound)
            self.assertEqual(restored["status"], "semantic_review_required")
            self.assertFalse(restored["execution_authorized"])
            self.assertFalse(restored["delivery_authorized"])

    def test_duplicate_plan_and_handoff_are_create_only_idempotent(self) -> None:
        _, plan, bound = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            save_capture_session_checkpoint(root, bound)
            initial = inventory(root)
            for snapshot in (plan, bound, plan, bound):
                repeated = save_capture_session_checkpoint(root, snapshot)
                self.assertEqual(repeated["status"], "unchanged")
            self.assertEqual(inventory(root), initial)

    def test_handoff_requires_a_preexisting_matching_plan(self) -> None:
        _, plan, bound = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            with self.assertRaisesRegex(SessionCheckpointError, "missing-plan"):
                save_capture_session_checkpoint(root, bound)
            self.assertEqual(inventory(root), {})
            self.assertFalse((root / (plan["session_id"] + ".handoff.json")).exists())

    def test_conflicting_bound_material_never_overwrites_first_result(self) -> None:
        _, plan, bound = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            save_capture_session_checkpoint(root, bound)
            before = inventory(root)
            altered = deepcopy(bound)
            altered["handoff"]["result_sha256"] = "f" * 64
            with self.assertRaisesRegex(SessionCheckpointError, "content-conflict"):
                save_capture_session_checkpoint(root, altered)
            self.assertEqual(inventory(root), before)
            self.assertEqual(load_capture_session_checkpoint(root, plan["session_id"]), bound)

    def test_concurrent_conflicts_publish_at_most_one_complete_handoff(self) -> None:
        _, plan, bound = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            alternate = deepcopy(bound)
            alternate["handoff"]["result_sha256"] = "e" * 64
            def worker(snapshot: dict) -> str:
                try:
                    return save_capture_session_checkpoint(root, snapshot)["status"]
                except SessionCheckpointError:
                    return "conflict"
            with ThreadPoolExecutor(max_workers=2) as executor:
                outcomes = list(executor.map(worker, (bound, alternate)))
            self.assertEqual(sorted(outcomes), ["conflict", "created"])
            saved = load_capture_session_checkpoint(root, plan["session_id"])
            self.assertIn(saved, (bound, alternate))
            self.assertEqual(len(list(root.glob("*.handoff.json"))), 1)

    def test_corrupted_plan_refuses_load_and_handoff(self) -> None:
        _, plan, bound = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            plan_path = root / (plan["session_id"] + ".plan.json")
            plan_path.write_text("{}", encoding="utf-8")
            with self.assertRaises(SessionCheckpointError):
                load_capture_session_checkpoint(root, plan["session_id"])
            with self.assertRaises(SessionCheckpointError):
                save_capture_session_checkpoint(root, bound)
            self.assertFalse((root / (plan["session_id"] + ".handoff.json")).exists())

    def test_noncanonical_plan_bytes_are_rejected(self) -> None:
        _, plan, _ = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            plan_path = root / (plan["session_id"] + ".plan.json")
            plan_path.write_text(
                json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8",
            )
            with self.assertRaisesRegex(SessionCheckpointError, "file-noncanonical"):
                load_capture_session_checkpoint(root, plan["session_id"])

    def test_corrupted_bound_fails_closed_without_rewriting_plan(self) -> None:
        _, plan, bound = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            plan_name = plan["session_id"] + ".plan.json"
            plan_hash = inventory(root)[plan_name]
            save_capture_session_checkpoint(root, bound)
            (root / (plan["session_id"] + ".handoff.json")).write_bytes(b"not JSON")
            with self.assertRaises(SessionCheckpointError):
                load_capture_session_checkpoint(root, plan["session_id"])
            self.assertEqual(inventory(root)[plan_name], plan_hash)

    def test_different_source_revision_keeps_both_identities(self) -> None:
        request, plan, _ = fixture()
        changed = deepcopy(request)
        changed["sources"][0]["revision"] = "new-reviewed-revision"
        revised = make_capture_session(
            changed["sources"], plan["plan"]["requested_capabilities"],
        )
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            save_capture_session_checkpoint(root, plan)
            save_capture_session_checkpoint(root, revised)
            self.assertNotEqual(plan["session_id"], revised["session_id"])
            self.assertEqual(load_capture_session_checkpoint(root, plan["session_id"]), plan)
            self.assertEqual(load_capture_session_checkpoint(root, revised["session_id"]), revised)

    def test_orphan_partial_does_not_recover_or_delete_other_files(self) -> None:
        _, plan, _ = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            orphan = root / ".session-unfinished.partial"
            foreign = root / "owner-documents.txt"
            orphan.write_bytes(b"temporary private bytes")
            foreign.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(SessionCheckpointError, "missing-plan"):
                load_capture_session_checkpoint(root, plan["session_id"])
            save_capture_session_checkpoint(root, plan)
            self.assertEqual(load_capture_session_checkpoint(root, plan["session_id"]), plan)
            self.assertEqual(orphan.read_bytes(), b"temporary private bytes")
            self.assertEqual(foreign.read_text(encoding="utf-8"), "keep")

    def test_refuses_missing_root_and_creates_no_directory(self) -> None:
        _, plan, _ = fixture()
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "uncreated"
            with self.assertRaises(SessionCheckpointError):
                save_capture_session_checkpoint(root, plan)
            self.assertFalse(root.exists())

    def test_refuses_repository_checkout_and_relative_root(self) -> None:
        _, plan, _ = fixture()
        repository = Path(__file__).resolve().parents[1]
        with self.assertRaisesRegex(SessionCheckpointError, "root-in-checkout"):
            save_capture_session_checkpoint(repository, plan)
        with self.assertRaisesRegex(SessionCheckpointError, "root-scope"):
            save_capture_session_checkpoint(Path("relative-root"), plan)

    def test_rejects_malformed_session_ids_before_interpreting_file_paths(self) -> None:
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            for bad in ("../escape", "capsession_x", "", None, "capsession_" + "f" * 63):
                with self.subTest(bad=bad), self.assertRaisesRegex(
                    SessionCheckpointError, "session-id"
                ):
                    load_capture_session_checkpoint(root, bad)
            self.assertEqual(inventory(root), {})

    def test_refuses_authorization_or_fabricated_plan_as_a_checkpoint(self) -> None:
        _, plan, _ = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            for mutate in (
                lambda x: x.update(delivery_authorized=True),
                lambda x: x.update(execution_authorized=True),
                lambda x: x["plan"]["steps"][0].update(status="completed"),
            ):
                altered = deepcopy(plan)
                mutate(altered)
                with self.assertRaises(SessionCheckpointError):
                    save_capture_session_checkpoint(root, altered)
            self.assertEqual(inventory(root), {})

    def test_linked_roots_and_file_targets_are_rejected_when_supported(self) -> None:
        _, plan, _ = fixture()
        with TemporaryDirectory() as temporary:
            root = private_root(temporary)
            linked_root = Path(temporary) / "session-link"
            try:
                linked_root.symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                pass  # Capability may be unavailable on restricted Windows.
            else:
                with self.assertRaisesRegex(SessionCheckpointError, "root-unsafe"):
                    save_capture_session_checkpoint(linked_root, plan)
            save_capture_session_checkpoint(root, plan)
            real_file = root / (plan["session_id"] + ".plan.json")
            linked_file = root / "outside-hardlink-proof.json"
            try:
                os.link(real_file, linked_file)
            except OSError:
                pass
            else:
                with self.assertRaisesRegex(SessionCheckpointError, "file-unsafe"):
                    load_capture_session_checkpoint(root, plan["session_id"])
                self.assertTrue(linked_file.exists())
