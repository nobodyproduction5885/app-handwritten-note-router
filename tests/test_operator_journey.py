"""Synthetic end-to-end acceptance of the existing watched-folder operator journey.

These tests never read owner-private captures, invoke hosted providers, use
destination credentials, or claim that a downstream app consumed an outbox file.
The committed sample image is paired with deliberately synthetic UTF-8 text;
it is not a real OCR quality or Folio region/geometry evaluation.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter


_SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "samples" / "ocr_sample.png"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _outbox_inventory(root: Path) -> list[tuple[str, str]]:
    """Record local staging artifacts by relative path and content identity."""
    return sorted(
        (str(path.relative_to(root)), _digest(path.read_bytes()))
        for path in root.rglob("*")
        if path.is_file()
    )


class SyntheticOperatorJourneyTests(unittest.TestCase):
    def test_watched_photo_and_review_survive_restart_without_duplicate_delivery(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = OperationalConfig.from_paths(
                root / "runtime", root / "inbox", stable_seconds=0,
            )
            router = OperationalRouter(config)

            # The image's OCR-safe sidecar is a test fixture, not an OCR claim.
            photograph = config.inbox_dir / "photo.png"
            image_bytes = _SAMPLE_IMAGE.read_bytes()
            photograph.write_bytes(image_bytes)
            sidecar = photograph.with_suffix(".txt")
            sidecar.write_text("#I Design a synthetic shelf", encoding="utf-8")
            reference = config.inbox_dir / "reference.txt"
            reference.write_text(
                "This synthetic reference describes shelf dimensions.",
                encoding="utf-8",
            )

            first = router.scan_once(force=True)
            self.assertEqual(len(first), 2)
            self.assertEqual({result.status for result in first}, {"routed", "needs_review"})
            self.assertTrue(all(not result.duplicate for result in first))
            self.assertTrue(all(not result.errors for result in first))

            # Scanning an image+sidecar produces one photo capture, never a
            # spurious independent text capture from the sidecar.
            photo_id = "cap_" + _digest(image_bytes)[:24]
            reference_id = "cap_" + _digest(reference.read_bytes())[:24]
            self.assertEqual({result.capture_id for result in first}, {photo_id, reference_id})
            self.assertTrue(photograph.is_file())
            self.assertTrue(sidecar.is_file())
            photo_record = router.store.get_capture(photo_id)
            self.assertIsNotNone(photo_record)
            assert photo_record is not None
            self.assertEqual(Path(photo_record["managed_path"]).read_bytes(), image_bytes)
            self.assertEqual(photo_record["extractions"][-1]["engine"], "sidecar-transcription")
            photo_object = router.store.get_object(photo_record["objects"][0]["id"])
            self.assertIsNotNone(photo_object)
            assert photo_object is not None
            self.assertEqual(photo_object["kind"], "idea")
            self.assertEqual(photo_object["routes"][-1]["destination"], "planner_buckets")
            self.assertEqual(photo_object["routes"][-1]["status"], "delivered")
            self.assertTrue(Path(photo_object["routes"][-1]["external_ref"]).is_file())

            # Non-explicit text remains review-required and is not silently sent.
            review = router.store.review_objects()
            self.assertEqual(len(review), 1)
            pending = review[0]
            self.assertEqual(pending["kind"], "reference")
            self.assertEqual(pending["capture_id"], reference_id)
            before_approval = router.store.latest_route_for_object(pending["id"])
            self.assertIsNotNone(before_approval)
            assert before_approval is not None
            self.assertEqual(before_approval["status"], "proposed")

            approved = router.approve_object(pending["id"])
            self.assertEqual(approved["status"], "routed")
            self.assertEqual(approved["routes"][-1]["status"], "delivered")
            self.assertEqual(approved["routes"][-1]["destination"], "knowledge")
            self.assertTrue(Path(approved["routes"][-1]["external_ref"]).is_file())
            self.assertEqual(router.store.review_objects(), [])

            # These are local staging artifacts, not downstream consumption ACKs.
            inventory_before = _outbox_inventory(config.outbox_dir)
            self.assertGreaterEqual(len(inventory_before), 2)
            rebooted = OperationalRouter(config)
            observed_again = rebooted.scan_once(force=True)
            self.assertEqual(len(observed_again), 2)
            self.assertTrue(all(result.duplicate for result in observed_again))
            self.assertTrue(all(result.status == "routed" for result in observed_again))
            self.assertEqual(
                {result.capture_id for result in observed_again}, {photo_id, reference_id},
            )
            self.assertEqual(_outbox_inventory(config.outbox_dir), inventory_before)
            self.assertEqual(rebooted.store.review_objects(), [])
            self.assertEqual(
                Path(rebooted.store.get_capture(photo_id)["managed_path"]).read_bytes(),
                image_bytes,
            )

    def test_replacing_watched_text_creates_new_capture_without_rewriting_prior_source(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = OperationalConfig.from_paths(
                root / "runtime", root / "inbox", stable_seconds=0,
            )
            router = OperationalRouter(config)
            source = config.inbox_dir / "tagged.txt"
            initial_bytes = b"#T Buy synthetic pencils"
            revised_bytes = b"#T Buy synthetic erasers"
            source.write_bytes(initial_bytes)

            first = router.scan_once(force=True)
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0].status, "routed")
            original = router.store.get_capture(first[0].capture_id)
            self.assertIsNotNone(original)
            assert original is not None
            managed = Path(original["managed_path"])
            self.assertEqual(managed.read_bytes(), initial_bytes)
            prior_inventory = _outbox_inventory(config.outbox_dir)

            source.write_bytes(revised_bytes)
            second = router.scan_once(force=True)
            self.assertEqual(len(second), 1)
            self.assertEqual(second[0].status, "routed")
            self.assertFalse(second[0].duplicate)
            self.assertNotEqual(second[0].capture_id, first[0].capture_id)
            self.assertEqual(managed.read_bytes(), initial_bytes)
            self.assertEqual(
                Path(router.store.get_capture(second[0].capture_id)["managed_path"]).read_bytes(),
                revised_bytes,
            )
            self.assertGreater(len(_outbox_inventory(config.outbox_dir)), len(prior_inventory))
