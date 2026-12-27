from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import threading
import unittest
from unittest.mock import patch

from note_router.operational.config import (
    ConfigurationError,
    DEFAULT_RULES,
    OperationalConfig,
    validate_rules,
)
from note_router.operational.lock import ProcessLock, RuntimeAlreadyActive
from note_router.operational.models import OCRResult
from note_router.operational.pipeline import IngestionError, OCRUnavailable, OperationalRouter


class OperationalFoundationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = OperationalConfig.from_paths(
            self.root / "data",
            self.root / "inbox",
            max_file_bytes=1024 * 1024,
            stable_seconds=0,
        )
        self.router = OperationalRouter(self.config)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write(self, name: str, content: str) -> Path:
        path = self.config.inbox_dir / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_initializes_private_runtime_layout(self) -> None:
        self.assertTrue(self.config.database_path.exists())
        self.assertTrue(self.config.originals_dir.is_dir())
        self.assertTrue(self.config.rules_path.is_file())
        self.assertTrue(self.router.store.integrity()["ok"])

    def test_explicit_task_routes_after_state_is_persisted(self) -> None:
        result = self.router.process_path(self.write("task.txt", "#T Buy fence posts"))
        self.assertEqual(result.status, "routed")
        self.assertEqual(len(result.object_ids), 1)
        obj = self.router.store.get_object(result.object_ids[0])
        self.assertEqual(obj["status"], "routed")
        route = obj["routes"][-1]
        self.assertEqual(route["status"], "delivered")
        artifact = Path(route["external_ref"])
        self.assertTrue(artifact.is_file())
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        self.assertIn(route["delivery_id"], payload["tasks"][0]["description"])
        self.assertEqual(payload["version"], 2)
        self.assertEqual(payload["tasks"][0]["projectId"], payload["projects"][0]["id"])

    def test_planner_aggregate_is_deterministic_and_relational(self) -> None:
        self.router.process_path(self.write("planner.txt", "#T Buy posts"))
        first = self.router.export_planner().read_bytes()
        second = self.router.export_planner().read_bytes()
        self.assertEqual(first, second)
        value = json.loads(first)
        self.assertEqual(set(value), {"version","projects","buckets","tasks","templates","templateDefinitions"})
        bucket_ids = {item["id"] for item in value["buckets"]}
        self.assertIn(value["tasks"][0]["bucketId"], bucket_ids)
        self.assertNotIn(str(self.root), value["tasks"][0]["description"])

    def test_prompt_vault_v2_contract_uses_canonical_content(self) -> None:
        self.router.process_path(self.write("prompt.txt", "#P Explain migration safety"))
        artifact = next((self.config.outbox_dir / "prompt_vault").glob("*.json"))
        value = json.loads(artifact.read_text(encoding="utf-8"))
        self.assertEqual(value["schema_version"], 2)
        self.assertIn("content", value)
        self.assertNotIn("body", value)
        self.assertEqual(value["provenance"]["system"], "handwritten-note-router")

    def test_source_is_copied_not_moved(self) -> None:
        source = self.write("source.txt", "#K Preserve the original")
        result = self.router.process_path(source)
        self.assertTrue(source.exists())
        capture = self.router.store.get_capture(result.capture_id)
        self.assertTrue(Path(capture["managed_path"]).exists())
        self.assertEqual(source.read_bytes(), Path(capture["managed_path"]).read_bytes())

    def test_processed_png_has_png_bytes_when_pillow_available(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow unavailable")
        source = self.config.inbox_dir / "photo.jpg"
        Image.new("RGB", (32, 24), "white").save(source, format="JPEG")
        source.with_suffix(".txt").write_text("#T Process image", encoding="utf-8")
        result = self.router.process_path(source)
        capture = self.router.store.get_capture(result.capture_id)
        processed = Path(capture["processed_path"])
        self.assertEqual(processed.suffix, ".png")
        self.assertTrue(processed.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_duplicate_hash_converges_on_existing_capture(self) -> None:
        first = self.router.process_path(self.write("one.txt", "#T Same content"))
        second_path = self.write("two.txt", "#T Same content")
        second = self.router.process_path(second_path)
        self.assertTrue(second.duplicate)
        self.assertEqual(second.capture_id, first.capture_id)

    def test_untagged_reference_requires_review(self) -> None:
        result = self.router.process_path(self.write("note.txt", "Hydraulic pressure observation"))
        self.assertEqual(result.status, "needs_review")
        review = self.router.store.review_objects()
        self.assertEqual(len(review), 1)
        self.assertEqual(review[0]["kind"], "reference")

    def test_approval_delivers_proposed_route(self) -> None:
        result = self.router.process_path(self.write("review.txt", "A general reference note"))
        obj = self.router.store.get_object(result.object_ids[0])
        self.assertEqual(obj["status"], "needs_review")
        approved = self.router.approve_object(obj["id"])
        self.assertEqual(approved["status"], "routed")
        self.assertEqual(approved["routes"][-1]["status"], "delivered")
        self.assertEqual(self.router.store.get_capture(result.capture_id)["status"], "routed")

    def test_dismissal_reconciles_parent_capture(self) -> None:
        result = self.router.process_path(self.write("dismiss.txt", "A general reference note"))
        self.router.dismiss_object(result.object_ids[0])
        self.assertEqual(self.router.store.get_capture(result.capture_id)["status"], "dismissed")

    def test_failed_route_and_successful_retry_reconcile_parent(self) -> None:
        result = self.router.process_path(self.write("retry.txt", "A general reference note"))
        obj = self.router.store.get_object(result.object_ids[0])
        route_id = obj["routes"][-1]["id"]
        now = "2026-08-09T00:00:00Z"
        self.router.store.begin_route_attempt(route_id, now)
        self.router.store.finish_route(route_id, status="failed", now=now, error="synthetic")
        self.assertEqual(self.router.store.get_capture(result.capture_id)["status"], "partial")
        self.router.retry_route(route_id)
        self.assertEqual(self.router.store.get_capture(result.capture_id)["status"], "routed")

    def test_reroute_records_correction_and_delivers(self) -> None:
        result = self.router.process_path(self.write("reroute.txt", "A general reference note"))
        corrected = self.router.reroute_object(
            result.object_ids[0], "planner_buckets", "Research", "User correction"
        )
        route = corrected["routes"][-1]
        self.assertEqual(route["destination"], "planner_buckets")
        self.assertEqual(route["route_key"], "Research")
        self.assertEqual(route["status"], "delivered")

    def test_identical_reroute_is_idempotent_and_distinct_keys_are_distinct(self) -> None:
        result=self.router.process_path(self.write("idem.txt","General routing note")); object_id=result.object_ids[0]
        first=self.router.reroute_object(object_id,"planner_buckets","Property","same")
        with self.router.store.transaction() as db:
            db.execute("UPDATE routes SET status='failed' WHERE delivery_id=?",(first["routes"][-1]["delivery_id"],))
            db.execute("UPDATE note_objects SET status='needs_review' WHERE id=?",(object_id,))
        second=self.router.reroute_object(object_id,"planner_buckets","Property","same")
        self.assertEqual(len(first["routes"]),len(second["routes"]))
        with self.router.store.connection() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM corrections WHERE object_id=?",(object_id,)).fetchone()[0],1)
        third=self.router.reroute_object(object_id,"planner_buckets","Research","same")
        self.assertNotEqual(third["routes"][-1]["delivery_id"],first["routes"][-1]["delivery_id"])

    def test_concurrent_identical_reroutes_converge(self) -> None:
        result=self.router.process_path(self.write("reroute-race.txt","General concurrent reroute")); object_id=result.object_ids[0]
        errors=[]
        def reroute():
            try:self.router.reroute_object(object_id,"knowledge","Archive","race")
            except Exception as exc:errors.append(exc)
        threads=[threading.Thread(target=reroute) for _ in range(2)]
        [thread.start() for thread in threads]; [thread.join() for thread in threads]
        self.assertEqual(errors,[])
        routes=self.router.store.get_object(object_id)["routes"]
        self.assertEqual(sum(route["route_key"]=="Archive" for route in routes),1)

    def test_delivered_and_dismissed_capture_reconciles_routed(self) -> None:
        result=self.router.process_path(self.write("mixed.txt","#T Delivered\nGeneral review"))
        review=[item for item in result.object_ids if self.router.store.get_object(item)["status"]=="needs_review"][0]
        self.router.dismiss_object(review)
        self.assertEqual(self.router.store.get_capture(result.capture_id)["status"],"routed")

    def test_retry_capture_recovers_from_managed_source_after_original_removed(self) -> None:
        image = self.config.inbox_dir / "retry.png"
        image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
        with patch("note_router.operational.pipeline._tesseract", side_effect=OCRUnavailable("recognition unavailable")):
            failed = self.router.process_path(image)
        self.assertEqual(failed.status, "needs_review")
        capture = self.router.store.recent_captures()[0]
        image.unlink()
        with patch("note_router.operational.pipeline._tesseract", return_value=OCRResult(
                "#T Recovered from managed source", "synthetic-tesseract", 0.99, {"words": []})):
            result = self.router.retry_capture(capture["id"])
        self.assertEqual(result.status, "routed")
        self.assertEqual(len(result.object_ids), 1)
        extraction_engines = [
            item["engine"] for item in self.router.store.get_capture(capture["id"])["extractions"]
        ]
        self.assertEqual(extraction_engines, ["recognition-failure", "synthetic-tesseract"])
        with self.assertRaisesRegex(RuntimeError, "objects already exist"):
            self.router.retry_capture(capture["id"])

    def test_obsolete_route_cannot_be_retried_or_change_current_state(self) -> None:
        result = self.router.process_path(self.write("obsolete.txt", "General obsolete route"))
        object_id = result.object_ids[0]
        old_route = self.router.store.get_object(object_id)["routes"][-1]
        self.router.reroute_object(object_id, "knowledge", "Archive", "new route")
        before = self.router.store.get_route(old_route["id"])
        with self.assertRaisesRegex(RuntimeError, "obsolete"):
            self.router.retry_route(old_route["id"])
        after = self.router.store.get_route(old_route["id"])
        self.assertEqual((before["status"], before["attempt_count"]),
                         (after["status"], after["attempt_count"]))
        self.assertEqual(self.router.store.get_object(object_id)["status"], "routed")

    def test_capture_state_matrix_and_delivered_idempotent_repair(self) -> None:
        result=self.router.process_path(self.write("matrix.txt","#T One\n#T Two")); capture_id=result.capture_id
        objects=[self.router.store.get_object(item) for item in result.object_ids]
        self.assertEqual(self.router.store.get_capture(capture_id)["status"],"routed")
        route_id=objects[1]["routes"][-1]["id"]
        with self.router.store.transaction() as db:
            db.execute("UPDATE routes SET status='pending' WHERE id=?",(route_id,))
        self.assertEqual(self.router.store.reconcile_capture(capture_id,"2026-01-01T00:00:00Z"),"partial")
        with self.router.store.transaction() as db:
            db.execute("UPDATE routes SET status='proposed' WHERE id=?",(route_id,))
            db.execute("UPDATE note_objects SET status='needs_review' WHERE id=?",(objects[1]["id"],))
        self.assertEqual(self.router.store.reconcile_capture(capture_id,"2026-01-01T00:00:01Z"),"needs_review")
        with self.router.store.transaction() as db:
            db.execute("UPDATE routes SET status='delivered' WHERE id=?",(route_id,))
            db.execute("UPDATE note_objects SET status='routed' WHERE id=?",(objects[1]["id"],))
            db.execute("UPDATE captures SET status='partial',error='stale' WHERE id=?",(capture_id,))
        self.router.retry_route(route_id)
        capture=self.router.store.get_capture(capture_id)
        self.assertEqual(capture["status"],"routed"); self.assertIsNone(capture["error"])

    def test_correction_memory_routes_similar_non_explicit_note_but_not_explicit_tag(self) -> None:
        first = self.router.process_path(self.write("memory-one.txt", "Fence north side posts"))
        self.router.reroute_object(first.object_ids[0], "planner_buckets", "Property", "accepted")
        second = self.router.process_path(self.write("memory-two.txt", "Measure fence north side posts"))
        learned = self.router.store.get_object(second.object_ids[0])["routes"][-1]
        self.assertEqual(learned["route_key"], "Property")
        self.assertIn("correction memory example=", learned["reason"])
        explicit = self.router.process_path(self.write("memory-tag.txt", "#P Fence north side posts prompt"))
        tagged_route = self.router.store.get_object(explicit.object_ids[0])["routes"][-1]
        self.assertEqual(tagged_route["destination"], "prompt_vault")
        self.assertIn("explicit handwritten tag", tagged_route["reason"])

    def test_unsupported_extension_is_rejected(self) -> None:
        path = self.write("unsafe.exe", "not executable, but unsupported")
        with self.assertRaises(IngestionError):
            self.router.process_path(path)

    def test_empty_capture_is_rejected(self) -> None:
        path = self.config.inbox_dir / "empty.txt"
        path.write_bytes(b"")
        with self.assertRaises(IngestionError):
            self.router.process_path(path)

    def test_oversized_capture_is_rejected(self) -> None:
        config = OperationalConfig.from_paths(
            self.root / "limited-data",
            self.root / "limited-inbox",
            max_file_bytes=1024,
            stable_seconds=0,
        )
        router = OperationalRouter(config)
        path = config.inbox_dir / "large.txt"
        path.write_bytes(b"x" * 1025)
        with self.assertRaises(IngestionError):
            router.process_path(path)

    def test_scan_skips_image_sidecar_as_independent_capture(self) -> None:
        image = self.config.inbox_dir / "page.png"
        image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
        sidecar = self.config.inbox_dir / "page.txt"
        sidecar.write_text("#I Sidecar-backed idea", encoding="utf-8")
        results = self.router.scan_once(force=True)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "routed")

    def test_invalid_non_loopback_host_fails_closed(self) -> None:
        config = OperationalConfig.from_paths(
            self.root / "bad-data", self.root / "bad-inbox", host="0.0.0.0"
        )
        with self.assertRaises(ConfigurationError):
            config.ensure()

    def test_invalid_threshold_order_is_rejected(self) -> None:
        rules = json.loads(json.dumps(DEFAULT_RULES))
        rules["thresholds"] = {"auto_route": 0.6, "review": 0.8}
        with self.assertRaises(ConfigurationError):
            validate_rules(rules)

    def test_unknown_rule_field_is_rejected(self) -> None:
        rules = json.loads(json.dumps(DEFAULT_RULES))
        rules["surprise"] = True
        with self.assertRaises(ConfigurationError):
            validate_rules(rules)

    def test_process_lock_rejects_second_owner(self) -> None:
        first = ProcessLock(self.config.lock_path).acquire()
        try:
            with self.assertRaises(RuntimeAlreadyActive):
                ProcessLock(self.config.lock_path).acquire()
        finally:
            first.release()

    def test_concurrent_duplicate_processing_does_not_duplicate_capture(self) -> None:
        path = self.write("concurrent.txt", "#T Concurrent task")
        results = []
        errors = []

        def process() -> None:
            try:
                results.append(self.router.process_path(path))
            except Exception as exc:  # pragma: no cover - retained for assertion evidence
                errors.append(exc)

        threads = [threading.Thread(target=process) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual({item.capture_id for item in results}, {results[0].capture_id})
        self.assertEqual(sum(item.duplicate for item in results), 1)


if __name__ == "__main__":
    unittest.main()
