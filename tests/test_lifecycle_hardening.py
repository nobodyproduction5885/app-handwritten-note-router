from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import unittest

import note_router.operational.pipeline as pipeline_module
from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import IngestionError, OCRUnavailable, OperationalRouter
from note_router.operational.store import StoreError


class LifecycleHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.config=OperationalConfig.from_paths(self.root/"data",self.root/"inbox",
            stable_seconds=10,max_file_bytes=1024*1024)
        self.router=OperationalRouter(self.config)

    def tearDown(self): self.tmp.cleanup()

    def write(self,name,text):
        path=self.config.inbox_dir/name; path.write_text(text,encoding="utf-8"); return path

    def test_watcher_requires_two_unchanged_observations_and_interval(self):
        path=self.write("stable.txt","#T stable")
        with patch("note_router.operational.pipeline.time.monotonic",side_effect=[100.0,105.0,111.0]):
            self.assertEqual(self.router.scan_once(),[])
            self.assertEqual(self.router.scan_once(),[])
            self.assertEqual(len(self.router.scan_once()),1)
        self.assertNotIn(path.resolve(),self.router._stability)

    def test_watcher_resets_for_size_mtime_replacement_sidecar_and_deletion(self):
        image=self.config.inbox_dir/"unit.png"; image.write_bytes(b"image")
        sidecar=image.with_suffix(".txt"); sidecar.write_text("#T one",encoding="utf-8")
        with patch("note_router.operational.pipeline.time.monotonic",return_value=1.0): self.router.scan_once()
        first=self.router._stability[image.resolve()][0]
        image.write_bytes(b"image-more")
        with patch("note_router.operational.pipeline.time.monotonic",return_value=2.0): self.router.scan_once()
        self.assertNotEqual(first,self.router._stability[image.resolve()][0])
        os.utime(image,ns=(image.stat().st_atime_ns,image.stat().st_mtime_ns+10_000))
        with patch("note_router.operational.pipeline.time.monotonic",return_value=3.0): self.router.scan_once()
        sidecar.write_text("#T changed",encoding="utf-8")
        with patch("note_router.operational.pipeline.time.monotonic",return_value=4.0): self.router.scan_once()
        self.assertEqual(self.router._stability[image.resolve()][1],4.0)
        image.unlink(); sidecar.unlink()
        with patch("note_router.operational.pipeline.time.monotonic",return_value=5.0): self.router.scan_once()
        self.assertNotIn(image.resolve(),self.router._stability)

    def test_force_bypasses_observation_but_keeps_source_verification(self):
        result=self.router.scan_once(force=True)
        self.assertEqual(result,[])
        self.write("forced.txt","#T forced")
        self.assertEqual(self.router.scan_once(force=True)[0].status,"routed")

    def test_watcher_paused_writer_and_same_path_replacement_reset_stability(self):
        path=self.write("paused.txt","#T part")
        with patch("note_router.operational.pipeline.time.monotonic",return_value=1.0): self.router.scan_once()
        path.write_text("#T part resumed",encoding="utf-8")
        with patch("note_router.operational.pipeline.time.monotonic",return_value=20.0): self.assertEqual(self.router.scan_once(),[])
        replacement=self.root/"replacement.txt"; replacement.write_text("#T replacement",encoding="utf-8")
        os.replace(replacement,path)
        with patch("note_router.operational.pipeline.time.monotonic",return_value=40.0): self.assertEqual(self.router.scan_once(),[])
        self.assertEqual(self.router._stability[path.resolve()][1],40.0)

    def test_duplicate_hash_repairs_missing_managed_source_and_preserves_identity(self):
        first=self.router.process_path(self.write("first.txt","#T recover source"))
        capture=self.router.store.get_capture(first.capture_id); Path(capture["managed_path"]).unlink()
        second=self.write("second.txt","#T recover source")
        result=self.router.process_path(second)
        self.assertEqual(result.capture_id,first.capture_id)
        self.assertTrue(Path(capture["managed_path"]).is_file())

    def test_atomic_object_batch_rolls_back_first_object(self):
        def fail(stage):
            if stage=="after_first_object": raise StoreError("injected batch failure")
        router=OperationalRouter(OperationalConfig.from_paths(self.root/"batch",self.root/"batch-inbox",
            stable_seconds=0),failure_hook=fail)
        note=router.config.inbox_dir/"multi.txt"; note.write_text("#T one\n#T two",encoding="utf-8")
        with self.assertRaisesRegex(StoreError,"injected"):
            router.process_path(note)
        capture=router.store.recent_captures()[0]
        self.assertEqual(router.store.get_capture(capture["id"])["objects"],[])
        self.assertEqual(len(router.store.get_capture(capture["id"])["extractions"]),1)

    def test_legacy_partial_object_state_is_reported_repair_required(self):
        result=self.router.process_path(self.write("partial.txt","#T one\n#T two"))
        with self.router.store.transaction() as db:
            second=result.object_ids[1]
            db.execute("DELETE FROM routes WHERE object_id=?",(second,))
        duplicate=self.write("partial-copy.txt","#T one\n#T two")
        with self.assertRaisesRegex(StoreError,"repair is required"):
            self.router.process_path(duplicate)
        capture=self.router.store.get_capture(result.capture_id)
        self.assertEqual(capture["status"],"partial")
        self.assertIn("repair is required",capture["error"])

    def test_active_route_a_b_a_and_single_active_invariant(self):
        result=self.router.process_path(self.write("routes.txt","General route history")); oid=result.object_ids[0]
        self.router.reroute_object(oid,"planner_buckets","A","a")
        self.router.reroute_object(oid,"knowledge","B","b")
        self.router.reroute_object(oid,"planner_buckets","A","a")
        obj=self.router.store.get_object(oid)
        active=[route for route in obj["routes"] if route["is_active"]]
        self.assertEqual(len(active),1); self.assertEqual(active[0]["route_key"],"A")
        with self.router.store.connection() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM corrections WHERE object_id=?",(oid,)).fetchone()[0],3)
        with self.router.store.connection() as db:
            with self.assertRaises(Exception):
                db.execute("UPDATE routes SET is_active=1 WHERE object_id=?",(oid,))
        planner=self.router.planner_export_bytes().decode()
        self.assertEqual(planner.count('"id": "task_'),1)

    def test_dismissal_deactivates_and_blocks_retry_approval_recovery(self):
        result=self.router.process_path(self.write("dismiss.txt","General dismiss")); oid=result.object_ids[0]
        route=self.router.store.latest_route_for_object(oid)
        self.router.dismiss_object(oid)
        self.assertIsNone(self.router.store.latest_route_for_object(oid))
        with self.assertRaises(StoreError): self.router.retry_route(route["id"])
        with self.assertRaises(StoreError): self.router.approve_object(oid)
        self.assertEqual(self.router.recover_routes(),[])

    def test_planner_export_excludes_superseded_and_dismissed_routes(self):
        result=self.router.process_path(self.write("planner.txt","#T planner active")); oid=result.object_ids[0]
        self.assertEqual(self.router.planner_export_bytes().decode().count('"id": "task_'),1)
        self.router.reroute_object(oid,"knowledge","Archive","move")
        self.assertEqual(self.router.planner_export_bytes().decode().count('"id": "task_'),0)
        self.router.reroute_object(oid,"planner_buckets","Return","return")
        self.assertEqual(self.router.planner_export_bytes().decode().count('"id": "task_'),1)
        self.router.dismiss_object(oid)
        self.assertEqual(self.router.planner_export_bytes().decode().count('"id": "task_'),0)

    def test_retry_transcription_is_preserved_and_clears_ocr_error_for_review(self):
        image=self.config.inbox_dir/"retry.png"
        image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
        with patch("note_router.operational.pipeline._tesseract",side_effect=OCRUnavailable("missing OCR")):
            failed=self.router.process_path(image)
        self.assertIn("missing OCR",self.router.store.get_capture(failed.capture_id)["error"])
        image.unlink(); transcription=self.root/"review.txt"
        transcription.write_text("General review item",encoding="utf-8")
        result=self.router.retry_capture(failed.capture_id,transcription)
        capture=self.router.store.get_capture(failed.capture_id)
        self.assertEqual(result.status,"needs_review"); self.assertIsNone(capture["error"])
        extraction=capture["extractions"][-1]
        self.assertEqual(extraction["text"],"General review item")
        preserved=self.config.data_dir/"transcriptions"/failed.capture_id
        self.assertEqual(len(list(preserved.glob("*.txt"))),1)
        self.assertEqual(extraction["metadata"]["provider"],"operator-transcription")

    def test_initial_sidecar_is_immutable_and_recognition_uses_preserved_bytes(self):
        image=self.config.inbox_dir/"sidecar.png"
        image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
        sidecar=image.with_suffix(".txt"); sidecar.write_text("#T immutable sidecar",encoding="utf-8")
        result=self.router.process_path(image)
        capture=self.router.store.get_capture(result.capture_id)
        extraction=capture["extractions"][-1]; metadata=extraction["metadata"]
        preserved=self.config.data_dir/metadata["preserved_relative_path"]
        self.assertEqual(extraction["engine"],"sidecar-transcription")
        self.assertEqual(metadata["provider"],"sidecar-transcription")
        self.assertTrue(preserved.is_file())
        sidecar.write_text("#T changed mutable inbox text",encoding="utf-8")
        sidecar.unlink()
        self.assertEqual(preserved.read_text(encoding="utf-8"),"#T immutable sidecar")
        self.assertEqual(
            self.router.store.get_capture(result.capture_id)["extractions"][-1]["text"],
            "#T immutable sidecar",
        )

    def test_initial_sidecar_versions_converge_and_invalid_utf8_is_evidence(self):
        image=self.config.inbox_dir/"versions.png"
        image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
        sidecar=image.with_suffix(".txt"); sidecar.write_bytes(b"\xff")
        first=self.router.process_path(image)
        self.assertEqual(first.status,"needs_review")
        capture=self.router.store.get_capture(first.capture_id)
        failed=capture["extractions"][-1]
        first_path=self.config.data_dir/failed["metadata"]["preserved_relative_path"]
        self.assertTrue(first_path.is_file()); self.assertEqual(first_path.read_bytes(),b"\xff")
        duplicate=self.router.process_path(image)
        self.assertEqual(duplicate.status,"needs_review")
        self.assertEqual(len(list(first_path.parent.glob("*.txt"))),1)
        sidecar.write_text("#T corrected sidecar",encoding="utf-8")
        corrected=self.router.process_path(image)
        self.assertEqual(corrected.status,"routed")
        artifacts=list(first_path.parent.glob("*.txt"))
        self.assertEqual(len(artifacts),2)
        self.assertEqual({path.read_bytes() for path in artifacts},{b"\xff",b"#T corrected sidecar"})

    def test_initial_sidecar_mutation_during_preservation_fails_closed(self):
        image=self.config.inbox_dir/"mutating.png"; image.write_bytes(b"synthetic-image")
        image.with_suffix(".txt").write_text("#T unstable",encoding="utf-8")
        original=pipeline_module._atomic_preserved_copy; calls=0
        def mutate_on_sidecar(*args,**kwargs):
            nonlocal calls; calls+=1
            if calls==2: raise IngestionError("changed while it was being copied")
            return original(*args,**kwargs)
        with patch("note_router.operational.pipeline._atomic_preserved_copy",side_effect=mutate_on_sidecar):
            with self.assertRaisesRegex(IngestionError,"changed while it was being copied"):
                self.router.process_path(image)
        capture=self.router.store.recent_captures()[0]
        self.assertEqual(capture["status"],"failed")

    def test_retry_delivery_failure_replaces_old_ocr_error(self):
        image=self.config.inbox_dir/"retry-fail.png"
        image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
        with patch("note_router.operational.pipeline._tesseract",side_effect=OCRUnavailable("old OCR")):
            failed=self.router.process_path(image)
        transcription=self.root/"auto.txt"; transcription.write_text("#T automatic",encoding="utf-8")
        with patch("note_router.operational.pipeline._atomic_write",side_effect=StoreError("new delivery failure")):
            result=self.router.retry_capture(failed.capture_id,transcription)
        capture=self.router.store.get_capture(failed.capture_id)
        self.assertEqual(result.status,"partial")
        self.assertIn("new delivery failure",capture["error"]); self.assertNotIn("old OCR",capture["error"])

    def test_a_b_a_b_records_each_transition_but_repeated_active_is_idempotent(self):
        result=self.router.process_path(self.write("chronology.txt","General chronology")); oid=result.object_ids[0]
        for destination,key in (("planner_buckets","A"),("knowledge","B"),
                                ("planner_buckets","A"),("knowledge","B")):
            self.router.reroute_object(oid,destination,key,"accepted")
        self.router.reroute_object(oid,"knowledge","B","duplicate active request")
        with self.router.store.connection() as db:
            rows=db.execute("""SELECT prior_route_key,corrected_route_key FROM corrections
                WHERE object_id=? ORDER BY id""",(oid,)).fetchall()
        self.assertEqual(
            [(row["prior_route_key"],row["corrected_route_key"]) for row in rows],
            [("Inbox","A"),("A","B"),("B","A"),("A","B")],
        )
        learned=self.router.process_path(self.write("chronology-similar.txt","General chronology followup"))
        learned_route=self.router.store.latest_route_for_object(learned.object_ids[0])
        self.assertEqual((learned_route["destination"],learned_route["route_key"]),("knowledge","B"))

    def test_correction_insert_failure_rolls_back_activation_and_event(self):
        result=self.router.process_path(self.write("rollback.txt","General rollback")); oid=result.object_ids[0]
        before=self.router.store.latest_route_for_object(oid)
        def fail(stage):
            if stage=="after_correction_insert": raise StoreError("correction rollback")
        self.router.store._mutation_failure_hook=fail
        with self.assertRaisesRegex(StoreError,"correction rollback"):
            self.router.reroute_object(oid,"planner_buckets","Rollback")
        after=self.router.store.latest_route_for_object(oid)
        self.assertEqual(after["delivery_id"],before["delivery_id"])
        with self.router.store.connection() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM corrections WHERE object_id=?",(oid,)).fetchone()[0],0)

    def test_recovered_failure_with_remaining_review_clears_current_error(self):
        note=self.write("mixed-errors.txt","#T automatic\nGeneral manual review")
        with patch("note_router.operational.pipeline._atomic_write",side_effect=StoreError("temporary failure")):
            result=self.router.process_path(note)
        capture=self.router.store.get_capture(result.capture_id)
        self.assertEqual(capture["status"],"partial"); self.assertIn("temporary failure",capture["error"])
        self.router.recover_routes(result.capture_id)
        recovered=self.router.store.get_capture(result.capture_id)
        self.assertEqual(recovered["status"],"needs_review"); self.assertIsNone(recovered["error"])

    def test_current_error_tracks_only_active_failures_in_stable_order(self):
        result=self.router.process_path(self.write("many-failures.txt","#T first\n#T second"))
        routes=[self.router.store.latest_route_for_object(oid) for oid in result.object_ids]
        ordered=sorted(routes,key=lambda route:route["delivery_id"])
        with self.router.store.transaction() as db:
            for index,route in enumerate(routes):
                db.execute("UPDATE routes SET status='failed',error=? WHERE id=?",
                           (f"failure {index}\nwith details",route["id"]))
        self.router.store.reconcile_capture(result.capture_id,"2026-01-01T00:00:00Z")
        capture=self.router.store.get_capture(result.capture_id)
        self.assertEqual(capture["status"],"partial")
        self.assertLess(capture["error"].index(ordered[0]["delivery_id"]),
                        capture["error"].index(ordered[1]["delivery_id"]))
        with self.router.store.transaction() as db:
            db.execute("UPDATE routes SET status='delivered',error=NULL WHERE id=?",(ordered[0]["id"],))
        self.router.store.reconcile_capture(result.capture_id,"2026-01-01T00:00:01Z")
        capture=self.router.store.get_capture(result.capture_id)
        self.assertNotIn(ordered[0]["delivery_id"],capture["error"])
        self.assertIn(ordered[1]["delivery_id"],capture["error"])
        with self.router.store.transaction() as db:
            db.execute("UPDATE routes SET status='delivered',error=NULL WHERE id=?",(ordered[1]["id"],))
        self.router.store.reconcile_capture(result.capture_id,"2026-01-01T00:00:02Z")
        self.assertIsNone(self.router.store.get_capture(result.capture_id)["error"])

    def test_generation_and_atomic_write_failures_are_durable_and_recoverable(self):
        cases=[("#T planner","note_router.operational.pipeline.validate_planner_data"),
               ("#P prompt","note_router.operational.pipeline.OperationalRouter._prompt_bytes"),
               ("#K knowledge","note_router.operational.pipeline.OperationalRouter._knowledge_bytes"),
               ("#T write","note_router.operational.pipeline._atomic_write")]
        for index,(text,target) in enumerate(cases):
            with self.subTest(target=target):
                note=self.write(f"failure-{index}.txt",text)
                with patch(target,side_effect=StoreError(f"injected {index}")):
                    result=self.router.process_path(note)
                route=self.router.store.latest_route_for_object(result.object_ids[0])
                self.assertEqual(route["status"],"failed"); self.assertIn("injected",route["error"])
                self.assertEqual(self.router.store.get_capture(result.capture_id)["status"],"partial")
                recovered=self.router.recover_routes()
                self.assertTrue(any(item.get("status")=="delivered" for item in recovered))

    def test_artifact_conflict_is_failed_without_partial_overwrite(self):
        result=self.router.process_path(self.write("conflict.txt","#T conflict"))
        route=self.router.store.latest_route_for_object(result.object_ids[0]); artifact=Path(route["external_ref"])
        artifact.write_bytes(b"conflict")
        with self.router.store.transaction() as db:
            db.execute("UPDATE routes SET status='failed' WHERE id=?",(route["id"],))
        with self.assertRaises(StoreError): self.router.retry_route(route["id"])
        failed=self.router.store.get_route(route["id"])
        self.assertEqual(failed["status"],"failed"); self.assertEqual(artifact.read_bytes(),b"conflict")


if __name__ == "__main__": unittest.main()
