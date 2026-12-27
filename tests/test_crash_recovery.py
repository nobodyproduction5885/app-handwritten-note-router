from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import hashlib
import json
import os
import sqlite3
import unittest

from note_router.operational.backup import create_backup, restore_backup
from note_router.operational.config import OperationalConfig
from note_router.operational.memory import suggest
from note_router.operational.models import NoteObject
from note_router.operational.pipeline import (
    IngestionError, OCRUnavailable, OperationalRouter, _read_text_verified, utc_now,
)


class CrashRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary=TemporaryDirectory()
        self.root=Path(self.temporary.name)
        self.config=OperationalConfig.from_paths(
            self.root/"data",self.root/"inbox",stable_seconds=0,max_file_bytes=1024*1024
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def write(self,name: str,text: str) -> Path:
        path=self.root/name; path.write_text(text,encoding="utf-8"); return path

    def routes(self,router: OperationalRouter,capture_id: str) -> list[dict]:
        capture=router.store.get_capture(capture_id)
        return [router.store.latest_route_for_object(obj["id"]) for obj in capture["objects"]]

    def interrupted(self,stage: str,text: str="#T first\n#T second") -> tuple[str,OperationalRouter]:
        def failpoint(value: str) -> None:
            if value==stage:
                raise RuntimeError(stage)
        router=OperationalRouter(self.config,failure_hook=failpoint)
        path=self.write(f"{stage}.txt",text)
        with self.assertRaisesRegex(RuntimeError,stage):
            router.process_path(path)
        capture_id="cap_"+hashlib.sha256(path.read_bytes()).hexdigest()[:24]
        return capture_id,router

    def test_restart_recovers_before_first_and_after_first_delivery(self) -> None:
        for stage in ("before_first_delivery","after_first_delivery"):
            with self.subTest(stage=stage):
                capture_id,_=self.interrupted(stage)
                restarted=OperationalRouter(self.config)
                recovered=restarted.recover_routes()
                self.assertTrue(recovered)
                self.assertEqual([route["status"] for route in self.routes(restarted,capture_id)],
                                 ["delivered","delivered"])
                capture=restarted.store.get_capture(capture_id)
                self.assertEqual(capture["status"],"routed")
                self.assertIsNone(capture["error"])
            self.temporary.cleanup()
            self.setUp()

    def test_duplicate_ingestion_recovers_automatic_work_but_not_review_proposals(self) -> None:
        capture_id,_=self.interrupted("before_first_delivery")
        restarted=OperationalRouter(self.config)
        duplicate=restarted.process_path(self.root/"before_first_delivery.txt")
        self.assertTrue(duplicate.duplicate)
        self.assertEqual(duplicate.status,"routed")
        self.assertEqual([route["status"] for route in self.routes(restarted,capture_id)],
                         ["delivered","delivered"])

        review=self.write("review.txt","general review reference")
        result=restarted.process_path(review)
        route=self.routes(restarted,result.capture_id)[0]
        self.assertEqual(route["status"],"proposed")
        self.assertEqual(restarted.recover_routes(result.capture_id),[])
        self.assertEqual(self.routes(restarted,result.capture_id)[0]["status"],"proposed")

    def test_restart_after_all_writes_repairs_final_capture_state(self) -> None:
        capture_id,_=self.interrupted("before_final_capture_reconciliation")
        restarted=OperationalRouter(self.config)
        self.assertEqual(restarted.store.get_capture(capture_id)["status"],"failed")
        restarted.recover_routes()
        capture=restarted.store.get_capture(capture_id)
        self.assertEqual(capture["status"],"routed")
        self.assertIsNone(capture["error"])

    def test_recover_mixed_delivered_failed_and_unattempted_routes(self) -> None:
        capture_id,_=self.interrupted("after_first_delivery","#T one\n#T two\n#T three")
        router=OperationalRouter(self.config)
        routes=self.routes(router,capture_id)
        with router.store.transaction() as db:
            db.execute("UPDATE routes SET status='failed',error='interrupted' WHERE id=?",(routes[1]["id"],))
            db.execute("UPDATE note_objects SET status='needs_review' WHERE id=?",(routes[1]["object_id"],))
        restarted=OperationalRouter(self.config)
        restarted.recover_routes()
        self.assertEqual([route["status"] for route in self.routes(restarted,capture_id)],
                         ["delivered","delivered","delivered"])
        self.assertEqual(restarted.store.get_capture(capture_id)["status"],"routed")

    def initial_route(self) -> tuple[OperationalRouter,str,int,Path]:
        router=OperationalRouter(self.config)
        result=router.process_path(self.write("route.txt","#T route artifact"))
        route=self.routes(router,result.capture_id)[0]
        return router,result.object_ids[0],int(route["id"]),Path(route["external_ref"])

    def test_a_b_a_verifies_valid_artifact_and_recreates_missing_artifact(self) -> None:
        router,object_id,route_id,path=self.initial_route()
        first=router.store.get_route(route_id); original=path.read_bytes()
        router.reroute_object(object_id,"planner_buckets","B")
        router.reroute_object(object_id,"planner_buckets","Inbox")
        valid=router.store.get_route(route_id)
        self.assertEqual(valid["status"],"delivered")
        self.assertEqual(valid["attempt_count"],first["attempt_count"]+1)
        self.assertEqual(path.read_bytes(),original)
        router.reroute_object(object_id,"planner_buckets","B")
        path.unlink()
        router.reroute_object(object_id,"planner_buckets","Inbox")
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual(router.store.get_route(route_id)["status"],"delivered")

    def test_a_b_a_conflict_fails_without_overwrite_and_repeat_is_idempotent(self) -> None:
        router,object_id,route_id,path=self.initial_route()
        router.reroute_object(object_id,"planner_buckets","B")
        path.write_bytes(b"conflicting historical artifact")
        with self.assertRaisesRegex(Exception,"conflicts"):
            router.reroute_object(object_id,"planner_buckets","Inbox")
        self.assertEqual(path.read_bytes(),b"conflicting historical artifact")
        self.assertEqual(router.store.get_route(route_id)["status"],"failed")
        path.unlink()
        router.retry_route(route_id)
        attempts=router.store.get_route(route_id)["attempt_count"]
        router.reroute_object(object_id,"planner_buckets","Inbox")
        self.assertEqual(router.store.get_route(route_id)["attempt_count"],attempts)

    def test_reactivation_recovers_previously_failed_proposed_and_interrupted_attempts(self) -> None:
        for prior in ("failed","proposed"):
            with self.subTest(prior=prior):
                router,object_id,route_id,_=self.initial_route()
                router.reroute_object(object_id,"planner_buckets","B")
                with router.store.transaction() as db:
                    db.execute("UPDATE routes SET status=? WHERE id=?",(prior,route_id))
                router.reroute_object(object_id,"planner_buckets","Inbox")
                self.assertEqual(router.store.get_route(route_id)["status"],"delivered")
            self.temporary.cleanup(); self.setUp()

        router,object_id,route_id,_=self.initial_route()
        router.reroute_object(object_id,"planner_buckets","B")
        def failpoint(stage: str) -> None:
            if stage=="before_finish_delivered": raise RuntimeError("persist delivered")
        interrupted=OperationalRouter(self.config,failure_hook=failpoint)
        with self.assertRaisesRegex(RuntimeError,"persist delivered"):
            interrupted.reroute_object(object_id,"planner_buckets","Inbox")
        restarted=OperationalRouter(self.config); restarted.recover_routes()
        self.assertEqual(restarted.store.get_route(route_id)["status"],"delivered")

    def test_delivery_persistence_failures_and_database_artifact_reconciliation(self) -> None:
        for failing in (
            {"before_finish_delivered"},
            {"before_finish_delivered","before_finish_failed"},
            {"before_capture_reconciliation"},
        ):
            with self.subTest(failing=failing):
                def failpoint(stage: str) -> None:
                    if stage in failing: raise RuntimeError(stage)
                router=OperationalRouter(self.config,failure_hook=failpoint)
                result=router.process_path(self.write("persist.txt","#T persist boundary"))
                route=self.routes(router,result.capture_id)[0]
                self.assertIn(route["status"],{"failed","pending"})
                restarted=OperationalRouter(self.config); restarted.recover_routes()
                route=self.routes(restarted,result.capture_id)[0]
                self.assertEqual(route["status"],"delivered")
                self.assertEqual(restarted.store.get_capture(result.capture_id)["status"],"routed")
            self.temporary.cleanup(); self.setUp()

        router,_,route_id,path=self.initial_route()
        original=path.read_bytes(); before=router.store.get_route(route_id)["attempt_count"]
        path.unlink(); self.assertEqual(router.delivery_inconsistencies()[0]["issue"],"artifact_missing")
        router.recover_routes(); self.assertEqual(path.read_bytes(),original)
        self.assertEqual(router.store.get_route(route_id)["attempt_count"],before+1)
        with router.store.transaction() as db:
            db.execute("UPDATE routes SET artifact_sha256=NULL WHERE id=?",(route_id,))
        self.assertEqual(router.delivery_inconsistencies()[0]["issue"],"checksum_missing")
        router.recover_routes(); self.assertTrue(router.store.get_route(route_id)["artifact_sha256"])
        with router.store.transaction() as db:
            db.execute("UPDATE routes SET artifact_sha256='bad' WHERE id=?",(route_id,))
        self.assertEqual(router.delivery_inconsistencies()[0]["issue"],"checksum_conflict")
        router.recover_routes(); self.assertEqual(router.delivery_inconsistencies(),[])

    def failed_image(self) -> tuple[OperationalRouter,str]:
        router=OperationalRouter(self.config)
        image=self.root/"note.png"
        image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
        with mock.patch("note_router.operational.pipeline._tesseract",side_effect=OCRUnavailable("no OCR")):
            result=router.process_path(image)
        return router,result.capture_id

    def test_versioned_transcriptions_converge_and_preserve_failed_attempts(self) -> None:
        router,capture_id=self.failed_image()
        invalid=self.root/"attempt-one.txt"; invalid.write_bytes(b"\xff")
        first=router.retry_capture(capture_id,invalid)
        self.assertEqual(first.status,"needs_review")
        router.retry_capture(capture_id,invalid)
        whitespace=self.write("attempt-two.txt","  \n")
        router.retry_capture(capture_id,whitespace)
        valid=self.write("attempt-three.txt","#T corrected transcription")
        final=router.retry_capture(capture_id,valid)
        self.assertEqual(final.status,"routed")
        preserved=self.config.data_dir/"transcriptions"/capture_id
        self.assertEqual(len(list(preserved.glob("*.txt"))),3)
        capture=router.store.get_capture(capture_id)
        attempts=[item for item in capture["extractions"] if item["engine"].startswith("operator-transcription")]
        self.assertEqual(len(attempts),4)
        self.assertEqual(attempts[0]["text"],"")
        self.assertEqual(attempts[-1]["metadata"]["provider"],"operator-transcription")
        metadata=attempts[-1]["metadata"]
        self.assertEqual(metadata["content_identity"],f"sha256:{metadata['transcription_sha256']}")
        self.assertNotIn("#T corrected transcription",json.dumps(metadata))

    def test_plain_text_retry_uses_transcription_and_source_change_fails_closed(self) -> None:
        router=OperationalRouter(self.config)
        result=router.process_path(self.write("blank.txt","  \n"))
        replacement=self.write("replacement.txt","#T replacement text")
        retried=router.retry_capture(result.capture_id,replacement)
        self.assertEqual(retried.status,"routed")
        capture=router.store.get_capture(result.capture_id)
        self.assertEqual(capture["extractions"][-1]["engine"],"operator-transcription")

        router,capture_id=self.failed_image()
        changed=self.write("changing.txt","first")
        with mock.patch("note_router.operational.pipeline._atomic_preserved_copy",
                        side_effect=IngestionError("changed while it was being copied")):
            with self.assertRaisesRegex(IngestionError,"changed"):
                router.retry_capture(capture_id,changed)

        real=changed.stat(); after=mock.Mock(st_size=real.st_size,st_mtime_ns=real.st_mtime_ns+1)
        with mock.patch.object(Path,"stat",side_effect=[real,after]):
            with self.assertRaisesRegex(IngestionError,"changed while it was being read"):
                _read_text_verified(changed,1024)

    def test_backup_restore_preserves_multiple_transcription_attempts(self) -> None:
        router,capture_id=self.failed_image()
        for name,data in (("one.txt",b"\xff"),("two.txt",b"  \n")):
            path=self.root/name; path.write_bytes(data); router.retry_capture(capture_id,path)
        archive=self.root/"transcriptions.zip"; create_backup(self.config,archive)
        restored=self.root/"restored"; restore_backup(archive,restored)
        files=list((restored/"transcriptions"/capture_id).glob("*.txt"))
        self.assertEqual(len(files),2)

    def test_latest_correction_wins_equal_similarity_but_relevance_wins_first(self) -> None:
        obj=NoteObject("new","capture","task","alpha beta","alpha beta",0.9,{})
        examples=[
            {"correction_id":1,"kind":"task","title":"alpha beta","content":"alpha beta",
             "corrected_destination":"knowledge","corrected_route_key":"Old"},
            {"correction_id":2,"kind":"task","title":"alpha beta","content":"alpha beta",
             "corrected_destination":"planner_buckets","corrected_route_key":"New"},
        ]
        choices=[suggest(obj,examples,0.9) for _ in range(5)]
        self.assertTrue(all(choice.route_key=="New" for choice in choices))
        examples.append({"correction_id":3,"kind":"task","title":"unrelated words","content":"other",
                         "corrected_destination":"knowledge","corrected_route_key":"Recent weak"})
        self.assertEqual(suggest(obj,examples,0.9).route_key,"New")

    def test_a_b_a_latest_correction_guides_similar_note_and_explicit_tag_still_wins(self) -> None:
        router=OperationalRouter(self.config)
        first=router.process_path(self.write("memory.txt","task: alpha beta project"))
        object_id=first.object_ids[0]
        router.reroute_object(object_id,"knowledge","A")
        router.reroute_object(object_id,"planner_buckets","B")
        router.reroute_object(object_id,"knowledge","A")
        similar=router.process_path(self.write("similar.txt","task: alpha beta project followup"))
        learned=router.store.latest_route_for_object(similar.object_ids[0])
        self.assertEqual((learned["destination"],learned["route_key"]),("knowledge","A"))
        self.assertIn("correction memory example=",learned["reason"])
        tagged=router.process_path(self.write("tagged.txt","#T alpha beta project followup"))
        explicit=router.store.latest_route_for_object(tagged.object_ids[0])
        self.assertEqual((explicit["destination"],explicit["route_key"]),("planner_buckets","Inbox"))
        self.assertIn("explicit handwritten tag",explicit["reason"])

    def test_completed_watcher_cache_skips_many_scans_and_resets_on_change(self) -> None:
        router=OperationalRouter(self.config)
        path=self.config.inbox_dir/"watched.txt"; path.write_text("#T watched",encoding="utf-8")
        with mock.patch.object(router,"process_path",wraps=router.process_path) as process:
            for _ in range(20): router.scan_once()
            self.assertEqual(process.call_count,1)
            path.write_text("#T watched changed",encoding="utf-8")
            router.scan_once(); router.scan_once()
            self.assertEqual(process.call_count,2)
        restarted=OperationalRouter(self.config)
        with mock.patch.object(restarted,"process_path",wraps=restarted.process_path) as process:
            restarted.scan_once(); restarted.scan_once()
            for _ in range(10): restarted.scan_once()
            self.assertEqual(process.call_count,1)

    @unittest.skipUnless(os.name=="nt","Windows exclusive-open readiness probe")
    def test_windows_open_writer_delays_ingestion_until_final_close(self) -> None:
        import ctypes
        from ctypes import wintypes
        router=OperationalRouter(self.config)
        path=self.config.inbox_dir/"open-writer.txt"; path.write_bytes(b"")
        create=ctypes.windll.kernel32.CreateFileW
        create.restype=wintypes.HANDLE
        handle=create(str(path),0x40000000,0,None,3,0x80,None)
        self.assertNotEqual(handle,wintypes.HANDLE(-1).value)
        def write_bytes(data: bytes) -> None:
            written=wintypes.DWORD()
            self.assertTrue(ctypes.windll.kernel32.WriteFile(handle,data,len(data),ctypes.byref(written),None))
        try:
            write_bytes(b"#T paused")
            router.scan_once(); router.scan_once(); router.scan_once()
            self.assertEqual(router.store.recent_captures(),[])
            write_bytes(b" complete")
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
        router.scan_once(); router.scan_once()
        self.assertEqual(len(router.store.recent_captures()),1)


if __name__ == "__main__":
    unittest.main()
