from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import hashlib
import unittest
import zipfile
import shutil
import sqlite3

from note_router.operational.backup import BackupError, create_backup, restore_backup, verify_backup
from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter
from note_router.operational.lock import ProcessLock, RuntimeAlreadyActive
from note_router.operational.cli import main


class BackupTests(unittest.TestCase):
    @staticmethod
    def rewrite_database(backup: Path, target: Path, root: Path, statements: list[str]) -> None:
        with zipfile.ZipFile(backup) as archive:
            files={name:archive.read(name) for name in archive.namelist() if name!="manifest.json"}
            manifest=json.loads(archive.read("manifest.json"))
        database=root/f"{target.stem}.db"; database.write_bytes(files["runtime/note_router.db"])
        db=sqlite3.connect(database)
        try:
            for statement in statements:
                db.execute(statement)
            db.commit()
        finally:
            db.close()
        files["runtime/note_router.db"]=database.read_bytes()
        entry=next(item for item in manifest["entries"] if item["path"]=="runtime/note_router.db")
        entry["bytes"]=len(files["runtime/note_router.db"])
        entry["sha256"]=hashlib.sha256(files["runtime/note_router.db"]).hexdigest()
        with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            for name,data in files.items(): archive.writestr(name,data)
            archive.writestr("manifest.json",json.dumps(manifest,sort_keys=True,indent=2)+"\n")

    def test_create_verify_restore_and_reject_corruption(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = OperationalConfig.from_paths(root / "data", root / "inbox", stable_seconds=0)
            router = OperationalRouter(config)
            note = config.inbox_dir / "note.txt"; note.write_text("#T Back up", encoding="utf-8")
            router.process_path(note)
            backup = root / "backup.hnr.zip"
            result = create_backup(config, backup)
            self.assertTrue(result["valid"])
            ghost=root/"unused-active-runtime"
            self.assertEqual(main(["--data-dir",str(ghost),"verify-backup",str(backup)]),0)
            self.assertFalse(ghost.exists())
            restored = root / "restored"
            restore_backup(backup, restored)
            self.assertTrue((restored / "note_router.db").is_file())
            self.assertTrue((restored / "originals").is_dir())
            capture_id = router.store.recent_captures()[0]["id"]
            original_runtime = config.data_dir
            shutil.rmtree(original_runtime)
            restored_router = OperationalRouter(OperationalConfig.from_paths(restored, root/"restored-inbox", stable_seconds=0))
            capture = restored_router.store.get_capture(capture_id)
            self.assertTrue(restored_router.store.integrity()["ok"])
            self.assertTrue(Path(capture["managed_path"]).is_file())
            self.assertIn(str(restored), capture["managed_path"])
            self.assertNotIn(str(original_runtime), capture["managed_path"])
            self.assertEqual(restored_router.store.get_object(capture["objects"][0]["id"])["routes"][-1]["status"], "delivered")
            with self.assertRaises(BackupError):
                restore_backup(backup, restored)

            corrupt = root / "corrupt.zip"
            with zipfile.ZipFile(backup) as source, zipfile.ZipFile(corrupt, "w") as target:
                for name in source.namelist():
                    data = source.read(name)
                    target.writestr(name, b"bad" if name.endswith("routing_rules.json") else data)
            with self.assertRaises(BackupError):
                verify_backup(corrupt)

    def test_restore_rebases_all_local_delivery_references_and_is_runtime_independent(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            router=OperationalRouter(config)
            note=config.inbox_dir/"destinations.txt"
            note.write_text("#T planner\n#P prompt\n#K knowledge",encoding="utf-8")
            result=router.process_path(note)
            original=config.data_dir
            archive=root/"all-destinations.zip"; create_backup(config,archive)
            restored=root/"restored"; restore_backup(archive,restored)
            shutil.rmtree(original)
            restored_router=OperationalRouter(OperationalConfig.from_paths(
                restored,root/"restored-inbox",stable_seconds=0
            ))
            capture=restored_router.store.get_capture(result.capture_id)
            objects=[restored_router.store.get_object(obj["id"]) for obj in capture["objects"]]
            routes=[route for obj in objects for route in obj["routes"] if route["status"]=="delivered"]
            self.assertEqual({route["destination"] for route in routes},
                             {"planner_buckets","prompt_vault","knowledge"})
            for route in routes:
                artifact=Path(route["external_ref"])
                self.assertTrue(artifact.is_relative_to(restored/"outbox"))
                self.assertTrue(artifact.is_file())
                self.assertEqual(hashlib.sha256(artifact.read_bytes()).hexdigest(),route["artifact_sha256"])
                self.assertNotIn(str(original),route["external_ref"])
                restored_router.retry_route(int(route["id"]))
            self.assertEqual(restored_router.delivery_inconsistencies(),[])
            planner=restored_router.planner_export_bytes()
            self.assertIn(b'"version": 2',planner)

    def test_initial_sidecar_artifact_and_metadata_survive_restore(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            router=OperationalRouter(config)
            image=config.inbox_dir/"sidecar.png"
            image.write_bytes((Path(__file__).resolve().parents[1]/"samples"/"ocr_sample.png").read_bytes())
            image.with_suffix(".txt").write_text("#T backed-up sidecar",encoding="utf-8")
            result=router.process_path(image)
            archive=root/"sidecar.zip"; create_backup(config,archive)
            restored=root/"restored-sidecar"; restore_backup(archive,restored)
            restored_router=OperationalRouter(OperationalConfig.from_paths(
                restored,root/"restored-sidecar-inbox",stable_seconds=0
            ))
            extraction=restored_router.store.get_capture(result.capture_id)["extractions"][-1]
            preserved=restored/extraction["metadata"]["preserved_relative_path"]
            self.assertTrue(preserved.is_file())
            self.assertEqual(preserved.read_text(encoding="utf-8"),"#T backed-up sidecar")

    def test_rejects_traversal_member(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "unsafe.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("../escape", b"x")
                archive.writestr("manifest.json", json.dumps({"schema_version":1,"encrypted":False,"entries":[]}))
            with self.assertRaises(BackupError):
                verify_backup(path)

    def test_backup_requires_consistent_runtime_lock(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            OperationalRouter(config)
            with ProcessLock(config.lock_path):
                with self.assertRaises(RuntimeAlreadyActive): create_backup(config,root/"locked.zip")

    def test_corpus_template_command_does_not_initialize_runtime(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); data=root/"must-not-exist"
            self.assertEqual(main(["--data-dir",str(data),"corpus-template",str(root/"manifest.json")]),0)
            self.assertFalse(data.exists())

    def test_backup_failure_never_publishes_partial_archive(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            OperationalRouter(config)
            target=root/"atomic.zip"
            def fail(stage):
                if stage == "before_verify":
                    raise BackupError("injected")
            with self.assertRaisesRegex(BackupError, "injected"):
                create_backup(config, target, failure_hook=fail)
            self.assertFalse(target.exists())

    def test_backup_rejects_destination_inside_runtime(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            OperationalRouter(config)
            with self.assertRaisesRegex(BackupError, "outside"):
                create_backup(config, config.data_dir/"unsafe.zip")

    def test_backup_rejects_schema_drift_and_publication_race(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            OperationalRouter(config)
            db=sqlite3.connect(config.database_path); db.execute("DROP INDEX idx_routes_status"); db.commit(); db.close()
            with self.assertRaisesRegex(BackupError,"schema validation"):
                create_backup(config,root/"drift.zip")
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            OperationalRouter(config); target=root/"race.zip"
            def race(stage):
                if stage=="before_verify": target.write_bytes(b"competitor")
            with self.assertRaisesRegex(BackupError,"appeared"):
                create_backup(config,target,failure_hook=race)
            self.assertEqual(target.read_bytes(),b"competitor")

    def test_backup_manifest_requires_false_encryption_strict_entries_and_known_roots(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            cases=[
                {"schema_version":1,"encrypted":True,"entries":[]},
                {"schema_version":1,"encrypted":False,"entries":[{"path":"runtime/other/x","sha256":"0"*64,"bytes":0}]},
                {"schema_version":1,"encrypted":False,"entries":[{"path":"runtime/originals/x","sha256":"bad","bytes":0}]},
            ]
            for index,manifest in enumerate(cases):
                path=root/f"bad-{index}.zip"
                with zipfile.ZipFile(path,"w") as archive:
                    for entry in manifest["entries"]: archive.writestr(entry["path"],b"")
                    archive.writestr("manifest.json",json.dumps(manifest))
                with self.assertRaises(BackupError): verify_backup(path)

    def test_verify_backup_rejects_exact_schema_drift_without_migrating(self) -> None:
        with TemporaryDirectory() as temporary:
            root=Path(temporary); config=OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0)
            router=OperationalRouter(config)
            note=config.inbox_dir/"note.txt"; note.write_text("#T schema",encoding="utf-8")
            router.process_path(note)
            backup=root/"valid.zip"; create_backup(config,backup)
            self.assertTrue(verify_backup(backup)["valid"])
            cases={
                "missing-index":["DROP INDEX idx_routes_one_active"],
                "wrong-version":["UPDATE metadata SET value='2' WHERE key='schema_version'"],
                "malformed-version":["UPDATE metadata SET value='bad' WHERE key='schema_version'"],
                "missing-column":["DROP INDEX idx_routes_one_active","ALTER TABLE routes DROP COLUMN is_active"],
                "wrong-foreign-key":[
                    "PRAGMA writable_schema=ON",
                    "UPDATE sqlite_master SET sql=replace(sql,'REFERENCES captures(id) ON DELETE CASCADE','REFERENCES captures(id) ON DELETE SET NULL') WHERE name='note_objects'",
                    "PRAGMA writable_schema=OFF",
                    "PRAGMA schema_version=99",
                ],
                "multiple-active":[
                    "DROP INDEX idx_routes_one_active",
                    "INSERT INTO routes(object_id,delivery_id,destination,route_key,confidence,reason,status,is_active,attempt_count,created_at,updated_at) SELECT object_id,'duplicate-active',destination,route_key,confidence,reason,'proposed',1,0,created_at,updated_at FROM routes LIMIT 1",
                ],
            }
            for name,statements in cases.items():
                with self.subTest(name=name):
                    changed=root/f"{name}.zip"
                    self.rewrite_database(backup,changed,root,statements)
                    before=changed.read_bytes()
                    with self.assertRaisesRegex(BackupError,"exact schema"):
                        verify_backup(changed)
                    self.assertEqual(changed.read_bytes(),before)
