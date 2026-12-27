from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import shutil
import sqlite3
import unittest
import zipfile
from unittest.mock import patch

from note_router.operational.backup import BackupError, create_backup, restore_backup, verify_backup
from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter
from note_router.operational.store import OperationalStore


# Frozen from the released v0.2 schema-v3 contract.  This intentionally does not import
# SCHEMA_STATEMENTS, so the compatibility test cannot drift with the migration implementation.
V3_SCHEMA_STATEMENTS = tuple(statement.strip() for statement in (
    "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS captures (id TEXT PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE,
    source_path TEXT NOT NULL, managed_path TEXT NOT NULL, processed_path TEXT, processed_sha256 TEXT,
    media_type TEXT NOT NULL, status TEXT NOT NULL, error TEXT, captured_at TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS extractions (id INTEGER PRIMARY KEY AUTOINCREMENT,
    capture_id TEXT NOT NULL REFERENCES captures(id) ON DELETE CASCADE, text TEXT NOT NULL,
    engine TEXT NOT NULL, confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
    metadata_json TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS note_objects (id TEXT PRIMARY KEY,
    capture_id TEXT NOT NULL REFERENCES captures(id) ON DELETE CASCADE, kind TEXT NOT NULL,
    title TEXT NOT NULL, content TEXT NOT NULL, confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
    payload_json TEXT NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS routes (id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id TEXT NOT NULL REFERENCES note_objects(id) ON DELETE CASCADE, delivery_id TEXT NOT NULL UNIQUE,
    destination TEXT NOT NULL, route_key TEXT NOT NULL, confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
    reason TEXT NOT NULL, status TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0,1)),
    external_ref TEXT, artifact_sha256 TEXT, error TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count >= 0), last_attempt_at TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS corrections (id INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id TEXT NOT NULL REFERENCES note_objects(id) ON DELETE CASCADE, prior_destination TEXT,
    prior_route_key TEXT, corrected_destination TEXT NOT NULL, corrected_route_key TEXT NOT NULL,
    note TEXT, created_at TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS idx_captures_status ON captures(status, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_objects_capture ON note_objects(capture_id)",
    "CREATE INDEX IF NOT EXISTS idx_objects_status ON note_objects(status, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_routes_status ON routes(status, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_routes_object ON routes(object_id, id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_routes_one_active ON routes(object_id) WHERE is_active = 1",
))

APPLICATION_TABLES = ("captures", "extractions", "note_objects", "routes", "corrections")


class BackupV02CompatibilityTests(unittest.TestCase):
    @staticmethod
    def _snapshot_database(source: Path, destination: Path) -> Path:
        source_db = sqlite3.connect(source)
        destination_db = sqlite3.connect(destination)
        try:
            source_db.backup(destination_db)
        finally:
            destination_db.close()
            source_db.close()
        return destination

    @staticmethod
    def _create_schema_v3_database(source: Path, destination: Path) -> Path:
        legacy = sqlite3.connect(destination)
        current = sqlite3.connect(source)
        try:
            legacy.execute("PRAGMA foreign_keys=ON")
            for statement in V3_SCHEMA_STATEMENTS:
                legacy.execute(statement)
            legacy.execute("INSERT INTO metadata(key,value) VALUES('schema_version','3')")
            legacy.execute("INSERT INTO metadata(key,value) VALUES('compatibility_marker','preserve-me')")
            for table in APPLICATION_TABLES:
                columns = [row[1] for row in legacy.execute(f"PRAGMA table_info({table})")]
                names = ",".join(columns)
                placeholders = ",".join("?" for _ in columns)
                rows = current.execute(f"SELECT {names} FROM {table} ORDER BY rowid").fetchall()
                legacy.executemany(
                    f"INSERT INTO {table}({names}) VALUES({placeholders})", rows
                )
            legacy.commit()
        finally:
            current.close()
            legacy.close()
        return destination

    @staticmethod
    def _write_archive(
        target: Path,
        database: Path,
        config: OperationalConfig,
        *,
        profile_members: set[str] | None = None,
        extra_files: dict[str, bytes] | None = None,
    ) -> Path:
        profile_members = profile_members or set()
        files: dict[str, bytes] = {
            "runtime/note_router.db": database.read_bytes(),
            "runtime/routing_rules.json": config.rules_path.read_bytes(),
        }
        profiles = {
            "runtime/destination_profiles.json": config.destination_profiles_path,
            "runtime/provider_profiles.json": config.provider_profiles_path,
        }
        for name in profile_members:
            files[name] = profiles[name].read_bytes()
        files.update(extra_files or {})
        roots = (
            (config.originals_dir, "runtime/originals"),
            (config.processed_dir, "runtime/processed"),
            (config.outbox_dir, "runtime/outbox"),
            (config.data_dir / "transcriptions", "runtime/transcriptions"),
        )
        for directory, prefix in roots:
            if not directory.exists():
                continue
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    files[f"{prefix}/{path.relative_to(directory).as_posix()}"] = path.read_bytes()
        entries = [
            {"path": name, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
            for name, data in sorted(files.items())
        ]
        manifest = {"schema_version": 1, "encrypted": False, "entries": entries}
        with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in sorted(files.items()):
                archive.writestr(name, data)
            archive.writestr(
                "manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n"
            )
        return target

    @staticmethod
    def _populated_runtime(root: Path) -> tuple[OperationalConfig, OperationalRouter, dict, dict]:
        config = OperationalConfig.from_paths(root / "active", root / "inbox", stable_seconds=0)
        router = OperationalRouter(config)
        source = config.inbox_dir / "synthetic-legacy.txt"
        source.write_text("#T Preserve the synthetic legacy row", encoding="utf-8")
        processed = router.process_path(source)
        capture = router.store.get_capture(processed.capture_id)
        assert capture is not None
        obj = router.store.get_object(processed.object_ids[0])
        assert obj is not None
        route = router.store.latest_route_for_object(obj["id"])
        assert route is not None
        router.store.insert_correction({
            "object_id": obj["id"],
            "prior_destination": route["destination"],
            "prior_route_key": route["route_key"],
            "corrected_destination": route["destination"],
            "corrected_route_key": route["route_key"],
            "note": "synthetic compatibility evidence",
            "created_at": "2026-08-12T00:00:00Z",
        })
        return config, router, capture, route

    def test_v02_archive_verifies_migrates_and_preserves_rows_and_outbox_reference(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _router, capture, route = self._populated_runtime(root)
            v3_database = self._create_schema_v3_database(
                config.database_path, root / "schema-v3.db"
            )
            archive = self._write_archive(root / "v02.hnr.zip", v3_database, config)
            original_archive = archive.read_bytes()

            verified = verify_backup(archive)
            self.assertTrue(verified["valid"])
            self.assertEqual(verified["database_schema_version"], 3)
            self.assertEqual(verified["archive_generation"], "v0.2")
            with zipfile.ZipFile(archive) as source:
                self.assertNotIn("runtime/destination_profiles.json", source.namelist())
                self.assertNotIn("runtime/provider_profiles.json", source.namelist())

            restored = root / "restored"
            result = restore_backup(archive, restored)
            self.assertTrue(result["verified"])
            self.assertTrue(result["migrated"])
            self.assertEqual(result["source_database_schema_version"], 3)
            self.assertEqual(archive.read_bytes(), original_archive)
            self.assertEqual(
                (restored / "destination_profiles.json").read_bytes(),
                config.destination_profiles_path.read_bytes(),
            )
            self.assertEqual(
                (restored / "provider_profiles.json").read_bytes(),
                config.provider_profiles_path.read_bytes(),
            )
            self.assertEqual(OperationalStore.validate_existing(restored / "note_router.db")["schema_version"], 4)

            restored_router = OperationalRouter(
                OperationalConfig.from_paths(restored, root / "restored-inbox", stable_seconds=0)
            )
            restored_capture = restored_router.store.get_capture(capture["id"])
            self.assertIsNotNone(restored_capture)
            assert restored_capture is not None
            self.assertEqual(restored_capture["extractions"][0]["text"], capture["extractions"][0]["text"])
            restored_object = restored_router.store.get_object(capture["objects"][0]["id"])
            self.assertIsNotNone(restored_object)
            assert restored_object is not None
            restored_route = restored_router.store.latest_route_for_object(restored_object["id"])
            self.assertIsNotNone(restored_route)
            assert restored_route is not None
            self.assertEqual(restored_route["delivery_id"], route["delivery_id"])
            self.assertEqual(restored_route["destination"], route["destination"])
            restored_artifact = Path(restored_route["external_ref"])
            self.assertTrue(restored_artifact.is_relative_to(restored / "outbox"))
            self.assertTrue(restored_artifact.is_file())
            self.assertEqual(
                hashlib.sha256(restored_artifact.read_bytes()).hexdigest(),
                restored_route["artifact_sha256"],
            )
            db = sqlite3.connect(restored / "note_router.db")
            try:
                counts = {
                    table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    for table in APPLICATION_TABLES
                }
                correction = db.execute(
                    "SELECT note FROM corrections WHERE object_id=?", (restored_object["id"],)
                ).fetchone()
                marker = db.execute(
                    "SELECT value FROM metadata WHERE key='compatibility_marker'"
                ).fetchone()
            finally:
                db.close()
            self.assertEqual(counts, {
                "captures": 1, "extractions": 1, "note_objects": 1, "routes": 1,
                "corrections": 1,
            })
            self.assertEqual(correction[0], "synthetic compatibility evidence")
            self.assertEqual(marker[0], "preserve-me")

    def test_current_archive_remains_exact_v4_and_restores_unchanged_profiles(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _router, _capture, _route = self._populated_runtime(root)
            archive = root / "v03.hnr.zip"
            create_backup(config, archive)
            original_archive = archive.read_bytes()

            verified = verify_backup(archive)
            self.assertEqual(verified["database_schema_version"], 4)
            self.assertEqual(verified["archive_generation"], "v0.3")
            restored = root / "restored-v03"
            result = restore_backup(archive, restored)
            self.assertFalse(result["migrated"])
            self.assertEqual(result["source_database_schema_version"], 4)
            self.assertEqual(archive.read_bytes(), original_archive)
            self.assertEqual(
                (restored / "destination_profiles.json").read_bytes(),
                config.destination_profiles_path.read_bytes(),
            )
            self.assertEqual(
                (restored / "provider_profiles.json").read_bytes(),
                config.provider_profiles_path.read_bytes(),
            )

    def test_mixed_or_malformed_legacy_archives_fail_as_backup_error(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _router, _capture, _route = self._populated_runtime(root)
            v3_database = self._create_schema_v3_database(
                config.database_path, root / "schema-v3.db"
            )
            v4_snapshot = self._snapshot_database(config.database_path, root / "schema-v4.db")
            malformed_v3 = root / "malformed-v3.db"
            shutil.copyfile(v3_database, malformed_v3)
            db = sqlite3.connect(malformed_v3)
            try:
                db.execute("DROP INDEX idx_routes_status")
                db.commit()
            finally:
                db.close()

            cases = (
                (
                    "partial-profile-members",
                    v3_database,
                    {"runtime/destination_profiles.json"},
                    "mixes v0.2 and v0.3",
                ),
                (
                    "v3-with-v03-profiles",
                    v3_database,
                    {
                        "runtime/destination_profiles.json",
                        "runtime/provider_profiles.json",
                    },
                    "exact schema validation",
                ),
                ("v4-without-profiles", v4_snapshot, set(), "exact schema validation"),
                ("malformed-v3", malformed_v3, set(), "exact schema validation"),
            )
            for name, database, profiles, message in cases:
                with self.subTest(name=name):
                    archive = self._write_archive(
                        root / f"{name}.zip", database, config, profile_members=profiles
                    )
                    before = archive.read_bytes()
                    with self.assertRaisesRegex(BackupError, message):
                        verify_backup(archive)
                    self.assertEqual(archive.read_bytes(), before)

            malformed_manifest = root / "malformed-manifest.zip"
            with zipfile.ZipFile(malformed_manifest, "x") as archive:
                archive.writestr("manifest.json", "null")
            with self.assertRaises(BackupError):
                verify_backup(malformed_manifest)

    def test_windows_drive_unc_and_device_archive_names_fail_before_restore(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _router, _capture, _route = self._populated_runtime(root)
            v3_database = self._create_schema_v3_database(
                config.database_path, root / "schema-v3.db"
            )
            unsafe_names = (
                "runtime/originals/C:drive-relative.txt",
                "runtime/originals/\\\\server\\share\\note.txt",
                "runtime/originals/\\\\?\\C:\\device-path.txt",
                "runtime/originals/NUL.txt",
                "runtime/originals//server/share/note.txt",
            )
            for index, unsafe_name in enumerate(unsafe_names):
                with self.subTest(name=unsafe_name):
                    archive = self._write_archive(
                        root / f"unsafe-name-{index}.zip",
                        v3_database,
                        config,
                        extra_files={unsafe_name: b"synthetic unsafe member"},
                    )
                    before = archive.read_bytes()
                    with self.assertRaisesRegex(BackupError, "unsafe paths"):
                        verify_backup(archive)
                    self.assertEqual(archive.read_bytes(), before)
                    self.assertFalse((root / f"restore-{index}").exists())

    def test_restore_rechecks_staging_containment_before_each_write(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _router, _capture, _route = self._populated_runtime(root)
            v3_database = self._create_schema_v3_database(
                config.database_path, root / "schema-v3.db"
            )
            archive = self._write_archive(
                root / "traversal.zip",
                v3_database,
                config,
                extra_files={
                    "runtime/originals/../../escaped-from-staging.txt": b"must not publish"
                },
            )
            destination = root / "restore"
            escaped = root / "escaped-from-staging.txt"

            # Bypass the first-line name validator to prove extraction independently enforces
            # containment immediately before every directory creation and file write.
            with patch("note_router.operational.backup._safe_name", return_value=True):
                with self.assertRaisesRegex(BackupError, "escaped the staged restore"):
                    restore_backup(archive, destination)
            self.assertFalse(destination.exists())
            self.assertFalse(escaped.exists())

    def test_restore_pins_one_archive_before_verification_and_extraction(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _router, _capture, _route = self._populated_runtime(root)
            v3_database = self._create_schema_v3_database(
                config.database_path, root / "schema-v3.db"
            )
            source_archive = self._write_archive(
                root / "source-v02.zip", v3_database, config
            )
            v4_snapshot = self._snapshot_database(
                config.database_path, root / "schema-v4.db"
            )
            replacement_archive = self._write_archive(
                root / "replacement-v03.zip",
                v4_snapshot,
                config,
                profile_members={
                    "runtime/destination_profiles.json",
                    "runtime/provider_profiles.json",
                },
                extra_files={
                    "runtime/originals/replacement-only.txt": b"must not be restored"
                },
            )
            destination = root / "restored-from-pinned-copy"
            original_verify = verify_backup
            replacement_happened = False

            def verify_then_replace_original(path: Path) -> dict:
                nonlocal replacement_happened
                result = original_verify(path)
                if not replacement_happened:
                    replacement_archive.replace(source_archive)
                    replacement_happened = True
                return result

            with patch(
                "note_router.operational.backup.verify_backup",
                side_effect=verify_then_replace_original,
            ):
                result = restore_backup(source_archive, destination)

            self.assertTrue(replacement_happened)
            self.assertEqual(result["source_database_schema_version"], 3)
            self.assertTrue(result["migrated"])
            self.assertFalse(
                (destination / "originals" / "replacement-only.txt").exists()
            )
            self.assertFalse((destination / ".verified-source-backup.zip").exists())


if __name__ == "__main__":
    unittest.main()
