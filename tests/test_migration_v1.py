from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from note_router.operational.store import OperationalStore, StoreError, SCHEMA_STATEMENTS


LEGACY_SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE captures(id TEXT PRIMARY KEY, source_path TEXT NOT NULL, managed_path TEXT NOT NULL,
 processed_path TEXT, sha256 TEXT NOT NULL UNIQUE, media_type TEXT NOT NULL, captured_at TEXT NOT NULL,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL, error TEXT);
CREATE TABLE extractions(id INTEGER PRIMARY KEY AUTOINCREMENT, capture_id TEXT NOT NULL UNIQUE,
 raw_text TEXT NOT NULL, engine TEXT NOT NULL, confidence REAL NOT NULL, metadata_json TEXT NOT NULL,
 created_at TEXT NOT NULL, FOREIGN KEY(capture_id) REFERENCES captures(id) ON DELETE CASCADE);
CREATE TABLE note_objects(id TEXT PRIMARY KEY, capture_id TEXT NOT NULL, kind TEXT NOT NULL,
 title TEXT NOT NULL, content TEXT NOT NULL, confidence REAL NOT NULL, payload_json TEXT NOT NULL,
 status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 FOREIGN KEY(capture_id) REFERENCES captures(id) ON DELETE CASCADE);
CREATE TABLE routes(id INTEGER PRIMARY KEY AUTOINCREMENT, object_id TEXT NOT NULL, destination TEXT NOT NULL,
 route_key TEXT NOT NULL, confidence REAL NOT NULL, reason TEXT NOT NULL, status TEXT NOT NULL,
 external_ref TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 FOREIGN KEY(object_id) REFERENCES note_objects(id) ON DELETE CASCADE);
CREATE TABLE corrections(id INTEGER PRIMARY KEY AUTOINCREMENT, object_id TEXT NOT NULL,
 prior_destination TEXT, prior_route_key TEXT, corrected_destination TEXT NOT NULL,
 corrected_route_key TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL,
 FOREIGN KEY(object_id) REFERENCES note_objects(id) ON DELETE CASCADE);
"""


# sqlite3.Connection.__exit__ commits/rolls back but does NOT close it.
# Nest closing() around the transaction manager so each fixture releases its handle.
class LegacyMigrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.tmp.name) / "legacy.db"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def create(self, populated: bool = True) -> None:
        db = sqlite3.connect(self.path)
        db.executescript(LEGACY_SCHEMA)
        if populated:
            now = "2026-01-01T00:00:00Z"
            db.execute("INSERT INTO captures VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                       ("c1","C:/in/n.txt","C:/data/originals/c1.txt","C:/data/processed/c1.png",
                        "abc","text/plain",now,now,now,"needs_review",None))
            db.execute("INSERT INTO extractions(capture_id,raw_text,engine,confidence,metadata_json,created_at) VALUES(?,?,?,?,?,?)",
                       ("c1","legacy transcript","sidecar",0.8,'{"words":[]}',now))
            db.execute("INSERT INTO note_objects VALUES(?,?,?,?,?,?,?,?,?,?)",
                       ("o1","c1","task","Legacy","Do it",0.8,"{}","needs_review",now,now))
            db.execute("INSERT INTO routes(object_id,destination,route_key,confidence,reason,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
                       ("o1","planner_buckets","Inbox",0.8,"legacy","proposed",now,now))
            db.execute("INSERT INTO corrections(object_id,corrected_destination,corrected_route_key,created_at) VALUES(?,?,?,?)",
                       ("o1","knowledge","Archive",now))
        db.commit()
        db.close()

    def test_populated_database_preserves_records_and_backfills_route(self) -> None:
        self.create()
        store = OperationalStore(self.path)
        capture = store.get_capture("c1")
        self.assertEqual(capture["processed_path"], "C:/data/processed/c1.png")
        self.assertEqual(capture["extractions"][0]["text"], "legacy transcript")
        obj = store.get_object("o1")
        self.assertTrue(obj["routes"][0]["delivery_id"])
        self.assertEqual(obj["routes"][0]["attempt_count"], 0)
        self.assertTrue(store.integrity()["ok"])
        self.assertEqual(store.integrity()["schema_version"], 4)

    def test_delivery_identity_is_deterministic_across_equivalent_fixtures(self) -> None:
        self.create()
        first = OperationalStore(self.path).get_object("o1")["routes"][0]["delivery_id"]
        other = Path(self.tmp.name) / "other.db"
        self.path = other
        self.create()
        second = OperationalStore(other).get_object("o1")["routes"][0]["delivery_id"]
        self.assertEqual(first, second)

    def test_empty_legacy_database_and_repeated_reopen(self) -> None:
        self.create(populated=False)
        OperationalStore(self.path)
        reopened = OperationalStore(self.path)
        self.assertEqual(reopened.integrity()["schema_version"], 4)

    def test_nonexistent_path_initializes_only_as_a_truly_fresh_database(self) -> None:
        fresh=Path(self.tmp.name)/"new"/"fresh.db"
        store=OperationalStore(fresh)
        self.assertEqual(store.integrity()["schema_version"],4)

    def test_metadata_only_versions_one_and_two_fail_without_creating_tables(self) -> None:
        for version in (1,2):
            with self.subTest(version=version):
                path=Path(self.tmp.name)/f"metadata-{version}.db"
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                    db.execute("INSERT INTO metadata VALUES('schema_version',?)",(str(version),))
                with self.assertRaisesRegex(StoreError,"table contract is incomplete"):
                    OperationalStore(path)
                with closing(sqlite3.connect(path)) as db, db:
                    self.assertEqual(
                        {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")},
                        {"metadata"},
                    )
                    self.assertEqual(db.execute("SELECT value FROM metadata").fetchone()[0],str(version))

    def test_versioned_legacy_missing_captures_fails_without_repair_or_version_advance(self) -> None:
        for version in (1,2):
            with self.subTest(version=version):
                path=Path(self.tmp.name)/f"versioned-missing-captures-{version}.db"
                db=sqlite3.connect(path); db.executescript(LEGACY_SCHEMA)
                db.execute("DROP TABLE captures")
                db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                db.execute("INSERT INTO metadata VALUES('schema_version',?)",(str(version),))
                db.commit(); db.close()
                with closing(sqlite3.connect(path)) as db, db:
                    before=list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"))
                with self.assertRaises(StoreError): OperationalStore(path)
                with closing(sqlite3.connect(path)) as db, db:
                    self.assertEqual(before,list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name")))
                    self.assertEqual(db.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],str(version))

    def test_each_missing_legacy_table_and_partial_unversioned_layout_fail_unchanged(self) -> None:
        required={"captures","extractions","note_objects","routes","corrections"}
        for missing in sorted(required):
            with self.subTest(missing=missing):
                path=Path(self.tmp.name)/f"missing-{missing}.db"
                db=sqlite3.connect(path); db.executescript(LEGACY_SCHEMA)
                db.execute(f"DROP TABLE {missing}"); db.commit(); db.close()
                with closing(sqlite3.connect(path)) as db, db:
                    before=list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"))
                with self.assertRaises(StoreError): OperationalStore(path)
                with closing(sqlite3.connect(path)) as db, db:
                    after=list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"))
                    self.assertEqual(before,after)
                    self.assertNotIn("metadata",{row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})

    def test_malformed_or_incomplete_metadata_fails_closed(self) -> None:
        for value in (None,"banana","01"):
            with self.subTest(value=value):
                path=Path(self.tmp.name)/f"malformed-{value}.db"
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
                    if value is not None:
                        db.execute("INSERT INTO metadata VALUES('schema_version',?)",(value,))
                with self.assertRaises(StoreError): OperationalStore(path)
                with closing(sqlite3.connect(path)) as db, db:
                    self.assertEqual({row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")},{"metadata"})

    def test_newer_database_is_rejected_without_rewrite(self) -> None:
        db = sqlite3.connect(self.path)
        db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        db.execute("INSERT INTO metadata VALUES('schema_version','99')")
        db.commit(); db.close()
        with self.assertRaises(StoreError):
            OperationalStore(self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            check = db.execute("SELECT value FROM metadata").fetchone()[0]
        self.assertEqual(check, "99")

    def test_failed_migration_does_not_advance_version(self) -> None:
        self.create(populated=False)
        db = sqlite3.connect(self.path)
        db.execute("DROP TABLE corrections")
        db.commit(); db.close()
        with self.assertRaises(StoreError):
            OperationalStore(self.path)
        db = sqlite3.connect(self.path)
        self.assertNotIn("metadata", {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})
        self.assertIn("raw_text", {r[1] for r in db.execute("PRAGMA table_info(extractions)")})
        db.close()

    def test_injected_failure_rolls_back_schema_and_data_byte_for_byte_logically(self) -> None:
        self.create()
        with closing(sqlite3.connect(self.path)) as db, db:
            before_schema = list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"))
            before_rows = list(db.execute("SELECT * FROM extractions")), list(db.execute("SELECT * FROM routes"))
        def fail(_db):
            raise StoreError("injected after DDL")
        with self.assertRaisesRegex(StoreError, "injected"):
            OperationalStore(self.path, migration_failure_hook=fail)
        with closing(sqlite3.connect(self.path)) as db, db:
            self.assertEqual(before_schema, list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name")))
            self.assertEqual(before_rows, (list(db.execute("SELECT * FROM extractions")), list(db.execute("SELECT * FROM routes"))))
            self.assertNotIn("metadata", {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})

    def test_migrated_constraints_match_schema_two_contract(self) -> None:
        self.create()
        OperationalStore(self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            extraction_indexes = list(db.execute("PRAGMA index_list(extractions)"))
            self.assertFalse(any(row[2] for row in extraction_indexes))
            route_columns = {row[1]: row for row in db.execute("PRAGMA table_info(routes)")}
            self.assertEqual(route_columns["delivery_id"][3], 1)
            self.assertTrue(any(row[2] for row in db.execute("PRAGMA index_list(routes)")))
            self.assertIn("CHECK", db.execute("SELECT sql FROM sqlite_master WHERE name='routes'").fetchone()[0].upper())
        fresh = Path(self.tmp.name) / "fresh.db"; OperationalStore(fresh)
        def contract(path):
            with closing(sqlite3.connect(path)) as db, db:
                return list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY type,name"))
        self.assertEqual(contract(self.path), contract(fresh))

    def test_schema_two_drift_fails_closed_without_self_repair(self) -> None:
        OperationalStore(self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP INDEX idx_routes_status")
            before = list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"))
        with self.assertRaisesRegex(StoreError, "missing index idx_routes_status"):
            OperationalStore(self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            after = list(db.execute("SELECT type,name,sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type,name"))
        self.assertEqual(before, after)

    def test_schema_two_routes_migrate_to_one_active_route(self) -> None:
        db=sqlite3.connect(self.path)
        for statement in SCHEMA_STATEMENTS:
            if "idx_routes_one_active" in statement: continue
            db.execute(statement.replace(
                ", is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0,1))", ""))
        now="2026-01-01T00:00:00Z"
        db.execute("INSERT INTO metadata VALUES('schema_version','2')")
        db.execute("INSERT INTO captures VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            ("c","hash","source","managed",None,None,"text/plain","needs_review",None,now,now,now))
        db.execute("INSERT INTO note_objects VALUES(?,?,?,?,?,?,?,?,?,?)",
            ("o","c","task","title","content",1.0,"{}","needs_review",now,now))
        db.execute("""INSERT INTO routes(object_id,delivery_id,destination,route_key,confidence,reason,
            status,attempt_count,created_at,updated_at) VALUES('o','d1','knowledge','A',1,'x','delivered',1,?,?)""",(now,now))
        db.execute("""INSERT INTO routes(object_id,delivery_id,destination,route_key,confidence,reason,
            status,attempt_count,created_at,updated_at) VALUES('o','d2','knowledge','B',1,'x','failed',1,?,?)""",(now,now))
        db.commit(); db.close()
        store=OperationalStore(self.path)
        obj=store.get_object("o")
        self.assertEqual(store.integrity()["schema_version"],4)
        self.assertEqual([route["delivery_id"] for route in obj["routes"] if route["is_active"]],["d2"])
