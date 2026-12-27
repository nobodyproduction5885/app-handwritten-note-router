from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator
import json
import hashlib
import re
import sqlite3


SCHEMA_VERSION = 4
LEGACY_APPLICATION_TABLES = {"captures", "extractions", "note_objects", "routes", "corrections"}
APPLICATION_TABLES = LEGACY_APPLICATION_TABLES | {
    "destination_delivery_attempts", "profile_health_observations", "capture_stage_timings",
    "acceptance_runs", "benchmark_runs", "benchmark_provider_results", "benchmark_case_summaries",
}

# Kept as the exact v3 contract for explicit v3->v4 migration tests and old backup
# compatibility.  ``CURRENT_SCHEMA_STATEMENTS`` is the schema opened by new runtimes.
SCHEMA_STATEMENTS = tuple(statement.strip() for statement in (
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

SCHEMA_V4_ADDITIONS = tuple(statement.strip() for statement in (
    """CREATE TABLE IF NOT EXISTS destination_delivery_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id TEXT NOT NULL UNIQUE,
    route_id INTEGER NOT NULL REFERENCES routes(id) ON DELETE CASCADE,
    profile_id TEXT NOT NULL, adapter TEXT NOT NULL, requested_mode TEXT NOT NULL,
    actual_delivery_mode TEXT NOT NULL, status TEXT NOT NULL,
    attempt_number INTEGER NOT NULL CHECK(attempt_number >= 1), http_status INTEGER,
    request_id TEXT, destination_object_id TEXT, external_ref TEXT, fallback_reason TEXT,
    error TEXT, response_metadata_json TEXT NOT NULL, started_at TEXT NOT NULL, completed_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS profile_health_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id TEXT NOT NULL, adapter TEXT NOT NULL,
    status TEXT NOT NULL, credential_available INTEGER NOT NULL CHECK(credential_available IN (0,1)),
    detail TEXT, checked_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS capture_stage_timings (
    id INTEGER PRIMARY KEY AUTOINCREMENT, capture_id TEXT NOT NULL REFERENCES captures(id) ON DELETE CASCADE,
    stage TEXT NOT NULL, provider TEXT, duration_ms REAL NOT NULL CHECK(duration_ms >= 0), created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS acceptance_runs (
    run_id TEXT PRIMARY KEY, corpus_identity TEXT NOT NULL, case_count INTEGER NOT NULL CHECK(case_count >= 0),
    report_json TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS benchmark_runs (
    run_id TEXT PRIMARY KEY, corpus_identity TEXT NOT NULL, configuration_fingerprint TEXT NOT NULL,
    case_count INTEGER NOT NULL CHECK(case_count >= 0), created_at TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS benchmark_provider_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
    provider_id TEXT NOT NULL, provider_version TEXT, available INTEGER NOT NULL CHECK(available IN (0,1)),
    metrics_json TEXT NOT NULL, timing_json TEXT NOT NULL, failures_json TEXT NOT NULL,
    UNIQUE(run_id, provider_id))""",
    """CREATE TABLE IF NOT EXISTS benchmark_case_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL REFERENCES benchmark_runs(run_id) ON DELETE CASCADE,
    provider_id TEXT NOT NULL, case_id TEXT NOT NULL, metrics_json TEXT NOT NULL, failure_code TEXT,
    UNIQUE(run_id, provider_id, case_id))""",
    "CREATE INDEX IF NOT EXISTS idx_delivery_attempts_route ON destination_delivery_attempts(route_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_delivery_attempts_profile ON destination_delivery_attempts(profile_id, completed_at)",
    "CREATE INDEX IF NOT EXISTS idx_profile_health_profile ON profile_health_observations(profile_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_stage_timings_capture ON capture_stage_timings(capture_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_acceptance_runs_created ON acceptance_runs(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_benchmark_runs_created ON benchmark_runs(created_at)",
))

CURRENT_SCHEMA_STATEMENTS = SCHEMA_STATEMENTS + SCHEMA_V4_ADDITIONS


class StoreError(RuntimeError):
    """Raised when durable state cannot be read or updated safely."""


class OperationalStore:
    def __init__(
        self,
        path: Path,
        *,
        migration_failure_hook: Callable[[sqlite3.Connection], None] | None = None,
        mutation_failure_hook: Callable[[str], None] | None = None,
    ):
        self.path = Path(path)
        self._migration_failure_hook = migration_failure_hook
        self._mutation_failure_hook = mutation_failure_hook
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @classmethod
    def validate_existing(cls, path: Path) -> dict[str, Any]:
        """Validate an existing schema without creating, migrating, or writing it."""
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise StoreError("Database snapshot is missing")
        uri = resolved.as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, timeout=10.0)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA foreign_keys=ON")
            cls._validate_schema_contract(db, require_version=True)
            quick = db.execute("PRAGMA quick_check").fetchone()[0]
            violations = [dict(row) for row in db.execute("PRAGMA foreign_key_check")]
            duplicates = [dict(row) for row in db.execute(
                "SELECT object_id,COUNT(*) AS count FROM routes WHERE is_active=1 "
                "GROUP BY object_id HAVING COUNT(*)>1"
            )]
            if quick != "ok" or violations or duplicates:
                raise StoreError(
                    f"Database integrity failed: {quick}; foreign keys={len(violations)}; "
                    f"multiple active routes={len(duplicates)}"
                )
            return {
                "ok": True,
                "quick_check": quick,
                "foreign_key_violations": violations,
                "multiple_active_routes": duplicates,
                "schema_version": SCHEMA_VERSION,
            }
        finally:
            db.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connection() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def _initialize(self) -> None:
        with self.transaction() as db:
            tables = {
                row["name"]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            metadata_version = None
            if "metadata" in tables:
                try:
                    row = db.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()
                except sqlite3.DatabaseError as exc:
                    raise StoreError("Database metadata table is malformed") from exc
                if row is None:
                    raise StoreError("Database metadata is missing schema_version")
                try:
                    metadata_version = int(row["value"])
                except (TypeError, ValueError) as exc:
                    raise StoreError("Database schema version is malformed") from exc
                if str(metadata_version) != str(row["value"]).strip():
                    raise StoreError("Database schema version is malformed")
                if metadata_version > SCHEMA_VERSION:
                    raise StoreError(
                        f"Database schema {metadata_version} is newer than supported schema {SCHEMA_VERSION}"
                    )

            if metadata_version == SCHEMA_VERSION:
                self._validate_schema_contract(db, require_version=True)
                quick = db.execute("PRAGMA quick_check").fetchone()[0]
                violations = list(db.execute("PRAGMA foreign_key_check"))
                if quick != "ok" or violations:
                    raise StoreError(f"Database integrity failed: {quick}; foreign keys={len(violations)}")
                return

            if metadata_version == 3:
                # v3 is the exact previously released schema.  Validate it before any DDL so
                # malformed old databases fail closed rather than being silently "repaired".
                self._validate_schema_contract(db, require_version=True, schema_version=3)
                try:
                    self._execute_statements(db, statements=SCHEMA_V4_ADDITIONS)
                    if self._migration_failure_hook is not None:
                        self._migration_failure_hook(db)
                    self._validate_schema_contract(db, require_version=False)
                    quick = db.execute("PRAGMA quick_check").fetchone()[0]
                    violations = list(db.execute("PRAGMA foreign_key_check"))
                    if quick != "ok" or violations:
                        raise StoreError(f"Database migration validation failed: {quick}; foreign keys={len(violations)}")
                    db.execute(
                        "INSERT INTO metadata(key,value) VALUES('schema_version',?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (str(SCHEMA_VERSION),),
                    )
                except StoreError:
                    raise
                except sqlite3.DatabaseError as exc:
                    raise StoreError("Schema-v3 migration is malformed or unsupported") from exc
                return

            if "metadata" in tables:
                if metadata_version not in {1, 2}:
                    raise StoreError(f"Unsupported legacy database schema version: {metadata_version}")
                expected = LEGACY_APPLICATION_TABLES | {"metadata"}
                if tables != expected:
                    missing = sorted(LEGACY_APPLICATION_TABLES - tables)
                    unknown = sorted(tables - expected)
                    detail = []
                    if missing:
                        detail.append(f"missing {', '.join(missing)}")
                    if unknown:
                        detail.append(f"unknown {', '.join(unknown)}")
                    raise StoreError("Legacy database table contract is incomplete: " + "; ".join(detail))
                legacy = True
            elif tables:
                if tables != LEGACY_APPLICATION_TABLES:
                    missing = sorted(LEGACY_APPLICATION_TABLES - tables)
                    unknown = sorted(tables - LEGACY_APPLICATION_TABLES)
                    detail = []
                    if missing:
                        detail.append(f"missing {', '.join(missing)}")
                    if unknown:
                        detail.append(f"unknown {', '.join(unknown)}")
                    raise StoreError("Unversioned legacy database is incomplete: " + "; ".join(detail))
                legacy = True
            else:
                legacy = False

            if legacy:
                try:
                    self._migrate_legacy(db)
                except StoreError:
                    raise
                except sqlite3.DatabaseError as exc:
                    raise StoreError("Legacy database schema is malformed or unsupported") from exc

            self._execute_statements(db)
            if legacy and self._migration_failure_hook is not None:
                self._migration_failure_hook(db)
            self._validate_schema_contract(db, require_version=False)
            quick = db.execute("PRAGMA quick_check").fetchone()[0]
            violations = list(db.execute("PRAGMA foreign_key_check"))
            if quick != "ok" or violations:
                raise StoreError(f"Database migration validation failed: {quick}; foreign keys={len(violations)}")
            db.execute(
                "INSERT INTO metadata(key,value) VALUES('schema_version',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )

    @staticmethod
    def _column_names(db: sqlite3.Connection, table: str) -> set[str]:
        return {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}

    @staticmethod
    def _execute_statements(
        db: sqlite3.Connection, *, statements: tuple[str, ...] = CURRENT_SCHEMA_STATEMENTS
    ) -> None:
        for statement in statements:
            db.execute(statement)

    @classmethod
    def _validate_schema_contract(
        cls, db: sqlite3.Connection, *, require_version: bool, schema_version: int | None = None
    ) -> None:
        expected_version = SCHEMA_VERSION if schema_version is None else schema_version
        statements = CURRENT_SCHEMA_STATEMENTS if expected_version == SCHEMA_VERSION else SCHEMA_STATEMENTS
        canonical = sqlite3.connect(":memory:")
        canonical.row_factory = sqlite3.Row
        try:
            for statement in statements:
                canonical.execute(statement)
            required = {
                row["name"] for row in canonical.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            actual = {
                row["name"] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            if actual != required:
                raise StoreError(f"Schema {expected_version} incompatible: table set differs ({sorted(actual ^ required)})")
            for table in sorted(required):
                fields = ("name", "type", "notnull", "dflt_value", "pk")
                wanted = [tuple(row[field] for field in fields) for row in canonical.execute(f"PRAGMA table_info({table})")]
                found = [tuple(row[field] for field in fields) for row in db.execute(f"PRAGMA table_info({table})")]
                if found != wanted:
                    raise StoreError(f"Schema {expected_version} incompatible: {table} column contract differs")
                fk_fields = ("table", "from", "to", "on_update", "on_delete", "match")
                wanted_fk = [tuple(row[field] for field in fk_fields) for row in canonical.execute(f"PRAGMA foreign_key_list({table})")]
                found_fk = [tuple(row[field] for field in fk_fields) for row in db.execute(f"PRAGMA foreign_key_list({table})")]
                if found_fk != wanted_fk:
                    raise StoreError(f"Schema {expected_version} incompatible: {table} foreign-key contract differs")
                wanted_sql = canonical.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
                found_sql = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
                if "".join(found_sql.upper().split()) != "".join(wanted_sql.upper().split()):
                    raise StoreError(f"Schema {expected_version} incompatible: {table} constraints differ")
            wanted_indexes = {
                row["name"]: "".join(row["sql"].upper().split())
                for row in canonical.execute("SELECT name,sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")
            }
            found_indexes = {
                row["name"]: "".join(row["sql"].upper().split())
                for row in db.execute("SELECT name,sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")
            }
            if found_indexes != wanted_indexes:
                missing = sorted(set(wanted_indexes) - set(found_indexes))
                detail = f"missing index {missing[0]}" if missing else "named index contract differs"
                raise StoreError(f"Schema {expected_version} incompatible: {detail}")
        finally:
            canonical.close()
        if require_version:
            row = db.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()
            if row is None or row["value"] != str(expected_version):
                raise StoreError(f"Schema {expected_version} incompatible: metadata.schema_version is missing or malformed")

    def _add_missing_columns(self, db: sqlite3.Connection) -> None:
        capture_columns = self._column_names(db, "captures")
        for name in ("processed_path", "processed_sha256"):
            if name not in capture_columns:
                db.execute(f"ALTER TABLE captures ADD COLUMN {name} TEXT")
        route_columns = self._column_names(db, "routes")
        additions = {
            "delivery_id": "TEXT",
            "artifact_sha256": "TEXT",
            "attempt_count": "INTEGER NOT NULL DEFAULT 0",
            "last_attempt_at": "TEXT",
            "is_active": "INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN (0,1))",
        }
        for name, declaration in additions.items():
            if name not in route_columns:
                db.execute(f"ALTER TABLE routes ADD COLUMN {name} {declaration}")
        # Older rows receive a stable local identity before the unique index is added.
        if "delivery_id" not in route_columns:
            rows = db.execute("SELECT id, object_id FROM routes ORDER BY id").fetchall()
            for row in rows:
                db.execute(
                    "UPDATE routes SET delivery_id = ? WHERE id = ?",
                    (f"legacy-{row['object_id']}-{row['id']}", row["id"]),
                )
        db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_routes_delivery_id ON routes(delivery_id)"
        )

    def _migrate_legacy(self, db: sqlite3.Connection) -> None:
        """Migrate the actual v0.1 layout without replacing the source database."""
        required = LEGACY_APPLICATION_TABLES
        tables = {row["name"] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        missing = required - tables
        if missing:
            raise StoreError(f"Legacy database is missing required tables: {', '.join(sorted(missing))}")

        extraction_columns = self._column_names(db, "extractions")
        text_column = "text" if "text" in extraction_columns else "raw_text"
        if text_column not in extraction_columns:
            raise StoreError("Legacy extractions contain neither raw_text nor text")
        route_columns = self._column_names(db, "routes")
        self._add_missing_columns(db)
        for table in ("corrections", "routes", "extractions", "note_objects", "captures"):
            db.execute(f"ALTER TABLE {table} RENAME TO legacy_{table}")
        for statement in SCHEMA_STATEMENTS[1:6]:
            db.execute(statement)
        db.execute("""INSERT INTO captures(id,sha256,source_path,managed_path,processed_path,
            processed_sha256,media_type,status,error,captured_at,created_at,updated_at)
            SELECT id,sha256,source_path,managed_path,processed_path,processed_sha256,media_type,
                   status,error,captured_at,created_at,updated_at FROM legacy_captures""")
        db.execute(f"""INSERT INTO extractions(id,capture_id,text,engine,confidence,metadata_json,created_at)
            SELECT id,capture_id,{text_column},engine,confidence,metadata_json,created_at FROM legacy_extractions""")
        db.execute("""INSERT INTO note_objects SELECT id,capture_id,kind,title,content,confidence,
            payload_json,status,created_at,updated_at FROM legacy_note_objects""")
        active_route_ids = {
            row["route_id"] for row in db.execute("""
                SELECT MAX(r.id) AS route_id FROM legacy_routes r
                JOIN legacy_note_objects o ON o.id=r.object_id
                WHERE o.status != 'dismissed' GROUP BY r.object_id
            """).fetchall()
        }
        for row in db.execute("SELECT * FROM legacy_routes ORDER BY id").fetchall():
            delivery_id = row["delivery_id"]
            if not delivery_id:
                identity = hashlib.sha256(f"note-router:v1-route:{row['id']}:{row['object_id']}".encode()).hexdigest()[:32]
                delivery_id = f"delivery_{identity}"
            db.execute("""INSERT INTO routes(id,object_id,delivery_id,destination,route_key,confidence,
                reason,status,is_active,external_ref,artifact_sha256,error,attempt_count,last_attempt_at,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (row["id"],row["object_id"],delivery_id,
                row["destination"],row["route_key"],row["confidence"],row["reason"],row["status"],
                1 if row["id"] in active_route_ids else 0,
                row["external_ref"],row["artifact_sha256"],row["error"],row["attempt_count"],
                row["last_attempt_at"],row["created_at"],row["updated_at"]))
        db.execute("""INSERT INTO corrections SELECT id,object_id,prior_destination,prior_route_key,
            corrected_destination,corrected_route_key,note,created_at FROM legacy_corrections""")
        for table in ("corrections", "routes", "extractions", "note_objects", "captures"):
            old_count = db.execute(f"SELECT COUNT(*) FROM legacy_{table}").fetchone()[0]
            new_count = db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            if old_count != new_count:
                raise StoreError(f"Migration row-count mismatch for {table}")
        for table in ("corrections", "routes", "extractions", "note_objects", "captures"):
            db.execute(f"DROP TABLE legacy_{table}")
        for statement in SCHEMA_STATEMENTS[6:]:
            db.execute(statement)
        db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    def integrity(self) -> dict[str, Any]:
        with self.connection() as db:
            quick = db.execute("PRAGMA quick_check").fetchone()[0]
            violations = [dict(row) for row in db.execute("PRAGMA foreign_key_check")]
            version = db.execute(
                "SELECT value FROM metadata WHERE key = 'schema_version'"
            ).fetchone()
        return {
            "ok": quick == "ok" and not violations,
            "quick_check": quick,
            "foreign_key_violations": violations,
            "schema_version": int(version["value"]) if version else None,
        }

    def get_capture_by_hash(self, digest: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM captures WHERE sha256 = ?", (digest,)).fetchone()
        return dict(row) if row else None

    def get_capture(self, capture_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM captures WHERE id = ?", (capture_id,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            result["extractions"] = [
                self._decode_extraction(item)
                for item in db.execute(
                    "SELECT * FROM extractions WHERE capture_id = ? ORDER BY id", (capture_id,)
                )
            ]
            result["objects"] = [
                self._decode_object(item)
                for item in db.execute(
                    "SELECT * FROM note_objects WHERE capture_id = ? ORDER BY created_at, id",
                    (capture_id,),
                )
            ]
        return result

    def claim_capture(self, record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        with self.transaction() as db:
            existing = db.execute(
                "SELECT * FROM captures WHERE sha256 = ?", (record["sha256"],)
            ).fetchone()
            if existing:
                return dict(existing), False
            try:
                db.execute(
                    """
                    INSERT INTO captures(
                        id, sha256, source_path, managed_path, media_type, status, error,
                        captured_at, created_at, updated_at
                    ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["id"], record["sha256"], record["source_path"],
                        record["managed_path"], record["media_type"], record["status"],
                        record.get("error"), record["captured_at"], record["created_at"],
                        record["updated_at"],
                    ),
                )
            except sqlite3.IntegrityError:
                existing = db.execute(
                    "SELECT * FROM captures WHERE sha256 = ?", (record["sha256"],)
                ).fetchone()
                if existing:
                    return dict(existing), False
                raise
        return record.copy(), True

    def update_capture(self, capture_id: str, **fields: Any) -> None:
        allowed = {"managed_path", "processed_path", "processed_sha256", "status", "error", "updated_at"}
        unknown = set(fields) - allowed
        if unknown:
            raise StoreError(f"Unsupported capture update field(s): {', '.join(sorted(unknown))}")
        if not fields:
            return
        assignments = ", ".join(f"{name} = ?" for name in fields)
        with self.transaction() as db:
            cursor = db.execute(
                f"UPDATE captures SET {assignments} WHERE id = ?",
                (*fields.values(), capture_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(capture_id)

    def insert_extraction(
        self,
        capture_id: str,
        text: str,
        engine: str,
        confidence: float,
        metadata: dict[str, Any],
        created_at: str,
    ) -> int:
        with self.transaction() as db:
            cursor = db.execute(
                """
                INSERT INTO extractions(capture_id, text, engine, confidence, metadata_json, created_at)
                VALUES(?, ?, ?, ?, ?, ?)
                """,
                (
                    capture_id, text, engine, confidence,
                    json.dumps(metadata, ensure_ascii=False, sort_keys=True), created_at,
                ),
            )
            return int(cursor.lastrowid)

    def insert_object_with_route(
        self,
        obj: dict[str, Any],
        route: dict[str, Any],
    ) -> int:
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO note_objects(
                    id, capture_id, kind, title, content, confidence, payload_json,
                    status, created_at, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    obj["id"], obj["capture_id"], obj["kind"], obj["title"],
                    obj["content"], obj["confidence"],
                    json.dumps(obj.get("payload", {}), ensure_ascii=False, sort_keys=True),
                    obj["status"], obj["created_at"], obj["updated_at"],
                ),
            )
            cursor = db.execute(
                """
                INSERT INTO routes(
                    object_id, delivery_id, destination, route_key, confidence, reason,
                    status, is_active, external_ref, artifact_sha256, error, attempt_count,
                    last_attempt_at, created_at, updated_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    route["object_id"], route["delivery_id"], route["destination"],
                    route["route_key"], route["confidence"], route["reason"],
                    route["status"], route.get("is_active", 1), route.get("external_ref"),
                    route.get("artifact_sha256"), route.get("error"),
                    route.get("attempt_count", 0), route.get("last_attempt_at"),
                    route["created_at"], route["updated_at"],
                ),
            )
            return int(cursor.lastrowid)

    def get_object(self, object_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM note_objects WHERE id = ?", (object_id,)).fetchone()
            if row is None:
                return None
            result = self._decode_object(row)
            result["routes"] = [
                dict(item)
                for item in db.execute(
                    "SELECT * FROM routes WHERE object_id = ? ORDER BY id", (object_id,)
                )
            ]
        return result

    def get_route(self, route_id: int) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute(
                """
                SELECT r.*, o.capture_id, o.kind, o.title, o.content, o.confidence AS object_confidence,
                       o.payload_json
                FROM routes r JOIN note_objects o ON o.id = r.object_id
                WHERE r.id = ?
                """,
                (route_id,),
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["payload"] = json.loads(result.pop("payload_json"))
        return result

    def get_route_by_delivery(self, delivery_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute("SELECT id FROM routes WHERE delivery_id=?", (delivery_id,)).fetchone()
        return self.get_route(int(row["id"])) if row else None

    def latest_route_for_object(self, object_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute(
                "SELECT * FROM routes WHERE object_id = ? AND is_active=1 LIMIT 1",
                (object_id,),
            ).fetchone()
        return dict(row) if row else None

    def begin_route_attempt(self, route_id: int, now: str) -> dict[str, Any]:
        with self.transaction() as db:
            cursor = db.execute(
                """
                UPDATE routes
                SET status = 'pending', error = NULL, attempt_count = attempt_count + 1,
                    last_attempt_at = ?, updated_at = ?
                WHERE id = ? AND is_active=1 AND status IN ('proposed', 'failed', 'pending')
                  AND EXISTS(SELECT 1 FROM note_objects o WHERE o.id=routes.object_id AND o.status!='dismissed')
                """,
                (now, now, route_id),
            )
            if cursor.rowcount != 1:
                current = db.execute("SELECT * FROM routes WHERE id = ?", (route_id,)).fetchone()
                if current is None:
                    raise KeyError(route_id)
                if current["status"] == "delivered":
                    return dict(current)
                raise StoreError(f"Route {route_id} cannot be attempted from {current['status']!r}")
            row = db.execute("SELECT * FROM routes WHERE id = ?", (route_id,)).fetchone()
        return dict(row)

    def finish_route(
        self,
        route_id: int,
        *,
        status: str,
        now: str,
        external_ref: str | None = None,
        artifact_sha256: str | None = None,
        error: str | None = None,
    ) -> None:
        if status not in {"delivered", "failed"}:
            raise StoreError(f"Unsupported terminal route status: {status}")
        safe_error = self._safe_text(error)
        if self._mutation_failure_hook:
            self._mutation_failure_hook(f"before_finish_{status}")
        with self.transaction() as db:
            row = db.execute("SELECT * FROM routes WHERE id = ?", (route_id,)).fetchone()
            if row is None:
                raise KeyError(route_id)
            db.execute(
                """
                UPDATE routes
                SET status = ?, external_ref = ?, artifact_sha256 = ?, error = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    external_ref if external_ref is not None else row["external_ref"],
                    artifact_sha256 if artifact_sha256 is not None else row["artifact_sha256"],
                    safe_error, now, route_id,
                ),
            )
            if row["is_active"]:
                db.execute(
                    "UPDATE note_objects SET status = ?, updated_at = ? WHERE id = ?",
                    ("routed" if status == "delivered" else "needs_review", now, row["object_id"]),
                )
            capture = db.execute(
                "SELECT capture_id FROM note_objects WHERE id=?", (row["object_id"],)
            ).fetchone()
            if self._mutation_failure_hook:
                self._mutation_failure_hook("before_capture_reconciliation")
            self._reconcile_capture_db(db, capture["capture_id"], now)

    def reactivate_route(self, route_id: int, now: str) -> None:
        """Turn the active logical route into a new, retryable delivery event."""
        with self.transaction() as db:
            row = db.execute(
                "SELECT object_id,is_active FROM routes WHERE id=?", (route_id,)
            ).fetchone()
            if row is None:
                raise KeyError(route_id)
            if not row["is_active"]:
                raise StoreError(f"Route {route_id} is obsolete and cannot be reactivated")
            db.execute(
                "UPDATE routes SET status='proposed',error=NULL,updated_at=? WHERE id=?",
                (now, route_id),
            )
            db.execute(
                "UPDATE note_objects SET status='proposed',updated_at=? WHERE id=?",
                (now, row["object_id"]),
            )
            capture = db.execute(
                "SELECT capture_id FROM note_objects WHERE id=?", (row["object_id"],)
            ).fetchone()
            self._reconcile_capture_db(db, capture["capture_id"], now)

    def update_object_status(self, object_id: str, status: str, now: str) -> None:
        if status not in {"needs_review", "routed", "dismissed"}:
            raise StoreError(f"Unsupported object status: {status}")
        with self.transaction() as db:
            cursor = db.execute(
                "UPDATE note_objects SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, object_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(object_id)
            if status == "dismissed":
                db.execute("UPDATE routes SET is_active=0,updated_at=? WHERE object_id=? AND is_active=1",
                           (now,object_id))
            capture = db.execute(
                "SELECT capture_id FROM note_objects WHERE id=?", (object_id,)
            ).fetchone()
            self._reconcile_capture_db(db, capture["capture_id"], now)

    def reconcile_capture(self, capture_id: str, now: str) -> str:
        with self.transaction() as db:
            return self._reconcile_capture_db(db, capture_id, now)

    @staticmethod
    def _reconcile_capture_db(db: sqlite3.Connection, capture_id: str, now: str) -> str:
        objects = db.execute(
            "SELECT id,status FROM note_objects WHERE capture_id=?", (capture_id,)
        ).fetchall()
        if not objects:
            row = db.execute("SELECT status FROM captures WHERE id=?", (capture_id,)).fetchone()
            if row is None:
                raise KeyError(capture_id)
            return str(row["status"])
        active = [obj for obj in objects if obj["status"] != "dismissed"]
        if not active:
            status = "dismissed"
            db.execute("UPDATE captures SET status=?,error=NULL,updated_at=? WHERE id=?",
                       (status, now, capture_id))
            return status
        routes = []
        for obj in active:
            route = db.execute(
                "SELECT id,delivery_id,status,error FROM routes WHERE object_id=? AND is_active=1",
                (obj["id"],),
            ).fetchone()
            routes.append(route)
        route_states = [route["status"] if route else None for route in routes]
        object_states = [row["status"] for row in active]
        automatic_proposed = any(
            obj["status"] == "proposed" and route_state == "proposed"
            for obj, route_state in zip(active, route_states)
        )
        if any(state in {"failed", "pending"} for state in route_states) or automatic_proposed:
            status = "partial"
        elif "needs_review" in object_states or "proposed" in route_states:
            status = "needs_review"
        elif all(state == "routed" for state in object_states) and all(state == "delivered" for state in route_states):
            status = "routed"
        else:
            status = "partial"
        current = db.execute("SELECT error FROM captures WHERE id=?", (capture_id,)).fetchone()
        if current is None:
            raise KeyError(capture_id)
        current_error = str(current["error"]) if current["error"] is not None else None
        structural = current_error if current_error and "repair is required" in current_error.lower() else None
        failed = sorted(
            (route for route in routes if route is not None and route["status"] == "failed"),
            key=lambda route: (str(route["delivery_id"]), int(route["id"])),
        )
        if status in {"routed", "dismissed", "needs_review"}:
            error = structural if structural and status == "needs_review" else None
        elif failed:
            identities = []
            for route in failed[:5]:
                detail = OperationalStore._safe_text(route["error"] or "delivery failed", maximum=120) or "delivery failed"
                identities.append(f"{str(route['delivery_id'])[:80]} ({detail})")
            suffix = f" (+{len(failed) - 5} more)" if len(failed) > 5 else ""
            error = ("Active delivery failed: " + ", ".join(identities) + suffix)[:512]
        elif structural:
            error = structural[:512]
        elif any(route is None for route in routes):
            error = "Active object is missing a route; repair is required"
        elif any(state == "pending" for state in route_states) or automatic_proposed:
            count = sum(state == "pending" for state in route_states) + int(automatic_proposed)
            error = f"Automatic delivery recovery pending for {count} active route(s)"
        else:
            error = None
        db.execute(
            "UPDATE captures SET status=?,error=?,updated_at=? WHERE id=?",
            (status, error, now, capture_id),
        )
        return status

    def insert_correction(self, record: dict[str, Any]) -> int:
        with self.transaction() as db:
            cursor = db.execute(
                """
                INSERT INTO corrections(
                    object_id, prior_destination, prior_route_key, corrected_destination,
                    corrected_route_key, note, created_at
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["object_id"], record.get("prior_destination"),
                    record.get("prior_route_key"), record["corrected_destination"],
                    record["corrected_route_key"], record.get("note"), record["created_at"],
                ),
            )
            return int(cursor.lastrowid)

    def insert_object_route_batch(
        self, objects_and_routes: list[tuple[dict[str, Any], dict[str, Any]]],
        *, failure_hook: Callable[[str], None] | None = None,
    ) -> list[int]:
        route_ids: list[int] = []
        with self.transaction() as db:
            for index, (obj, route) in enumerate(objects_and_routes):
                db.execute("""INSERT INTO note_objects(
                    id,capture_id,kind,title,content,confidence,payload_json,status,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)""",(
                    obj["id"],obj["capture_id"],obj["kind"],obj["title"],obj["content"],obj["confidence"],
                    json.dumps(obj.get("payload",{}),ensure_ascii=False,sort_keys=True),obj["status"],
                    obj["created_at"],obj["updated_at"]))
                cursor=db.execute("""INSERT INTO routes(object_id,delivery_id,destination,route_key,
                    confidence,reason,status,is_active,attempt_count,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,?,1,0,?,?)""",(
                    route["object_id"],route["delivery_id"],route["destination"],route["route_key"],
                    route["confidence"],route["reason"],route["status"],route["created_at"],route["updated_at"]))
                route_ids.append(int(cursor.lastrowid))
                if index == 0 and failure_hook: failure_hook("after_first_object")
            if failure_hook: failure_hook("after_complete_batch")
        return route_ids

    def activate_route_with_correction(
        self, object_id: str, route: dict[str, Any], correction: dict[str, Any],
        *, failure_hook: Callable[[str], None] | None = None,
    ) -> tuple[int, bool]:
        failure_hook = failure_hook or self._mutation_failure_hook
        with self.transaction() as db:
            obj=db.execute("SELECT status FROM note_objects WHERE id=?",(object_id,)).fetchone()
            if obj is None: raise KeyError(object_id)
            if obj["status"] == "dismissed": raise StoreError("Dismissed objects cannot be rerouted")
            active=db.execute(
                "SELECT id,delivery_id,destination,route_key FROM routes "
                "WHERE object_id=? AND is_active=1", (object_id,),
            ).fetchone()
            if active is not None and active["delivery_id"] == route["delivery_id"]:
                return int(active["id"]), False
            existing=db.execute(
                "SELECT id FROM routes WHERE delivery_id=? AND object_id=?",
                (route["delivery_id"], object_id),
            ).fetchone()
            db.execute("UPDATE routes SET is_active=0 WHERE object_id=? AND is_active=1",(object_id,))
            if existing:
                route_id=int(existing["id"])
                db.execute("""UPDATE routes SET is_active=1,status='proposed',error=NULL,
                    updated_at=? WHERE id=?""",(route["updated_at"],route_id))
            else:
                cursor=db.execute("""INSERT INTO routes(object_id,delivery_id,destination,route_key,
                    confidence,reason,status,is_active,attempt_count,created_at,updated_at)
                    VALUES(?,?,?,?,?,?,'proposed',1,0,?,?)""",(
                    object_id,route["delivery_id"],route["destination"],route["route_key"],
                    route["confidence"],route["reason"],route["created_at"],route["updated_at"]))
                route_id=int(cursor.lastrowid)
            db.execute("""INSERT INTO corrections(object_id,prior_destination,prior_route_key,
                corrected_destination,corrected_route_key,note,created_at) VALUES(?,?,?,?,?,?,?)""",(
                object_id,active["destination"] if active else None,active["route_key"] if active else None,
                correction["corrected_destination"],correction["corrected_route_key"],
                correction.get("note"),correction["created_at"]))
            if failure_hook: failure_hook("after_correction_insert")
            db.execute("UPDATE note_objects SET status='proposed',updated_at=? WHERE id=?",
                       (route["updated_at"],object_id))
        return route_id, True

    def correction_examples(self, limit: int = 500) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("""
                SELECT c.id AS correction_id,o.kind,o.title,o.content,
                       c.corrected_destination,c.corrected_route_key
                FROM corrections c JOIN note_objects o ON o.id=c.object_id
                ORDER BY c.id DESC LIMIT ?
            """, (max(1, min(limit, 5000)),)).fetchall()
        return [dict(row) for row in rows]

    def recoverable_routes(self, capture_id: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as db:
            capture_filter = " AND o.capture_id=?" if capture_id else ""
            parameters = (capture_id,) if capture_id else ()
            rows = db.execute(
                f"""
                SELECT r.*, o.capture_id, o.kind, o.title, o.content,
                       o.confidence AS object_confidence, o.payload_json
                FROM routes r JOIN note_objects o ON o.id = r.object_id
                WHERE r.is_active=1 AND o.status!='dismissed' AND (
                    r.status IN ('pending', 'failed') OR
                    (r.status='proposed' AND o.status='proposed')
                )
                {capture_filter}
                ORDER BY r.updated_at, r.id
                """, parameters
            ).fetchall()
        results = []
        for row in rows:
            value = dict(row)
            value["payload"] = json.loads(value.pop("payload_json"))
            results.append(value)
        return results

    def pending_or_failed_routes(self) -> list[dict[str, Any]]:
        return self.recoverable_routes()

    def active_delivery_routes(self, capture_id: str | None = None) -> list[dict[str, Any]]:
        with self.connection() as db:
            capture_filter = " AND o.capture_id=?" if capture_id else ""
            parameters = (capture_id,) if capture_id else ()
            rows = db.execute(f"""
                SELECT r.*,o.capture_id,o.kind,o.title,o.content,
                       o.confidence AS object_confidence,o.payload_json
                FROM routes r JOIN note_objects o ON o.id=r.object_id
                WHERE r.is_active=1 AND o.status!='dismissed'
                {capture_filter}
                ORDER BY r.id
            """,parameters).fetchall()
        results=[]
        for row in rows:
            value=dict(row)
            value["payload"]=json.loads(value.pop("payload_json"))
            results.append(value)
        return results

    def recent_captures(self, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self.connection() as db:
            rows = db.execute(
                "SELECT * FROM captures ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]

    def review_objects(self, limit: int = 200) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        with self.connection() as db:
            rows = db.execute(
                """
                SELECT o.*, r.id AS route_id, r.destination, r.route_key, r.status AS route_status,
                       r.error AS route_error, r.attempt_count
                FROM note_objects o
                LEFT JOIN routes r ON r.object_id=o.id AND r.is_active=1
                WHERE o.status = 'needs_review' OR r.status IN ('failed', 'pending')
                ORDER BY o.updated_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results = []
        for row in rows:
            value = dict(row)
            value["payload"] = json.loads(value.pop("payload_json"))
            results.append(value)
        return results

    @staticmethod
    def _safe_text(value: object, *, maximum: int = 512) -> str | None:
        if value is None:
            return None
        text = " ".join(str(value).split())[:maximum]
        # Do not allow diagnostics to become a side channel for headers, resolved environment
        # values, cookies, or user-specific absolute paths.
        text = re.sub(
            r"(?i)\b(authorization|x-api-key|api[_ -]?key|bearer|token|secret|password|cookie)\b\s*[:=]\s*[^\s,;]+",
            r"\1=[redacted]", text,
        )
        text = re.sub(r"(?i)\bbearer\s+[^\s,;]+", "Bearer [redacted]", text)
        text = re.sub(r"(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/][^\s,;]+|/(?:Users|home|tmp)/[^\s,;]+)", "<private-path>", text)
        return text[:maximum]

    @classmethod
    def _safe_metadata(
        cls, value: object, *, maximum_bytes: int = 8192, maximum_depth: int = 4
    ) -> dict[str, Any]:
        forbidden = ("authorization", "credential", "api_key", "api-key", "token", "secret", "cookie", "password")

        def clean(item: object, depth: int = 0) -> object:
            if depth > maximum_depth:
                return "[truncated]"
            if isinstance(item, dict):
                return {
                    str(key)[:80]: "[redacted]" if any(word in str(key).lower() for word in forbidden) else clean(entry, depth + 1)
                    for key, entry in sorted(item.items(), key=lambda pair: str(pair[0]))[:64]
                }
            if isinstance(item, list):
                return [clean(entry, depth + 1) for entry in item[:64]]
            if isinstance(item, str):
                return cls._safe_text(item, maximum=512) or ""
            if isinstance(item, (bool, int, float)) or item is None:
                return item
            return cls._safe_text(item, maximum=512) or ""

        result = clean(value)
        if not isinstance(result, dict):
            result = {}
        if len(json.dumps(result, ensure_ascii=False, sort_keys=True).encode("utf-8")) > maximum_bytes:
            return {"diagnostics": "[truncated]"}
        return result

    def record_delivery_attempt(
        self,
        *,
        route_id: int,
        profile_id: str,
        adapter: str,
        requested_mode: str,
        actual_delivery_mode: str,
        status: str,
        attempt_number: int,
        started_at: str,
        completed_at: str,
        http_status: int | None = None,
        request_id: str | None = None,
        destination_object_id: str | None = None,
        external_ref: str | None = None,
        fallback_reason: str | None = None,
        error: str | None = None,
        response_metadata: dict[str, Any] | None = None,
    ) -> int:
        if not all(isinstance(value, str) and value and len(value) <= 160 for value in (profile_id, adapter, requested_mode, actual_delivery_mode, status)):
            raise StoreError("Delivery attempt contains invalid identifying fields")
        if isinstance(attempt_number, bool) or int(attempt_number) < 1:
            raise StoreError("Delivery attempt number must be positive")
        if http_status is not None and (isinstance(http_status, bool) or not 100 <= int(http_status) <= 599):
            raise StoreError("Delivery attempt HTTP status is invalid")
        safe_metadata = self._safe_metadata(response_metadata or {})
        safe_error = self._safe_text(error)
        safe_request_id = self._safe_text(request_id, maximum=160)
        safe_destination_id = self._safe_text(destination_object_id, maximum=160)
        safe_external_ref = self._safe_text(external_ref, maximum=240)
        safe_fallback = self._safe_text(fallback_reason, maximum=240)
        identity = hashlib.sha256(
            f"{route_id}\0{profile_id}\0{requested_mode}\0{actual_delivery_mode}\0{attempt_number}\0{started_at}\0{completed_at}".encode("utf-8")
        ).hexdigest()[:32]
        attempt_id = f"attempt_{identity}"
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM routes WHERE id=?", (route_id,)).fetchone() is None:
                raise KeyError(route_id)
            cursor = db.execute(
                """INSERT INTO destination_delivery_attempts(
                attempt_id,route_id,profile_id,adapter,requested_mode,actual_delivery_mode,status,attempt_number,
                http_status,request_id,destination_object_id,external_ref,fallback_reason,error,response_metadata_json,
                started_at,completed_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(attempt_id) DO UPDATE SET status=excluded.status,http_status=excluded.http_status,
                request_id=excluded.request_id,destination_object_id=excluded.destination_object_id,
                external_ref=excluded.external_ref,fallback_reason=excluded.fallback_reason,error=excluded.error,
                response_metadata_json=excluded.response_metadata_json,completed_at=excluded.completed_at""",
                (
                    attempt_id, route_id, profile_id, adapter, requested_mode, actual_delivery_mode, status,
                    int(attempt_number), int(http_status) if http_status is not None else None, safe_request_id,
                    safe_destination_id, safe_external_ref, safe_fallback, safe_error,
                    json.dumps(safe_metadata, ensure_ascii=False, sort_keys=True), started_at, completed_at,
                ),
            )
            row = db.execute("SELECT id FROM destination_delivery_attempts WHERE attempt_id=?", (attempt_id,)).fetchone()
        return int(row["id"])

    def delivery_attempts(self, route_id: int | None = None, limit: int = 200) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        with self.connection() as db:
            if route_id is None:
                rows = db.execute("SELECT * FROM destination_delivery_attempts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            else:
                rows = db.execute("SELECT * FROM destination_delivery_attempts WHERE route_id=? ORDER BY id DESC LIMIT ?", (route_id, limit)).fetchall()
        result = []
        for row in rows:
            value = dict(row)
            value["response_metadata"] = json.loads(value.pop("response_metadata_json"))
            result.append(value)
        return result

    def latest_delivery_attempt(self, route_id: int) -> dict[str, Any] | None:
        attempts = self.delivery_attempts(route_id, limit=1)
        return attempts[0] if attempts else None

    def record_profile_health(
        self, profile_id: str, adapter: str, status: str, credential_available: bool, detail: object, checked_at: str
    ) -> int:
        if not all(isinstance(value, str) and value and len(value) <= 160 for value in (profile_id, adapter, status)):
            raise StoreError("Profile health fields are invalid")
        with self.transaction() as db:
            cursor = db.execute(
                "INSERT INTO profile_health_observations(profile_id,adapter,status,credential_available,detail,checked_at) VALUES(?,?,?,?,?,?)",
                (profile_id, adapter, status, int(bool(credential_available)), self._safe_text(detail), checked_at),
            )
            return int(cursor.lastrowid)

    def latest_profile_health(self) -> dict[str, dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute(
                """SELECT h.* FROM profile_health_observations h JOIN (
                SELECT profile_id,MAX(id) AS id FROM profile_health_observations GROUP BY profile_id
                ) latest ON latest.id=h.id ORDER BY h.profile_id"""
            ).fetchall()
        return {str(row["profile_id"]): dict(row) for row in rows}

    def record_stage_timing(self, capture_id: str, stage: str, duration_ms: float, created_at: str, *, provider: str | None = None) -> int:
        if not isinstance(stage, str) or not stage or len(stage) > 80:
            raise StoreError("Stage timing name is invalid")
        if duration_ms < 0:
            raise StoreError("Stage duration cannot be negative")
        with self.transaction() as db:
            cursor = db.execute(
                "INSERT INTO capture_stage_timings(capture_id,stage,provider,duration_ms,created_at) VALUES(?,?,?,?,?)",
                (capture_id, stage, self._safe_text(provider, maximum=80), float(duration_ms), created_at),
            )
            return int(cursor.lastrowid)

    def latest_stage_timings(self, capture_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        with self.connection() as db:
            if capture_id is None:
                rows = db.execute("SELECT * FROM capture_stage_timings ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            else:
                rows = db.execute("SELECT * FROM capture_stage_timings WHERE capture_id=? ORDER BY id DESC LIMIT ?", (capture_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def record_acceptance_run(self, run_id: str, corpus_identity: str, case_count: int, report: dict[str, Any], created_at: str) -> None:
        if not run_id.startswith("acceptance_") or len(run_id) > 100 or case_count < 0:
            raise StoreError("Acceptance run identity is invalid")
        cases = report.get("cases")
        if not isinstance(cases, list) or len(cases) > 64:
            raise StoreError("Acceptance report case evidence exceeds the explicit limit")
        included_count = sum(
            1 for case in cases if isinstance(case, dict) and not case.get("excluded", False)
        )
        if included_count != case_count:
            raise StoreError("Acceptance report case evidence does not match its aggregate count")
        safe_report = self._safe_metadata(
            report, maximum_bytes=256 * 1024, maximum_depth=8
        )
        if safe_report != report:
            raise StoreError("Acceptance report cannot be persisted without truncation or redaction")
        with self.transaction() as db:
            db.execute(
                """INSERT INTO acceptance_runs(run_id,corpus_identity,case_count,report_json,created_at)
                VALUES(?,?,?,?,?) ON CONFLICT(run_id) DO UPDATE SET report_json=excluded.report_json,created_at=excluded.created_at""",
                (run_id, self._safe_text(corpus_identity, maximum=128), int(case_count), json.dumps(safe_report, ensure_ascii=False, sort_keys=True), created_at),
            )

    def latest_acceptance(self) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM acceptance_runs ORDER BY created_at DESC,run_id DESC LIMIT 1").fetchone()
        if row is None:
            return None
        result = dict(row)
        result["report"] = json.loads(result.pop("report_json"))
        return result

    def record_benchmark_run(
        self, run_id: str, corpus_identity: str, configuration_fingerprint: str, case_count: int,
        created_at: str, provider_results: list[dict[str, Any]], case_summaries: list[dict[str, Any]],
    ) -> None:
        if not run_id.startswith("bench_") or len(run_id) > 100 or case_count < 0:
            raise StoreError("Benchmark run identity is invalid")
        with self.transaction() as db:
            db.execute(
                "INSERT INTO benchmark_runs(run_id,corpus_identity,configuration_fingerprint,case_count,created_at) VALUES(?,?,?,?,?)",
                (run_id, self._safe_text(corpus_identity, maximum=128), self._safe_text(configuration_fingerprint, maximum=128), int(case_count), created_at),
            )
            for result in provider_results:
                db.execute(
                    """INSERT INTO benchmark_provider_results(run_id,provider_id,provider_version,available,metrics_json,timing_json,failures_json)
                    VALUES(?,?,?,?,?,?,?)""",
                    (
                        run_id, self._safe_text(result.get("provider_id"), maximum=80), self._safe_text(result.get("provider_version"), maximum=160),
                        int(bool(result.get("available"))), json.dumps(self._safe_metadata(result.get("metrics", {}), maximum_bytes=64 * 1024), sort_keys=True),
                        json.dumps(self._safe_metadata(result.get("timing", {}), maximum_bytes=32 * 1024), sort_keys=True),
                        json.dumps(self._safe_metadata(result.get("failures", {}), maximum_bytes=32 * 1024), sort_keys=True),
                    ),
                )
            for summary in case_summaries:
                db.execute(
                    "INSERT INTO benchmark_case_summaries(run_id,provider_id,case_id,metrics_json,failure_code) VALUES(?,?,?,?,?)",
                    (
                        run_id, self._safe_text(summary.get("provider_id"), maximum=80), self._safe_text(summary.get("case_id"), maximum=100),
                        json.dumps(self._safe_metadata(summary.get("metrics", {}), maximum_bytes=16 * 1024), sort_keys=True),
                        self._safe_text(summary.get("failure_code"), maximum=120),
                    ),
                )

    def benchmark_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        with self.connection() as db:
            rows = db.execute("SELECT * FROM benchmark_runs ORDER BY created_at DESC,run_id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def benchmark_report(self, run_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            run = db.execute("SELECT * FROM benchmark_runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                return None
            providers = db.execute("SELECT * FROM benchmark_provider_results WHERE run_id=? ORDER BY provider_id", (run_id,)).fetchall()
            cases = db.execute("SELECT * FROM benchmark_case_summaries WHERE run_id=? ORDER BY provider_id,case_id", (run_id,)).fetchall()
        result = dict(run)
        result["providers"] = []
        for row in providers:
            value = dict(row)
            value["metrics"] = json.loads(value.pop("metrics_json"))
            value["timing"] = json.loads(value.pop("timing_json"))
            value["failures"] = json.loads(value.pop("failures_json"))
            result["providers"].append(value)
        result["cases"] = []
        for row in cases:
            value = dict(row)
            value["metrics"] = json.loads(value.pop("metrics_json"))
            result["cases"].append(value)
        return result

    def status(self) -> dict[str, Any]:
        with self.connection() as db:
            capture_counts = {
                row["status"]: row["count"]
                for row in db.execute(
                    "SELECT status, COUNT(*) AS count FROM captures GROUP BY status"
                )
            }
            object_counts = {
                row["status"]: row["count"]
                for row in db.execute(
                    "SELECT status, COUNT(*) AS count FROM note_objects GROUP BY status"
                )
            }
            route_counts = {
                row["status"]: row["count"]
                for row in db.execute(
                    "SELECT status, COUNT(*) AS count FROM routes WHERE is_active=1 GROUP BY status"
                )
            }
        return {
            "captures": capture_counts,
            "objects": object_counts,
            "routes": route_counts,
            "integrity": self.integrity(),
        }

    @staticmethod
    def _decode_extraction(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["metadata"] = json.loads(result.pop("metadata_json"))
        return result

    @staticmethod
    def _decode_object(row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["payload"] = json.loads(result.pop("payload_json"))
        return result
