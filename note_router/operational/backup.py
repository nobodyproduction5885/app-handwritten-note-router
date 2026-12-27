from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Callable
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import zipfile

from .config import OperationalConfig, validate_rules
from .destinations import (
    DEFAULT_DESTINATION_PROFILES,
    validate_destination_profiles,
    write_destination_profiles,
)
from .lock import ProcessLock
from .providers import DEFAULT_PROVIDER_PROFILES, validate_provider_profiles, write_provider_profiles
from .store import OperationalStore


class BackupError(RuntimeError):
    pass


MAX_ENTRIES = 10000
MAX_ENTRY_BYTES = 256 * 1024 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
_BASE_ARCHIVE_MEMBERS = {"runtime/note_router.db", "runtime/routing_rules.json"}
_PROFILE_ARCHIVE_MEMBERS = {
    "runtime/destination_profiles.json",
    "runtime/provider_profiles.json",
}
_WINDOWS_DEVICE_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
_LEGACY_PRESERVED_TABLES = (
    "metadata", "captures", "extractions", "note_objects", "routes", "corrections",
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_link(path: Path) -> bool:
    if path.is_symlink():
        return True
    attributes = getattr(path.lstat(), "st_file_attributes", 0)
    return bool(attributes & getattr(__import__("stat"), "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _safe_name(name: str) -> bool:
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or name.startswith(("/", "\\"))
        or "\\" in name
        or "\x00" in name
        or ".." in path.parts
    ):
        return False
    raw_parts = name.split("/")
    if any(not part or part in {".", ".."} or ":" in part for part in raw_parts):
        return False
    for part in raw_parts:
        # Windows ignores trailing dots/spaces and treats reserved device stems as devices even
        # when an extension is present (for example, ``NUL.txt``). Reject both spellings so an
        # archive verified on one platform cannot become unsafe when restored on another.
        canonical = part.rstrip(" .")
        if canonical != part or canonical.split(".", 1)[0].upper() in _WINDOWS_DEVICE_NAMES:
            return False
    return True


def _validate_schema_v3_existing(path: Path) -> dict[str, Any]:
    """Validate the immutable v0.2 schema-v3 contract without migrating or writing it."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise BackupError("Schema-v3 database snapshot is missing")
    db = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=10.0)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA foreign_keys=ON")
        OperationalStore._validate_schema_contract(
            db, require_version=True, schema_version=3
        )
        quick = db.execute("PRAGMA quick_check").fetchone()[0]
        violations = list(db.execute("PRAGMA foreign_key_check"))
        duplicates = list(db.execute(
            "SELECT object_id,COUNT(*) AS count FROM routes WHERE is_active=1 "
            "GROUP BY object_id HAVING COUNT(*)>1"
        ))
        if quick != "ok" or violations or duplicates:
            raise BackupError(
                f"Schema-v3 database integrity failed: {quick}; "
                f"foreign keys={len(violations)}; multiple active routes={len(duplicates)}"
            )
        return {"ok": True, "schema_version": 3}
    finally:
        db.close()


def _legacy_application_fingerprint(path: Path) -> str:
    """Hash every preserved schema-v3 row to prove additive staged migration."""
    digest = hashlib.sha256()
    resolved = Path(path).resolve()
    db = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=10.0)
    try:
        for table in _LEGACY_PRESERVED_TABLES:
            columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
            digest.update(json.dumps([table, columns], separators=(",", ":")).encode("utf-8"))
            query = f"SELECT * FROM {table} ORDER BY rowid"
            if table == "metadata":
                query = "SELECT * FROM metadata WHERE key!='schema_version' ORDER BY rowid"
            for row in db.execute(query):
                encoded = json.dumps(list(row), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
    finally:
        db.close()
    return digest.hexdigest()


def create_backup(
    config: OperationalConfig,
    target: Path,
    *,
    lock_acquired: bool = False,
    failure_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if lock_acquired:
        return _create_backup(config, target, failure_hook=failure_hook)
    with ProcessLock(config.lock_path):
        return _create_backup(config, target, failure_hook=failure_hook)


def _create_backup(config: OperationalConfig, target: Path, *, failure_hook=None) -> dict[str, Any]:
    target = Path(target).resolve()
    if target.exists():
        raise BackupError("Backup destination already exists")
    if config.data_dir.resolve() == target or config.data_dir.resolve() in target.parents:
        raise BackupError("Backup destination must be outside the active runtime")
    for required in (config.database_path, config.rules_path, config.destination_profiles_path,
                     config.provider_profiles_path, config.originals_dir, config.processed_dir,
                     config.outbox_dir):
        if not required.exists():
            raise BackupError(f"Active runtime is incomplete: {required.name}")
        if _is_link(required):
            raise BackupError(f"Runtime root is a link or reparse point: {required.name}")
    for required in (config.database_path,config.rules_path,config.destination_profiles_path,config.provider_profiles_path):
        resolved=required.resolve(); root=config.data_dir.resolve()
        if not required.is_file() or (resolved!=root and root not in resolved.parents):
            raise BackupError(f"Runtime root file is unsafe: {required.name}")
    try:
        store=OperationalStore(config.database_path)
    except Exception as exc:
        raise BackupError(f"Runtime database schema validation failed: {exc}") from exc
    integrity=store.integrity()
    if not integrity["ok"]:
        raise BackupError("Runtime database failed integrity checks")
    validate_rules(json.loads(config.rules_path.read_text(encoding="utf-8")))
    validate_destination_profiles(json.loads(config.destination_profiles_path.read_text(encoding="utf-8")))
    validate_provider_profiles(json.loads(config.provider_profiles_path.read_text(encoding="utf-8")))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        root = Path(temporary)
        snapshot = root / "runtime" / "note_router.db"
        snapshot.parent.mkdir(parents=True)
        candidates = [
            (config.rules_path, "runtime/routing_rules.json"),
            (config.destination_profiles_path, "runtime/destination_profiles.json"),
            (config.provider_profiles_path, "runtime/provider_profiles.json"),
        ]
        transcription_dir=config.data_dir/"transcriptions"
        roots=[(config.originals_dir,"runtime/originals"),(config.processed_dir,"runtime/processed"),
               (config.outbox_dir,"runtime/outbox")]
        if transcription_dir.exists():
            if _is_link(transcription_dir) or not transcription_dir.is_dir():
                raise BackupError("Transcription root is a link, reparse point, or non-directory")
            roots.append((transcription_dir,"runtime/transcriptions"))
        for directory, prefix in roots:
            approved = directory.resolve()
            for path in sorted(directory.rglob("*")):
                if _is_link(path):
                    raise BackupError(f"Runtime tree contains a link or reparse point: {path.name}")
                if path.is_file():
                    resolved = path.resolve()
                    if resolved != approved and approved not in resolved.parents:
                        raise BackupError("Runtime artifact escaped its approved root")
                    candidates.append((path, f"{prefix}/{path.relative_to(directory).as_posix()}"))
        if len(candidates) + 1 > MAX_ENTRIES:
            raise BackupError("Backup contains too many entries")
        sizes = {path: path.stat().st_size for path, _ in candidates}
        if any(size > MAX_ENTRY_BYTES for size in sizes.values()) or sum(sizes.values()) > MAX_TOTAL_BYTES:
            raise BackupError("Runtime artifacts exceed backup safety bounds")
        if failure_hook:
            failure_hook("after_preflight")
        source = sqlite3.connect(config.database_path)
        destination = sqlite3.connect(snapshot)
        try:
            source.backup(destination)
        finally:
            destination.close(); source.close()
        candidates.append((snapshot, "runtime/note_router.db"))
        sizes[snapshot] = snapshot.stat().st_size
        if sizes[snapshot] > MAX_ENTRY_BYTES or sum(sizes.values()) > MAX_TOTAL_BYTES:
            raise BackupError("SQLite snapshot exceeds backup safety bounds")
        entries = []
        staged = root / "backup.zip"
        with zipfile.ZipFile(staged, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for source_path, archive_path in candidates:
                before = source_path.stat()
                digest = hashlib.sha256(); total = 0
                with source_path.open("rb") as reader, archive.open(archive_path, "w") as writer:
                    while chunk := reader.read(1024 * 1024):
                        total += len(chunk)
                        if total > MAX_ENTRY_BYTES:
                            raise BackupError("Runtime artifact grew beyond backup bounds")
                        digest.update(chunk); writer.write(chunk)
                after = source_path.stat()
                if total != sizes[source_path] or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise BackupError(f"Runtime artifact changed during backup: {source_path.name}")
                entries.append({"path": archive_path, "sha256": digest.hexdigest(), "bytes": total})
            manifest = {"schema_version": 1, "encrypted": False, "entries": entries}
            archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        if failure_hook:
            failure_hook("before_verify")
        result = verify_backup(staged)
        try:
            os.link(staged,target)
        except FileExistsError as exc:
            raise BackupError("Backup destination appeared during publication") from exc
        result["path"] = str(target)
        return result


def verify_backup(path: Path) -> dict[str, Any]:
    path = Path(path).resolve()
    try:
        archive_context = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise BackupError("Backup archive is missing or malformed") from exc
    with archive_context as archive:
        names = archive.namelist()
        infos = archive.infolist()
        if len(infos) > MAX_ENTRIES or any(item.file_size > MAX_ENTRY_BYTES for item in infos) or sum(item.file_size for item in infos) > MAX_TOTAL_BYTES:
            raise BackupError("Archive exceeds safety bounds")
        if len(names) != len(set(names)) or any(not _safe_name(name) for name in names):
            raise BackupError("Archive contains duplicate or unsafe paths")
        try:
            manifest = json.loads(archive.read("manifest.json"))
        except (KeyError, UnicodeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
            raise BackupError("Backup manifest is missing or malformed") from exc
        if (not isinstance(manifest, dict)
                or set(manifest) != {"schema_version", "encrypted", "entries"}
                or manifest["schema_version"] != 1 or manifest["encrypted"] is not False
                or not isinstance(manifest["entries"],list)):
            raise BackupError("Unsupported backup manifest")
        for entry in manifest["entries"]:
            if (not isinstance(entry,dict) or set(entry)!={"path","sha256","bytes"}
                    or not isinstance(entry["path"],str) or not _safe_name(entry["path"])
                    or not entry["path"].startswith("runtime/")
                    or not isinstance(entry["sha256"],str) or len(entry["sha256"])!=64
                    or any(ch not in "0123456789abcdef" for ch in entry["sha256"])
                    or not isinstance(entry["bytes"],int) or isinstance(entry["bytes"],bool)
                    or entry["bytes"]<0 or entry["bytes"]>MAX_ENTRY_BYTES):
                raise BackupError("Manifest contains a malformed entry")
        expected = {entry["path"]: entry for entry in manifest["entries"]}
        if len(expected) != len(manifest["entries"]):
            raise BackupError("Manifest contains duplicate paths")
        allowed_exact = _BASE_ARCHIVE_MEMBERS | _PROFILE_ARCHIVE_MEMBERS
        allowed_prefix=("runtime/originals/","runtime/processed/","runtime/outbox/","runtime/transcriptions/")
        if any(name not in allowed_exact and not name.startswith(allowed_prefix) for name in expected):
            raise BackupError("Manifest contains an unknown archive root")
        missing_base = _BASE_ARCHIVE_MEMBERS - set(expected)
        if missing_base:
            raise BackupError(
                f"Backup is missing required member: {sorted(missing_base)[0]}"
            )
        profile_members = _PROFILE_ARCHIVE_MEMBERS & set(expected)
        if profile_members not in (set(), _PROFILE_ARCHIVE_MEMBERS):
            raise BackupError("Backup mixes v0.2 and v0.3 profile members")
        database_schema_version = 3 if not profile_members else 4
        if set(names) != set(expected) | {"manifest.json"}:
            raise BackupError("Archive and manifest entries differ")
        for name, entry in expected.items():
            if not _safe_name(name):
                raise BackupError("Manifest contains unsafe path")
            digest = hashlib.sha256(); total = 0
            try:
                with archive.open(name) as handle:
                    while chunk := handle.read(1024 * 1024):
                        total += len(chunk); digest.update(chunk)
            except (KeyError, OSError, zipfile.BadZipFile) as exc:
                raise BackupError(f"Backup entry is missing or malformed: {name}") from exc
            if total != entry["bytes"] or digest.hexdigest() != entry["sha256"]:
                raise BackupError(f"Backup entry failed verification: {name}")
        try:
            validate_rules(json.loads(archive.read("runtime/routing_rules.json")))
            if database_schema_version == 4:
                validate_destination_profiles(json.loads(archive.read("runtime/destination_profiles.json")))
                validate_provider_profiles(json.loads(archive.read("runtime/provider_profiles.json")))
        except (KeyError, UnicodeError, json.JSONDecodeError, ValueError, RuntimeError) as exc:
            raise BackupError(f"Backup configuration failed validation: {exc}") from exc
        with tempfile.TemporaryDirectory() as temporary:
            db_path = Path(temporary) / "snapshot.db"
            db_path.write_bytes(archive.read("runtime/note_router.db"))
            try:
                if database_schema_version == 3:
                    _validate_schema_v3_existing(db_path)
                else:
                    OperationalStore.validate_existing(db_path)
            except Exception as exc:
                raise BackupError(f"SQLite snapshot failed exact schema validation: {exc}") from exc
    return {
        "path": str(path), "entries": len(expected), "encrypted": False, "valid": True,
        "database_schema_version": database_schema_version,
        "archive_generation": "v0.2" if database_schema_version == 3 else "v0.3",
    }


def restore_backup(path: Path, destination: Path) -> dict[str, Any]:
    source = Path(path).resolve()
    destination = Path(destination).resolve()
    if destination.exists():
        raise BackupError("Restore destination must not exist")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.restore-", dir=destination.parent))
    try:
        # Verify and extract one private copy, not two independent opens of the caller's mutable
        # pathname. Otherwise an atomic replacement between verification and extraction could
        # apply the wrong archive-generation migration and silently replace restored profiles.
        pinned_archive = temporary / ".verified-source-backup.zip"
        try:
            with source.open("rb") as source_handle, pinned_archive.open("xb") as pinned_handle:
                shutil.copyfileobj(source_handle, pinned_handle, length=1024 * 1024)
                pinned_handle.flush()
                os.fsync(pinned_handle.fileno())
        except OSError as exc:
            raise BackupError("Backup archive could not be pinned for restore") from exc
        verification = verify_backup(pinned_archive)
        staging_root = temporary.resolve()
        with zipfile.ZipFile(pinned_archive) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            for entry in manifest["entries"]:
                relative = PurePosixPath(entry["path"])
                parts = relative.parts[1:] if relative.parts[0] == "runtime" else relative.parts
                try:
                    target = temporary.joinpath(*parts).resolve(strict=False)
                except OSError as exc:
                    raise BackupError(
                        f"Backup entry has an unsafe restore path: {entry['path']}"
                    ) from exc
                if target == staging_root or staging_root not in target.parents:
                    raise BackupError(
                        f"Backup entry escaped the staged restore: {entry['path']}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(entry["path"]))
        pinned_archive.unlink()
        db_path = temporary / "note_router.db"
        staged_config = OperationalConfig.from_paths(
            temporary, temporary / "inbox", stable_seconds=0
        )
        if verification["database_schema_version"] == 3:
            try:
                before = _legacy_application_fingerprint(db_path)
                migrated = OperationalStore(db_path)
                migrated_integrity = migrated.integrity()
                if not migrated_integrity["ok"] or migrated_integrity["schema_version"] != 4:
                    raise BackupError("Staged schema-v3 migration failed integrity validation")
                after = _legacy_application_fingerprint(db_path)
                if before != after:
                    raise BackupError("Staged schema-v3 migration changed legacy application rows")
                write_destination_profiles(
                    staged_config.destination_profiles_path, DEFAULT_DESTINATION_PROFILES
                )
                write_provider_profiles(
                    staged_config.provider_profiles_path, DEFAULT_PROVIDER_PROFILES
                )
            except BackupError:
                raise
            except Exception as exc:
                raise BackupError(f"Staged schema-v3 migration failed: {exc}") from exc
        try:
            OperationalStore.validate_existing(db_path)
        except Exception as exc:
            raise BackupError(f"Restored SQLite snapshot failed exact schema validation: {exc}") from exc
        from .pipeline import OperationalRouter

        staged_router = OperationalRouter(staged_config)
        db = sqlite3.connect(db_path)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT id,sha256,managed_path,processed_path,processed_sha256 FROM captures").fetchall()
            for row in rows:
                managed = destination / "originals" / Path(row["managed_path"]).name
                staged_managed = temporary / "originals" / managed.name
                if not staged_managed.is_file() or _digest(staged_managed.read_bytes()) != row["sha256"]:
                    raise BackupError(f"Managed source failed restore verification: {row['id']}")
                processed = None
                if row["processed_path"]:
                    processed = destination / "processed" / Path(row["processed_path"]).name
                    staged_processed = temporary / "processed" / processed.name
                    if not staged_processed.is_file():
                        raise BackupError(f"Processed derivative is missing: {row['id']}")
                    if row["processed_sha256"] and _digest(staged_processed.read_bytes()) != row["processed_sha256"]:
                        raise BackupError(f"Processed derivative failed restore verification: {row['id']}")
                db.execute("UPDATE captures SET managed_path=?,processed_path=? WHERE id=?",
                           (str(managed), str(processed) if processed else None, row["id"]))
            route_rows = db.execute("""
                SELECT r.*,o.capture_id,o.kind,o.title,o.content,
                       o.confidence AS object_confidence,o.payload_json
                FROM routes r JOIN note_objects o ON o.id=r.object_id
                WHERE r.external_ref IS NOT NULL ORDER BY r.id
            """).fetchall()
            supported = {"planner_buckets", "prompt_vault", "knowledge", "unrouted"}
            final_outbox = destination / "outbox"
            for raw_route in route_rows:
                route = dict(raw_route)
                route["payload"] = json.loads(route.pop("payload_json"))
                adapter = str(route["destination"])
                if adapter not in supported:
                    raise BackupError(
                        f"Route {route['id']} has an unsupported external reference adapter"
                    )
                external_ref = str(route["external_ref"])
                if external_ref.startswith("prompt-vault:"):
                    import uuid
                    try:
                        uuid.UUID(external_ref.split(":", 1)[1])
                    except (ValueError, IndexError) as exc:
                        raise BackupError(f"Route {route['id']} has an unsafe Prompt Vault reference") from exc
                    if route["artifact_sha256"]:
                        raise BackupError(f"Route {route['id']} direct Prompt Vault reference has an artifact checksum")
                    continue
                if external_ref.startswith("planner-handoff:"):
                    delivery = external_ref.split(":", 1)[1]
                    if delivery != route["delivery_id"] or not delivery.startswith("delivery_"):
                        raise BackupError(f"Route {route['id']} has an unsafe Planner handoff reference")
                    if route["artifact_sha256"]:
                        raise BackupError(f"Route {route['id']} Planner handoff reference has an artifact checksum")
                    continue
                staged_artifact, canonical = staged_router._artifact_for(
                    route, outbox_dir=temporary / "outbox"
                )
                final_artifact, _ = staged_router._artifact_for(
                    route, outbox_dir=final_outbox
                )
                old_reference = Path(external_ref)
                if (not old_reference.is_absolute()
                        or old_reference.name != staged_artifact.name
                        or old_reference.parent.name != adapter
                        or old_reference.parent.parent.name != "outbox"):
                    raise BackupError(f"Route {route['id']} has an unknown or unsafe external reference")
                final_resolved = final_artifact.resolve()
                final_root = final_outbox.resolve()
                if final_resolved != final_root and final_root not in final_resolved.parents:
                    raise BackupError(f"Route {route['id']} escaped the restored outbox")
                if not staged_artifact.is_file():
                    raise BackupError(f"Route artifact is missing during restore: {route['id']}")
                artifact_bytes = staged_artifact.read_bytes()
                artifact_sha = _digest(artifact_bytes)
                canonical_sha = _digest(canonical)
                if (not route["artifact_sha256"]
                        or artifact_sha != route["artifact_sha256"]
                        or canonical_sha != route["artifact_sha256"]
                        or artifact_bytes != canonical):
                    raise BackupError(f"Route artifact failed canonical verification: {route['id']}")
                db.execute(
                    "UPDATE routes SET external_ref=? WHERE id=?",
                    (str(final_artifact), route["id"]),
                )
            quick = db.execute("PRAGMA quick_check").fetchone()[0]
            foreign = list(db.execute("PRAGMA foreign_key_check"))
            if quick != "ok" or foreign:
                raise BackupError("Rebased SQLite snapshot failed integrity checks")
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
        try:
            OperationalStore.validate_existing(db_path)
        except Exception as exc:
            raise BackupError(f"Rebased SQLite snapshot failed exact schema validation: {exc}") from exc
        verification_router = OperationalRouter(
            OperationalConfig.from_paths(temporary, temporary / "inbox", stable_seconds=0)
        )
        inconsistencies = verification_router.delivery_inconsistencies(
            artifact_outbox=temporary / "outbox",
            reference_outbox=destination / "outbox",
        )
        if inconsistencies:
            raise BackupError(
                f"Restored runtime has {len(inconsistencies)} delivery inconsistencies"
            )
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "destination": str(destination), "verified": True,
        "source_database_schema_version": verification["database_schema_version"],
        "migrated": verification["database_schema_version"] == 3,
    }
