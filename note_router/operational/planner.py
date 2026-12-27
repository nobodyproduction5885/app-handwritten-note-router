from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json
import os
import re
import stat
import tempfile

from .adapters.base import DeliveryResult, DestinationDeliveryError
from .destinations import DestinationProfile


class PlannerContractError(ValueError):
    pass


PLANNER_CONTRACT_REPOSITORY = "example/app-planner-buckets"
PLANNER_CONTRACT_SHA = "unconfigured"
_TAG_CLEAN = re.compile(r"[^a-z0-9 _-]+")
_MAX_OWNER_MARKER_BYTES = 16 * 1024


def validate_planner_data(value: dict[str, Any]) -> dict[str, Any]:
    if set(value) != {"version","projects","buckets","tasks","templates","templateDefinitions"} or value["version"] != 2:
        raise PlannerContractError("Invalid PlannerDataV2 envelope")
    required = {
        "projects": {"id","name","description","priority","pinned","createdAt","updatedAt"},
        "buckets": {"id","projectId","name","description","templateDefinitionId","priority","pinned","createdAt","updatedAt"},
        "tasks": {"id","projectId","bucketId","title","description","priority","resourceTags","pinned","completed","archivedAt","createdAt","updatedAt"},
    }
    all_ids: set[str] = set()
    for group in ("projects","buckets","tasks","templates","templateDefinitions"):
        if not isinstance(value[group], list):
            raise PlannerContractError(f"{group} must be an array")
        for item in value[group]:
            if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
                raise PlannerContractError(f"Invalid {group} entity")
            if item["id"] in all_ids:
                raise PlannerContractError("IDs must be unique across all entity types")
            all_ids.add(item["id"])
            if group in required and set(item) != required[group]:
                raise PlannerContractError(f"Invalid {group} fields")
            if group in required and (type(item["priority"]) is not int or item["priority"] not in range(4)):
                raise PlannerContractError("priority must be integer 0..3")
    projects = {item["id"] for item in value["projects"]}
    buckets = {item["id"]: item for item in value["buckets"]}
    for bucket in buckets.values():
        if bucket["projectId"] not in projects:
            raise PlannerContractError("Orphan bucket")
    for task in value["tasks"]:
        if task["projectId"] not in projects:
            raise PlannerContractError("Orphan task")
        if task["bucketId"] is not None:
            bucket = buckets.get(task["bucketId"])
            if bucket is None or bucket["projectId"] != task["projectId"]:
                raise PlannerContractError("Invalid cross-project bucket reference")
        tags = task["resourceTags"]
        if tags != sorted(set(tags)) or any(not isinstance(tag, str) or not tag or tag != tag.strip().lower() for tag in tags):
            raise PlannerContractError("resourceTags must be lowercase, nonempty, unique, and sorted")
    return value


def normalize_resource_tags(value: object) -> list[str]:
    """Convert route tags to the strict PlannerDataV2 tag subset deterministically."""
    if not isinstance(value, (list, tuple, set)):
        return []
    tags = []
    for raw in value:
        candidate = _TAG_CLEAN.sub("", str(raw).strip().lower())
        candidate = re.sub(r"\s+", " ", candidate).strip(" _-")[:80]
        if candidate:
            tags.append(candidate)
    return sorted(set(tags))


def build_planner_bundle(routes: list[dict[str, Any]]) -> dict[str, Any]:
    """Create a deterministic, strict PlannerDataV2 bundle from active delivery routes."""
    project_id = "note-router"
    fallback = "1970-01-01T00:00:00+00:00"
    project_created = min((str(route["created_at"]) for route in routes), default=fallback)
    project_updated = max((str(route.get("updated_at", route["created_at"])) for route in routes), default=project_created)
    bucket_keys = sorted({str(route["route_key"]) for route in routes})
    buckets = [{
        "id": "bucket_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16],
        "projectId": project_id,
        "name": key,
        "description": f"Routes mapped from {key}",
        "templateDefinitionId": None,
        "priority": 1,
        "pinned": False,
        "createdAt": min(str(route["created_at"]) for route in routes if str(route["route_key"]) == key),
        "updatedAt": max(str(route.get("updated_at", route["created_at"])) for route in routes if str(route["route_key"]) == key),
    } for key in bucket_keys]
    bucket_by_key = {item["name"]: item["id"] for item in buckets}
    tasks = []
    for route in sorted(routes, key=lambda item: str(item["delivery_id"])):
        tags = normalize_resource_tags(route.get("payload", {}).get("tags", []))
        tasks.append({
            "id": "task_" + hashlib.sha256(str(route["delivery_id"]).encode("utf-8")).hexdigest()[:20],
            "projectId": project_id,
            "bucketId": bucket_by_key.get(str(route["route_key"])),
            "title": str(route["title"])[:240],
            "description": str(route["content"]) + (
                f"\n\nProvenance: capture={route['capture_id']} object={route['object_id']} delivery={route['delivery_id']}"
            ),
            "priority": 1,
            "resourceTags": tags,
            "pinned": False,
            "completed": False,
            "archivedAt": None,
            "createdAt": route["created_at"],
            "updatedAt": route.get("updated_at", route["created_at"]),
        })
    return validate_planner_data({
        "version": 2,
        "projects": [{
            "id": project_id,
            "name": "Note Router",
            "description": "Tasks routed from preserved handwritten notes",
            "priority": 1,
            "pinned": False,
            "createdAt": project_created,
            "updatedAt": project_updated,
        }],
        "buckets": buckets,
        "tasks": tasks,
        "templates": [],
        "templateDefinitions": [],
    })


def _unsafe_path(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _assert_safe_directory_ancestors(path: Path) -> None:
    cursor = path
    while True:
        if cursor.exists() or cursor.is_symlink():
            if _unsafe_path(cursor) or not cursor.is_dir():
                raise PlannerContractError("Planner handoff path contains an unsafe ancestor")
        if cursor.parent == cursor:
            return
        cursor = cursor.parent


def _verified_bytes(path: Path, maximum: int, context: str) -> bytes:
    if _unsafe_path(path) or not path.is_file():
        raise PlannerContractError(f"{context} is unsafe")
    before = path.stat()
    identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    if before.st_size > maximum:
        raise PlannerContractError(f"{context} exceeds its size limit")
    data = bytearray()
    with path.open("rb") as handle:
        while chunk := handle.read(min(8192, maximum + 1 - len(data))):
            data.extend(chunk)
            if len(data) > maximum:
                raise PlannerContractError(f"{context} exceeds its size limit")
    after = path.stat()
    if (
        identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        or len(data) != before.st_size
        or _unsafe_path(path)
    ):
        raise PlannerContractError(f"{context} changed while it was read")
    return bytes(data)


def _verified_sha256(path: Path, expected_size: int) -> str:
    if _unsafe_path(path) or not path.is_file():
        raise PlannerContractError("Planner handoff delivery target is unsafe")
    before = path.stat()
    identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    if before.st_size != expected_size:
        raise PlannerContractError("Planner handoff delivery conflicts with existing bytes")
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            total += len(chunk)
            if total > expected_size:
                raise PlannerContractError("Planner handoff delivery conflicts with existing bytes")
            digest.update(chunk)
    after = path.stat()
    if (
        identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        or total != expected_size
        or _unsafe_path(path)
    ):
        raise PlannerContractError("Planner handoff delivery changed during verification")
    return digest.hexdigest()


def _atomic_conflict_write(path: Path, data: bytes) -> str:
    """Create an owned per-delivery file or prove existing bytes are identical."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_safe_directory_ancestors(path.parent)
    expected = hashlib.sha256(data).hexdigest()
    if path.exists():
        actual = _verified_sha256(path, len(data))
        if actual != expected:
            raise PlannerContractError("Planner handoff delivery conflicts with existing bytes")
        return actual
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data); handle.flush(); os.fsync(handle.fileno())
        try:
            _assert_safe_directory_ancestors(path.parent)
            os.link(temporary, path)
        except FileExistsError:
            actual = _verified_sha256(path, len(data))
            if actual != expected:
                raise PlannerContractError("Planner handoff delivery conflicts with existing bytes")
            return actual
    finally:
        temporary.unlink(missing_ok=True)
    return expected


def _atomic_replace_owned(path: Path, data: bytes) -> str:
    _assert_safe_directory_ancestors(path.parent)
    if path.exists() and (not path.is_file() or _unsafe_path(path)):
        raise PlannerContractError("Planner handoff aggregate target is unsafe")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data); handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


class PlannerHandoffAdapter:
    """Contract-pinned file handoff; it never touches Planner browser/WebView storage."""

    def __init__(self, profile: DestinationProfile, data_dir: Path) -> None:
        self.profile = profile
        self.data_dir = Path(data_dir).resolve()

    def handoff_dir(self) -> Path:
        raw = self.profile.handoff_dir
        if not raw:
            raise DestinationDeliveryError("Planner handoff directory is not configured", code="handoff_unconfigured")
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            raise DestinationDeliveryError("Planner handoff directory must be absolute", code="handoff_unsafe")
        normalized_raw = str(raw).replace("/", "\\")
        if normalized_raw.startswith(("\\\\", "\\?\\", "\\.\\")):
            raise DestinationDeliveryError("Planner handoff directory must be a local filesystem path", code="handoff_unsafe")
        try:
            _assert_safe_directory_ancestors(candidate)
            resolved = candidate.resolve()
        except (OSError, PlannerContractError) as exc:
            raise DestinationDeliveryError(
                "Planner handoff directory contains an unsafe or unavailable ancestor",
                code="handoff_unsafe",
            ) from exc
        if resolved == Path(resolved.anchor):
            raise DestinationDeliveryError("Planner handoff directory cannot be a filesystem root", code="handoff_unsafe")
        if (resolved == self.data_dir or self.data_dir in resolved.parents
                or resolved in self.data_dir.parents):
            raise DestinationDeliveryError("Planner handoff directory must not overlap the active runtime", code="handoff_unsafe")
        if any((parent / ".git").exists() for parent in (resolved, *resolved.parents)):
            raise DestinationDeliveryError("Planner handoff directory must be outside a source checkout", code="handoff_unsafe")
        if resolved.exists() and not resolved.is_dir():
            raise DestinationDeliveryError("Planner handoff directory is not a directory", code="handoff_unsafe")
        return resolved

    @staticmethod
    def _owner_path(root: Path) -> Path:
        return root / ".note-router-handoff-owner.json"

    def _owner_marker(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "system": "handwritten-note-router",
            "contract": "PlannerDataV2",
            "compatibility_sha": self.profile.compatibility_sha,
        }

    def _preflight_target(self, root: Path) -> None:
        try:
            if not root.exists():
                return
            _assert_safe_directory_ancestors(root)
            owner = self._owner_path(root)
            aggregate = root / "PlannerDataV2.json"
            if owner.exists() and (not owner.is_file() or _unsafe_path(owner)):
                raise PlannerContractError("Planner handoff ownership marker is unsafe")
            if aggregate.exists() and (not aggregate.is_file() or _unsafe_path(aggregate)):
                raise PlannerContractError("Planner handoff aggregate target is unsafe")
            if aggregate.exists() and not owner.exists():
                raise PlannerContractError("Planner handoff aggregate exists without router ownership marker")
            allowed = {owner.name, aggregate.name, "deliveries"}
            entries = list(root.iterdir())
            if not owner.exists() and entries:
                raise PlannerContractError("Planner handoff directory is nonempty and unowned")
            if any(entry.name not in allowed for entry in entries):
                raise PlannerContractError("Planner handoff directory contains unrelated entries")
            deliveries = root / "deliveries"
            if deliveries.exists() and (not deliveries.is_dir() or _unsafe_path(deliveries)):
                raise PlannerContractError("Planner handoff deliveries directory is unsafe")
            if owner.exists():
                try:
                    existing = json.loads(
                        _verified_bytes(
                            owner, _MAX_OWNER_MARKER_BYTES,
                            "Planner handoff ownership marker",
                        ).decode("utf-8")
                    )
                except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
                    raise PlannerContractError("Planner handoff ownership marker is malformed") from exc
                if existing != self._owner_marker():
                    raise PlannerContractError("Planner handoff ownership marker conflicts")
        except DestinationDeliveryError:
            raise
        except (OSError, PlannerContractError) as exc:
            raise DestinationDeliveryError(
                "Planner handoff target is unavailable, unsafe, or conflicts with existing state",
                code="handoff_conflict",
            ) from exc

    def _ensure_owned_aggregate(self, root: Path) -> None:
        self._preflight_target(root)
        root.mkdir(parents=True, exist_ok=True)
        try:
            _assert_safe_directory_ancestors(root)
        except (OSError, PlannerContractError) as exc:
            raise DestinationDeliveryError(
                "Planner handoff directory became unsafe during creation", code="handoff_unsafe"
            ) from exc
        owner = self._owner_path(root)
        if not owner.exists():
            bytes_ = (json.dumps(self._owner_marker(), sort_keys=True, indent=2) + "\n").encode("utf-8")
            _atomic_conflict_write(owner, bytes_)

    def health(self) -> dict[str, Any]:
        if self.profile.delivery_mode == "direct":
            return {
                "status": "blocked-direct",
                "detail": "PlannerDataV2 handoff is supported; automatic direct writes are blocked pending Planner issue #40.",
                "contract": self.profile.contract_version,
                "compatibility_sha": self.profile.compatibility_sha,
            }
        if self.profile.delivery_mode == "outbox":
            return {"status": "ready", "detail": "Local atomic outbox is available"}
        root = self.handoff_dir()
        self._preflight_target(root)
        return {"status": "ready", "handoff_display": root.name or "configured", "contract": self.profile.contract_version}

    def dry_run(self, route: dict[str, Any]) -> dict[str, Any]:
        if self.profile.delivery_mode == "direct":
            return self.health()
        if self.profile.delivery_mode == "outbox":
            bundle = build_planner_bundle([route])
            return {"ok": True, "actual_delivery_mode": "outbox", "tasks": len(bundle["tasks"]), "contract": "PlannerDataV2"}
        root = self.handoff_dir()
        self._preflight_target(root)
        bundle = build_planner_bundle([route])
        return {
            "ok": True,
            "actual_delivery_mode": "handoff",
            "handoff_display": root.name or "configured",
            "tasks": len(bundle["tasks"]),
            "contract": "PlannerDataV2",
        }

    def deliver(self, route: dict[str, Any], *, aggregate_routes: list[dict[str, Any]] | None = None) -> DeliveryResult:
        if self.profile.delivery_mode == "direct":
            raise DestinationDeliveryError(
                "Planner direct delivery is blocked: the reviewed destination has no supported external write surface (Planner issue #40).",
                code="blocked_direct",
            )
        if self.profile.delivery_mode != "handoff":
            raise DestinationDeliveryError("Planner handoff adapter requires handoff mode", code="invalid_mode")
        try:
            root = self.handoff_dir()
            self._ensure_owned_aggregate(root)
            delivery_bundle = build_planner_bundle([route])
            aggregate_bundle = build_planner_bundle(aggregate_routes or [route])
            delivery_bytes = (json.dumps(delivery_bundle, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
            aggregate_bytes = (json.dumps(aggregate_bundle, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
            delivery_name = "delivery_" + hashlib.sha256(str(route["delivery_id"]).encode("utf-8")).hexdigest()[:32]
            delivery_path = root / "deliveries" / f"{delivery_name}.PlannerDataV2.json"
            if delivery_path.parent.parent != root:
                raise PlannerContractError("Planner handoff delivery escaped its root")
            _atomic_conflict_write(delivery_path, delivery_bytes)
            aggregate_path = root / "PlannerDataV2.json"
            _atomic_replace_owned(aggregate_path, aggregate_bytes)
        except DestinationDeliveryError:
            raise
        except (PlannerContractError, OSError) as exc:
            raise DestinationDeliveryError(
                "Planner handoff conflicts with existing or unsafe state; no existing evidence was overwritten",
                code="handoff_conflict",
            ) from exc
        return DeliveryResult(
            "delivered", "handoff", external_ref=f"planner-handoff:{route['delivery_id']}",
            response_metadata={"contract": "PlannerDataV2", "bundle": delivery_path.name, "aggregate": aggregate_path.name},
        )

    def show_handoff(self) -> dict[str, Any]:
        root = self.handoff_dir()
        return {"handoff_display": root.name or "configured", "configured": True, "contract": "PlannerDataV2"}

    def open_handoff(self) -> Path:
        root = self.handoff_dir()
        if not root.exists() or _unsafe_path(root):
            raise DestinationDeliveryError("Planner handoff directory is unavailable or unsafe", code="handoff_unsafe")
        if os.name == "nt":
            os.startfile(str(root))  # type: ignore[attr-defined]
        else:
            raise DestinationDeliveryError("Opening a handoff location is supported only on Windows", code="unsupported_platform")
        return root
