from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import ipaddress
import json
import os
import stat
import tempfile


class ConfigurationError(ValueError):
    """Raised when runtime configuration is unsafe or internally inconsistent."""


def _absolute_unresolved(path: Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else Path.cwd() / candidate


def _is_link_or_reparse(path: Path) -> bool:
    """Inspect the path entry itself without following a link or Windows reparse point."""
    try:
        if path.is_symlink():
            return True
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ConfigurationError(f"Runtime path could not be inspected safely: {path}") from exc
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _assert_safe_directory_ancestors(path: Path) -> None:
    """Reject link/reparse or non-directory entries in every existing lexical ancestor."""
    cursor = _absolute_unresolved(path)
    while True:
        if _is_link_or_reparse(cursor):
            raise ConfigurationError(
                f"Runtime directory contains a link or reparse-point ancestor: {cursor}"
            )
        if cursor.exists() and not cursor.is_dir():
            raise ConfigurationError(f"Runtime directory ancestor is not a directory: {cursor}")
        if cursor.parent == cursor:
            break
        cursor = cursor.parent


def ensure_safe_directory(
    path: Path, *, root: Path | None = None, create: bool = True
) -> Path:
    """Create a directory and prove it remains safely contained after creation.

    This intentionally checks both before and after ``mkdir``. The repeated lexical and resolved
    checks are also used immediately around evidence publication by the operational pipeline.
    """
    candidate = _absolute_unresolved(path)
    boundary = _absolute_unresolved(root) if root is not None else None
    if boundary is not None:
        try:
            candidate.relative_to(boundary)
        except ValueError as exc:
            raise ConfigurationError("Runtime directory escaped its configured root") from exc
    _assert_safe_directory_ancestors(candidate)
    if create:
        candidate.mkdir(parents=True, exist_ok=True)
    _assert_safe_directory_ancestors(candidate)
    if not candidate.is_dir():
        raise ConfigurationError(f"Runtime directory is unavailable: {candidate}")
    resolved = candidate.resolve(strict=True)
    if boundary is not None:
        _assert_safe_directory_ancestors(boundary)
        resolved_boundary = boundary.resolve(strict=True)
        if resolved != resolved_boundary and resolved_boundary not in resolved.parents:
            raise ConfigurationError("Runtime directory resolved outside its configured root")
    return resolved


DEFAULT_RULES: dict[str, object] = {
    "schema_version": 1,
    "thresholds": {"auto_route": 0.90, "review": 0.70},
    "kind_routes": {
        "task": {"destination": "planner_buckets", "route_key": "Inbox"},
        "idea": {"destination": "planner_buckets", "route_key": "Ideas"},
        "prompt": {"destination": "prompt_vault", "route_key": "Inbox"},
        "question": {"destination": "knowledge", "route_key": "Questions"},
        "reference": {"destination": "knowledge", "route_key": "Inbox"},
    },
    "tag_routes": {
        "#T": {"destination": "planner_buckets", "route_key": "Inbox", "kind": "task"},
        "#I": {"destination": "planner_buckets", "route_key": "Ideas", "kind": "idea"},
        "#P": {"destination": "prompt_vault", "route_key": "Inbox", "kind": "prompt"},
        "#K": {"destination": "knowledge", "route_key": "Inbox", "kind": "reference"},
    },
}

_ALLOWED_DESTINATIONS = {"planner_buckets", "prompt_vault", "knowledge", "unrouted"}
_ALLOWED_KINDS = {"task", "idea", "prompt", "question", "reference"}
_ALLOWED_RULE_KEYS = {"schema_version", "thresholds", "kind_routes", "tag_routes"}
_ALLOWED_THRESHOLD_KEYS = {"auto_route", "review"}
_ALLOWED_ROUTE_KEYS = {"destination", "route_key"}
_ALLOWED_TAG_ROUTE_KEYS = {"destination", "route_key", "kind"}


def is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _require_exact_keys(value: dict[str, object], allowed: set[str], context: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise ConfigurationError(f"Unknown {context} field(s): {', '.join(sorted(unknown))}")


def _validate_route(value: object, context: str, *, tag_route: bool = False) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ConfigurationError(f"{context} must be an object")
    allowed = _ALLOWED_TAG_ROUTE_KEYS if tag_route else _ALLOWED_ROUTE_KEYS
    _require_exact_keys(value, allowed, context)
    destination = str(value.get("destination", "")).strip()
    route_key = str(value.get("route_key", "")).strip()
    if destination not in _ALLOWED_DESTINATIONS:
        raise ConfigurationError(f"{context}.destination is unsupported: {destination!r}")
    if not route_key or len(route_key) > 120:
        raise ConfigurationError(f"{context}.route_key must contain 1-120 characters")
    result = {"destination": destination, "route_key": route_key}
    if tag_route:
        kind = str(value.get("kind", "")).strip()
        if kind not in _ALLOWED_KINDS:
            raise ConfigurationError(f"{context}.kind is unsupported: {kind!r}")
        result["kind"] = kind
    return result


def validate_rules(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ConfigurationError("Routing rules must be a JSON object")
    _require_exact_keys(value, _ALLOWED_RULE_KEYS, "routing rule")
    if value.get("schema_version") != 1:
        raise ConfigurationError("routing_rules.schema_version must equal 1")

    thresholds = value.get("thresholds")
    if not isinstance(thresholds, dict):
        raise ConfigurationError("thresholds must be an object")
    _require_exact_keys(thresholds, _ALLOWED_THRESHOLD_KEYS, "threshold")
    try:
        auto_route = float(thresholds["auto_route"])
        review = float(thresholds["review"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigurationError("thresholds must contain numeric auto_route and review values") from exc
    if not 0.0 <= review <= auto_route <= 1.0:
        raise ConfigurationError("thresholds must satisfy 0 <= review <= auto_route <= 1")

    raw_kind_routes = value.get("kind_routes")
    if not isinstance(raw_kind_routes, dict):
        raise ConfigurationError("kind_routes must be an object")
    unknown_kinds = set(raw_kind_routes) - _ALLOWED_KINDS
    if unknown_kinds:
        raise ConfigurationError(f"Unsupported kind route(s): {', '.join(sorted(unknown_kinds))}")
    kind_routes = {
        kind: _validate_route(route, f"kind_routes.{kind}")
        for kind, route in raw_kind_routes.items()
    }

    raw_tag_routes = value.get("tag_routes")
    if not isinstance(raw_tag_routes, dict):
        raise ConfigurationError("tag_routes must be an object")
    tag_routes: dict[str, dict[str, str]] = {}
    for tag, route in raw_tag_routes.items():
        if not isinstance(tag, str) or not tag.startswith("#") or len(tag) > 16:
            raise ConfigurationError(f"Invalid handwritten tag: {tag!r}")
        tag_routes[tag.upper()] = _validate_route(route, f"tag_routes.{tag}", tag_route=True)

    return {
        "schema_version": 1,
        "thresholds": {"auto_route": auto_route, "review": review},
        "kind_routes": kind_routes,
        "tag_routes": tag_routes,
    }


@dataclass(frozen=True, slots=True)
class OperationalConfig:
    data_dir: Path
    inbox_dir: Path
    host: str = "127.0.0.1"
    port: int = 8787
    poll_seconds: float = 1.0
    stable_seconds: float = 2.0
    max_file_bytes: int = 25 * 1024 * 1024
    max_request_bytes: int = 256 * 1024

    @classmethod
    def from_paths(
        cls,
        data_dir: str | Path = ".data",
        inbox_dir: str | Path = "inbox",
        **overrides: object,
    ) -> "OperationalConfig":
        return cls(
            data_dir=Path(data_dir).expanduser().resolve(),
            inbox_dir=Path(inbox_dir).expanduser().resolve(),
            **overrides,
        )

    @property
    def database_path(self) -> Path:
        return self.data_dir / "note_router.db"

    @property
    def originals_dir(self) -> Path:
        return self.data_dir / "originals"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def outbox_dir(self) -> Path:
        return self.data_dir / "outbox"

    @property
    def rules_path(self) -> Path:
        return self.data_dir / "routing_rules.json"

    @property
    def destination_profiles_path(self) -> Path:
        """Strict, secret-free destination configuration owned by this runtime."""
        return self.data_dir / "destination_profiles.json"

    @property
    def provider_profiles_path(self) -> Path:
        """Optional local OCR-provider configuration; credentials are never allowed here."""
        return self.data_dir / "provider_profiles.json"

    @property
    def lock_path(self) -> Path:
        return self.data_dir / "runtime.lock"

    def validate(self) -> None:
        if not is_loopback_host(self.host):
            raise ConfigurationError("The operational HTTP server may bind only to loopback")
        if not 1 <= int(self.port) <= 65535:
            raise ConfigurationError("port must be between 1 and 65535")
        if self.poll_seconds <= 0 or self.stable_seconds < 0:
            raise ConfigurationError("poll_seconds must be positive and stable_seconds cannot be negative")
        if self.max_file_bytes < 1024:
            raise ConfigurationError("max_file_bytes is unreasonably small")
        if not 1024 <= self.max_request_bytes <= 4 * 1024 * 1024:
            raise ConfigurationError("max_request_bytes must be between 1 KiB and 4 MiB")

    def ensure(self) -> None:
        self.validate()
        for path in (
            self.data_dir,
            self.inbox_dir,
            self.originals_dir,
            self.processed_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
        ensure_safe_directory(self.outbox_dir)
        for destination in ("planner_buckets", "prompt_vault", "knowledge", "unrouted"):
            ensure_safe_directory(self.outbox_dir / destination, root=self.outbox_dir)
        if not self.rules_path.exists():
            _atomic_json_create(self.rules_path, DEFAULT_RULES)
        # Imports are intentionally local: configuration is the shared low-level module used by
        # both adapter and provider registries.
        from .destinations import DEFAULT_DESTINATION_PROFILES, write_destination_profiles
        from .providers import DEFAULT_PROVIDER_PROFILES, write_provider_profiles

        if not self.destination_profiles_path.exists():
            write_destination_profiles(self.destination_profiles_path, DEFAULT_DESTINATION_PROFILES)
        if not self.provider_profiles_path.exists():
            write_provider_profiles(self.provider_profiles_path, DEFAULT_PROVIDER_PROFILES)
        self.load_rules()
        self.load_destination_profiles()
        self.load_provider_profiles()

    def load_rules(self) -> dict[str, object]:
        try:
            value = json.loads(self.rules_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            value = DEFAULT_RULES
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid routing JSON at {self.rules_path}: {exc}") from exc
        return validate_rules(value)

    def load_destination_profiles(self):
        """Load only validated, non-secret destination configuration."""
        from .destinations import load_destination_profiles

        return load_destination_profiles(self.destination_profiles_path)

    def load_provider_profiles(self):
        """Load validated provider settings without resolving any environment values."""
        from .providers import load_provider_profiles

        return load_provider_profiles(self.provider_profiles_path)


def _atomic_json_create(path: Path, value: object) -> None:
    """Publish a deterministic JSON file without ever exposing partial bytes.

    This helper is deliberately only for first-run defaults. Explicit profile updates use
    their validators' conflict-aware writer so invalid bytes cannot replace a valid config.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            return
    finally:
        temporary.unlink(missing_ok=True)
