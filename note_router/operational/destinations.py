"""Strict, secret-free destination profile configuration.

Profiles describe a reviewed destination boundary.  They never contain an API key, a
Bearer token, a request body, or runtime health state.  Those belong respectively in
the process environment, route/object records, and durable health observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit, urlunsplit
import ipaddress
import json
import math
import os
import re
import socket
import tempfile

from .config import ConfigurationError, is_loopback_host


DESTINATION_PROFILE_SCHEMA_VERSION = 1
_PROFILE_ID_RE = re.compile(r"^[a-z][a-z0-9-]{2,63}$")
_ENV_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]{0,127}$")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_DISPLAY_RE = re.compile(r"^[^\x00-\x1f]{1,120}$")
_ADAPTER_ALIASES = {"planner_buckets": "planner", "planner": "planner", "prompt_vault": "prompt_vault",
                    "knowledge": "knowledge", "unrouted": "unrouted"}
_ALLOWED_MODES = {"outbox", "handoff", "direct"}
_ALLOWED_FAILURE_POLICIES = {"strict", "outbox_fallback"}
_ALLOWED_CREDENTIAL_TYPES = {"none", "x-api-key", "bearer"}
_PROFILE_KEYS = {
    "id", "adapter", "enabled", "delivery_mode", "endpoint", "handoff_dir",
    "connect_timeout_seconds", "total_timeout_seconds", "retry", "failure_policy",
    "credential_type", "credential_env", "contract_version", "compatibility", "display_name",
}
_RETRY_KEYS = {"max_attempts", "initial_backoff_seconds", "max_backoff_seconds"}
_COMPATIBILITY_KEYS = {"repository", "sha"}

_PLANNER_REPOSITORY = "example/app-planner-buckets"
_PLANNER_SHA = "unconfigured"
_PROMPT_VAULT_REPOSITORY = "example/app-prompt-vault"
_PROMPT_VAULT_SHA = "unconfigured"
_LOCAL_REPOSITORY = "example/app-handwritten-note-router"
_LOCAL_SHA = "unconfigured"

_REVIEWED_CONTRACTS: dict[tuple[str, str], tuple[str, str, str]] = {
    ("planner", "outbox"): ("PlannerDataV2", _PLANNER_REPOSITORY, _PLANNER_SHA),
    ("planner", "handoff"): ("PlannerDataV2", _PLANNER_REPOSITORY, _PLANNER_SHA),
    # Planner direct remains a valid request shape so the adapter can return the deliberate,
    # operator-visible ``blocked_direct`` result.  It has no endpoint or credential surface.
    ("planner", "direct"): ("PlannerDataV2", _PLANNER_REPOSITORY, _PLANNER_SHA),
    ("prompt_vault", "outbox"): ("prompt-vault-outbox-v2", _PROMPT_VAULT_REPOSITORY, _PROMPT_VAULT_SHA),
    ("prompt_vault", "direct"): ("prompt-vault-api-v1", _PROMPT_VAULT_REPOSITORY, _PROMPT_VAULT_SHA),
    ("knowledge", "outbox"): ("knowledge-outbox-v1", _LOCAL_REPOSITORY, _LOCAL_SHA),
    ("unrouted", "outbox"): ("local-outbox-v1", _LOCAL_REPOSITORY, _LOCAL_SHA),
}


class DestinationProfileError(ConfigurationError):
    """Raised when destination configuration is malformed or unsafe."""


DEFAULT_DESTINATION_PROFILES: dict[str, Any] = {
    "schema_version": DESTINATION_PROFILE_SCHEMA_VERSION,
    "profiles": [
        {
            "id": "planner-buckets-outbox",
            "adapter": "planner",
            "enabled": True,
            "delivery_mode": "outbox",
            "endpoint": None,
            "handoff_dir": None,
            "connect_timeout_seconds": 2.0,
            "total_timeout_seconds": 10.0,
            "retry": {"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            "failure_policy": "strict",
            "credential_type": "none",
            "credential_env": None,
            "contract_version": "PlannerDataV2",
            "compatibility": {
                "repository": "example/app-planner-buckets",
                "sha": "unconfigured",
            },
            "display_name": "Planner Buckets (outbox)",
        },
        {
            "id": "planner-buckets-handoff",
            "adapter": "planner",
            "enabled": False,
            "delivery_mode": "handoff",
            "endpoint": None,
            "handoff_dir": None,
            "connect_timeout_seconds": 2.0,
            "total_timeout_seconds": 10.0,
            "retry": {"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            "failure_policy": "outbox_fallback",
            "credential_type": "none",
            "credential_env": None,
            "contract_version": "PlannerDataV2",
            "compatibility": {
                "repository": "example/app-planner-buckets",
                "sha": "unconfigured",
            },
            "display_name": "Planner Buckets (handoff)",
        },
        {
            "id": "prompt-vault-direct",
            "adapter": "prompt_vault",
            "enabled": False,
            "delivery_mode": "direct",
            "endpoint": "http://127.0.0.1:3001/api",
            "handoff_dir": None,
            "connect_timeout_seconds": 2.0,
            "total_timeout_seconds": 10.0,
            "retry": {"max_attempts": 2, "initial_backoff_seconds": 0.1, "max_backoff_seconds": 0.5},
            "failure_policy": "outbox_fallback",
            "credential_type": "x-api-key",
            "credential_env": "PROMPT_VAULT_API_KEY",
            "contract_version": "prompt-vault-api-v1",
            "compatibility": {
                "repository": "example/app-prompt-vault",
                "sha": "unconfigured",
            },
            "display_name": "Prompt Vault (direct)",
        },
        {
            "id": "prompt-vault-outbox",
            "adapter": "prompt_vault",
            "enabled": True,
            "delivery_mode": "outbox",
            "endpoint": None,
            "handoff_dir": None,
            "connect_timeout_seconds": 2.0,
            "total_timeout_seconds": 10.0,
            "retry": {"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            "failure_policy": "strict",
            "credential_type": "none",
            "credential_env": None,
            "contract_version": "prompt-vault-outbox-v2",
            "compatibility": {
                "repository": "example/app-prompt-vault",
                "sha": "unconfigured",
            },
            "display_name": "Prompt Vault (staging outbox)",
        },
        {
            "id": "knowledge-outbox",
            "adapter": "knowledge",
            "enabled": True,
            "delivery_mode": "outbox",
            "endpoint": None,
            "handoff_dir": None,
            "connect_timeout_seconds": 2.0,
            "total_timeout_seconds": 10.0,
            "retry": {"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            "failure_policy": "strict",
            "credential_type": "none",
            "credential_env": None,
            "contract_version": "knowledge-outbox-v1",
            "compatibility": {"repository": "example/app-handwritten-note-router", "sha": "unconfigured"},
            "display_name": "Knowledge Markdown (outbox)",
        },
        {
            "id": "unrouted-outbox",
            "adapter": "unrouted",
            "enabled": True,
            "delivery_mode": "outbox",
            "endpoint": None,
            "handoff_dir": None,
            "connect_timeout_seconds": 2.0,
            "total_timeout_seconds": 10.0,
            "retry": {"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            "failure_policy": "strict",
            "credential_type": "none",
            "credential_env": None,
            "contract_version": "local-outbox-v1",
            "compatibility": {"repository": "example/app-handwritten-note-router", "sha": "unconfigured"},
            "display_name": "Unrouted review (outbox)",
        },
    ],
}


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int
    initial_backoff_seconds: float
    max_backoff_seconds: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_attempts": self.max_attempts,
            "initial_backoff_seconds": self.initial_backoff_seconds,
            "max_backoff_seconds": self.max_backoff_seconds,
        }


@dataclass(frozen=True, slots=True)
class DestinationProfile:
    id: str
    adapter: str
    enabled: bool
    delivery_mode: str
    endpoint: str | None
    handoff_dir: str | None
    connect_timeout_seconds: float
    total_timeout_seconds: float
    retry: RetryPolicy
    failure_policy: str
    credential_type: str
    credential_env: str | None
    contract_version: str
    compatibility_repository: str
    compatibility_sha: str
    display_name: str | None

    @property
    def credential_available(self) -> bool:
        return bool(self.credential_env and os.environ.get(self.credential_env))

    @property
    def destination(self) -> str:
        return {"planner": "planner_buckets", "prompt_vault": "prompt_vault"}.get(self.adapter, self.adapter)

    def as_dict(self, *, include_paths: bool = False) -> dict[str, Any]:
        """Return safe, serializable configuration without resolving credentials."""
        handoff_display = None
        if self.handoff_dir:
            handoff_display = Path(self.handoff_dir).name or "configured"
        return {
            "id": self.id,
            "adapter": self.adapter,
            "enabled": self.enabled,
            "delivery_mode": self.delivery_mode,
            "endpoint": self.endpoint,
            "handoff_dir": self.handoff_dir if include_paths else ("configured" if self.handoff_dir else None),
            "handoff_display": handoff_display,
            "connect_timeout_seconds": self.connect_timeout_seconds,
            "total_timeout_seconds": self.total_timeout_seconds,
            "retry": self.retry.as_dict(),
            "failure_policy": self.failure_policy,
            "credential_type": self.credential_type,
            "credential_env": self.credential_env,
            "credential_available": self.credential_available,
            "contract_version": self.contract_version,
            "compatibility": {"repository": self.compatibility_repository, "sha": self.compatibility_sha},
            "display_name": self.display_name,
        }


def _unknown_keys(value: dict[str, Any], allowed: set[str], context: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise DestinationProfileError(f"Unknown {context} field(s): {', '.join(sorted(unknown))}")


def _string(value: object, context: str, *, minimum: int = 1, maximum: int = 240) -> str:
    if not isinstance(value, str):
        raise DestinationProfileError(f"{context} must be a string")
    if not minimum <= len(value) <= maximum:
        raise DestinationProfileError(f"{context} must contain {minimum}-{maximum} characters")
    if value != value.strip():
        raise DestinationProfileError(f"{context} must not contain surrounding whitespace")
    if any(ord(character) < 32 for character in value):
        raise DestinationProfileError(f"{context} contains control characters")
    return value


def _number(value: object, context: str, *, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DestinationProfileError(f"{context} must be numeric")
    number = float(value)
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise DestinationProfileError(f"{context} must be between {minimum} and {maximum}")
    return number


def _normalize_credential_type(value: object) -> str:
    if not isinstance(value, str):
        raise DestinationProfileError("credential_type must be a string")
    if value != value.strip() or value != value.lower():
        raise DestinationProfileError("credential_type must use its canonical lowercase spelling")
    raw = value.replace("_", "-")
    if raw == "api-key":
        raw = "x-api-key"
    if raw not in _ALLOWED_CREDENTIAL_TYPES:
        raise DestinationProfileError("credential_type must be one of none, x-api-key, bearer")
    return raw


def validate_loopback_url(
    value: str,
    *,
    resolve: bool = False,
    resolver: Callable[..., Iterable[tuple[Any, ...]]] = socket.getaddrinfo,
) -> str:
    """Validate a direct destination URL and optionally prove every DNS answer is loopback.

    ``http.client`` does not follow redirects.  Callers validate each explicit request target,
    and this function deliberately rejects userinfo, fragments, query strings, and malformed
    authorities before a socket can be opened.
    """
    if not isinstance(value, str) or any(character.isspace() for character in value):
        raise DestinationProfileError("Endpoint URL must not contain whitespace")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise DestinationProfileError("Endpoint URL has a malformed port") from exc
    if parsed.scheme not in {"http", "https"}:
        raise DestinationProfileError("Endpoint URL must use http or https")
    if not parsed.netloc or not parsed.hostname:
        raise DestinationProfileError("Endpoint URL must include an unambiguous host")
    if "\\" in parsed.netloc:
        raise DestinationProfileError("Endpoint URL authority is malformed")
    if parsed.username is not None or parsed.password is not None:
        raise DestinationProfileError("Endpoint URL userinfo is not allowed")
    if parsed.fragment or parsed.query:
        raise DestinationProfileError("Endpoint URL fragments and query strings are not allowed")
    if port is not None and not 1 <= port <= 65535:
        raise DestinationProfileError("Endpoint URL port is out of range")
    host = parsed.hostname.rstrip(".").lower()
    if not is_loopback_host(host):
        raise DestinationProfileError("Endpoint URL host must be loopback")
    if resolve:
        resolve_loopback_addresses(
            host,
            port or (443 if parsed.scheme == "https" else 80),
            resolver=resolver,
        )
    # Normalize only harmless components.  IPv6 brackets are supplied by urlunsplit from netloc.
    path = parsed.path.rstrip("/") or "/"
    authority = parsed.netloc.lower()
    return urlunsplit((parsed.scheme.lower(), authority, path, "", ""))


def resolve_loopback_addresses(
    host: str,
    port: int,
    *,
    resolver: Callable[..., Iterable[tuple[Any, ...]]] = socket.getaddrinfo,
) -> tuple[str, ...]:
    """Resolve a reviewed hostname and return only concrete loopback addresses.

    The direct adapter connects to one of these numeric addresses rather than passing the
    hostname back to the socket layer.  That closes the validation-to-connect DNS rebinding
    window while retaining an explicit Host header for the reviewed local service.
    """
    try:
        answers = list(resolver(host, port, type=socket.SOCK_STREAM))
    except OSError as exc:
        raise DestinationProfileError("Endpoint URL host could not be resolved") from exc
    addresses: set[str] = set()
    for answer in answers:
        try:
            address = str(answer[4][0])
            if not ipaddress.ip_address(address).is_loopback:
                raise DestinationProfileError("Endpoint URL resolved to a non-loopback address")
            addresses.add(address)
        except (IndexError, ValueError) as exc:
            if isinstance(exc, DestinationProfileError):
                raise
            raise DestinationProfileError("Endpoint URL resolved to an invalid address") from exc
    if not addresses:
        raise DestinationProfileError("Endpoint URL host returned no addresses")
    # Prefer IPv4 where a local service is commonly bound only to 127.0.0.1, then retain a
    # deterministic IPv6 fallback for an IPv6-only loopback service.
    return tuple(sorted(addresses, key=lambda item: (ipaddress.ip_address(item).version, item)))


def _retry(value: object) -> RetryPolicy:
    if not isinstance(value, dict):
        raise DestinationProfileError("retry must be an object")
    _unknown_keys(value, _RETRY_KEYS, "retry")
    if set(value) != _RETRY_KEYS:
        raise DestinationProfileError("retry must contain max_attempts, initial_backoff_seconds, and max_backoff_seconds")
    attempts = value["max_attempts"]
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= 5:
        raise DestinationProfileError("retry.max_attempts must be an integer between 1 and 5")
    initial = _number(value["initial_backoff_seconds"], "retry.initial_backoff_seconds", minimum=0.0, maximum=5.0)
    maximum = _number(value["max_backoff_seconds"], "retry.max_backoff_seconds", minimum=0.0, maximum=10.0)
    if maximum < initial:
        raise DestinationProfileError("retry.max_backoff_seconds must be at least initial_backoff_seconds")
    return RetryPolicy(attempts, initial, maximum)


def _compatibility(value: object) -> tuple[str, str]:
    if not isinstance(value, dict):
        raise DestinationProfileError("compatibility must be an object")
    _unknown_keys(value, _COMPATIBILITY_KEYS, "compatibility")
    if set(value) != _COMPATIBILITY_KEYS:
        raise DestinationProfileError("compatibility must contain repository and sha")
    repository = _string(value["repository"], "compatibility.repository", maximum=180)
    sha = _string(value["sha"], "compatibility.sha", minimum=40, maximum=40)
    if not _SHA_RE.fullmatch(sha):
        raise DestinationProfileError("compatibility.sha must be a pinned 40-character SHA")
    return repository, sha


def _profile(value: object) -> DestinationProfile:
    if not isinstance(value, dict):
        raise DestinationProfileError("Each destination profile must be an object")
    _unknown_keys(value, _PROFILE_KEYS, "destination profile")
    missing = _PROFILE_KEYS - set(value)
    if missing:
        raise DestinationProfileError(f"Destination profile is missing required field {sorted(missing)[0]}")
    profile_id = _string(value["id"], "profile.id", minimum=3, maximum=64)
    adapter_raw = _string(value["adapter"], "profile.adapter", maximum=40)
    delivery_mode = _string(value["delivery_mode"], "profile.delivery_mode", maximum=20)
    if not _PROFILE_ID_RE.fullmatch(profile_id):
        raise DestinationProfileError("profile.id must use lowercase letters, digits, and hyphens")
    adapter = _ADAPTER_ALIASES.get(adapter_raw)
    if adapter is None:
        raise DestinationProfileError("profile.adapter is unsupported")
    if delivery_mode not in _ALLOWED_MODES:
        raise DestinationProfileError("profile.delivery_mode must be outbox, handoff, or direct")
    enabled = value["enabled"]
    if not isinstance(enabled, bool):
        raise DestinationProfileError("profile.enabled must be boolean")
    endpoint_raw = value["endpoint"]
    endpoint = None
    if endpoint_raw is not None:
        endpoint = validate_loopback_url(_string(endpoint_raw, "profile.endpoint", maximum=300), resolve=False)
    handoff_raw = value["handoff_dir"]
    handoff_dir = None if handoff_raw is None else _string(
        handoff_raw, "profile.handoff_dir", maximum=1024
    )
    connect = _number(value["connect_timeout_seconds"], "profile.connect_timeout_seconds", minimum=0.1, maximum=30.0)
    total = _number(value["total_timeout_seconds"], "profile.total_timeout_seconds", minimum=0.1, maximum=120.0)
    if total < connect:
        raise DestinationProfileError("profile.total_timeout_seconds must be at least connect_timeout_seconds")
    retry = _retry(value["retry"])
    failure_policy = _string(value["failure_policy"], "profile.failure_policy", maximum=20)
    if failure_policy not in _ALLOWED_FAILURE_POLICIES:
        raise DestinationProfileError("profile.failure_policy must be strict or outbox_fallback")
    credential_type = _normalize_credential_type(value["credential_type"])
    credential_env_raw = value["credential_env"]
    credential_env = None
    if credential_env_raw is not None:
        credential_env = _string(credential_env_raw, "profile.credential_env", maximum=128)
        if not _ENV_NAME_RE.fullmatch(credential_env):
            raise DestinationProfileError("profile.credential_env must be a strict environment-variable name")
    if credential_type == "none" and credential_env is not None:
        raise DestinationProfileError("profile.credential_env requires a non-none credential_type")
    if credential_type != "none" and credential_env is None:
        raise DestinationProfileError("profile.credential_env is required for authenticated profiles")
    contract_version = _string(value["contract_version"], "profile.contract_version", maximum=120)
    repository, sha = _compatibility(value["compatibility"])
    display_raw = value["display_name"]
    display_name = None
    if display_raw is not None:
        display_name = _string(display_raw, "profile.display_name", maximum=120)
        if not _SAFE_DISPLAY_RE.fullmatch(display_name):
            raise DestinationProfileError("profile.display_name contains control characters")
    reviewed = _REVIEWED_CONTRACTS.get((adapter, delivery_mode))
    if reviewed is None:
        raise DestinationProfileError(f"{adapter} does not support {delivery_mode} delivery profiles")
    if (contract_version, repository, sha) != reviewed:
        raise DestinationProfileError(
            f"{adapter} {delivery_mode} must use its exact reviewed contract, repository, and SHA"
        )

    neutral_retry = retry == RetryPolicy(1, 0.0, 0.0)
    if delivery_mode != "direct" or adapter != "prompt_vault":
        if (connect, total) != (2.0, 10.0) or not neutral_retry:
            raise DestinationProfileError(
                "Non-HTTP destination profiles must use neutral timeout and retry settings"
            )
    if delivery_mode == "outbox":
        if endpoint is not None or handoff_dir is not None:
            raise DestinationProfileError("Outbox profiles must not declare endpoint or handoff_dir")
        if credential_type != "none" or credential_env is not None:
            raise DestinationProfileError("Outbox profiles must not declare credentials")
        if failure_policy != "strict":
            raise DestinationProfileError("Outbox profiles must use strict failure policy")
    elif adapter == "planner" and delivery_mode == "handoff":
        if endpoint is not None:
            raise DestinationProfileError("Planner handoff profiles must not declare an endpoint")
        if credential_type != "none" or credential_env is not None:
            raise DestinationProfileError("Planner handoff profiles must not declare credentials")
        if enabled and handoff_dir is None:
            raise DestinationProfileError("Enabled Planner handoff profiles require handoff_dir")
    elif adapter == "planner" and delivery_mode == "direct":
        if endpoint is not None or handoff_dir is not None:
            raise DestinationProfileError("Planner direct profiles must not declare endpoint or handoff_dir")
        if credential_type != "none" or credential_env is not None:
            raise DestinationProfileError("Planner direct profiles must not declare credentials")
    elif adapter == "prompt_vault" and delivery_mode == "direct":
        if endpoint is None:
            raise DestinationProfileError("Prompt Vault direct profiles require an endpoint")
        if handoff_dir is not None:
            raise DestinationProfileError("Prompt Vault direct profiles must not declare handoff_dir")
        if credential_type not in {"x-api-key", "bearer"} or credential_env is None:
            raise DestinationProfileError("Prompt Vault direct profiles require API-key or Bearer authentication")
    return DestinationProfile(
        profile_id, adapter, enabled, delivery_mode, endpoint, handoff_dir, connect, total,
        retry, failure_policy, credential_type, credential_env, contract_version, repository, sha, display_name,
    )


def validate_destination_profiles(value: object) -> dict[str, Any]:
    """Normalize and strictly validate a versioned profile file."""
    if not isinstance(value, dict):
        raise DestinationProfileError("Destination profiles must be a JSON object")
    _unknown_keys(value, {"schema_version", "profiles"}, "destination profile root")
    if set(value) != {"schema_version", "profiles"}:
        raise DestinationProfileError("Destination profiles require schema_version and profiles")
    if value.get("schema_version") != DESTINATION_PROFILE_SCHEMA_VERSION:
        raise DestinationProfileError("destination_profiles.schema_version must equal 1")
    raw_profiles = value.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise DestinationProfileError("destination_profiles.profiles must be a nonempty array")
    if len(raw_profiles) > 64:
        raise DestinationProfileError("destination_profiles.profiles exceeds the 64-profile limit")
    profiles = [_profile(item) for item in raw_profiles]
    ids = [item.id for item in profiles]
    if len(ids) != len(set(ids)):
        raise DestinationProfileError("Destination profile IDs must be unique")
    # A direct profile is an explicit opt-in, but two enabled profiles cannot compete for the
    # same delivery mode/destination because that would make a route nondeterministic.
    enabled_keys = [(item.adapter, item.delivery_mode) for item in profiles if item.enabled]
    if len(enabled_keys) != len(set(enabled_keys)):
        raise DestinationProfileError("Only one enabled profile may use each adapter and delivery_mode")
    return {
        "schema_version": DESTINATION_PROFILE_SCHEMA_VERSION,
        "profiles": [item.as_dict(include_paths=True) | {"credential_available": None, "handoff_display": None} for item in profiles],
    }


def _canonical_value(value: object) -> dict[str, Any]:
    normalized = validate_destination_profiles(value)
    profiles: list[dict[str, Any]] = []
    for profile in normalized["profiles"]:
        # ``as_dict`` deliberately exposes operational convenience fields.  They do not belong
        # in source configuration and are stripped before canonical serialization.
        profiles.append({key: profile[key] for key in _PROFILE_KEYS})
    profiles.sort(key=lambda item: item["id"])
    return {"schema_version": DESTINATION_PROFILE_SCHEMA_VERSION, "profiles": profiles}


def _unsafe_path(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    import stat
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def write_destination_profiles(path: Path, value: object) -> Path:
    """Validate and atomically replace a profile file with deterministic bytes."""
    path = Path(path)
    if path.exists() and (not path.is_file() or _unsafe_path(path)):
        raise DestinationProfileError("Destination profile target must be a safe regular file")
    canonical = _canonical_value(value)
    data = (json.dumps(canonical, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_destination_profiles(path: Path) -> "DestinationProfileRegistry":
    path = Path(path)
    if not path.is_file() or _unsafe_path(path):
        raise DestinationProfileError("Destination profile file is missing or unsafe")
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise DestinationProfileError("Destination profile file is invalid JSON") from exc
    canonical = _canonical_value(parsed)
    profiles = tuple(_profile(value) for value in canonical["profiles"])
    return DestinationProfileRegistry(path, profiles)


class DestinationProfileRegistry:
    """An immutable validated snapshot that can be safely swapped on reload."""

    def __init__(self, path: Path, profiles: tuple[DestinationProfile, ...]):
        self.path = Path(path)
        self._profiles = profiles
        self._by_id = {profile.id: profile for profile in profiles}

    @property
    def profiles(self) -> tuple[DestinationProfile, ...]:
        return self._profiles

    def get(self, profile_id: str) -> DestinationProfile:
        try:
            return self._by_id[profile_id]
        except KeyError as exc:
            raise DestinationProfileError(f"Destination profile not found: {profile_id}") from exc

    def select(self, destination: str) -> DestinationProfile | None:
        adapter = _ADAPTER_ALIASES.get(destination, destination)
        candidates = [profile for profile in self._profiles if profile.enabled and profile.adapter == adapter]
        if not candidates:
            return None
        # Direct/handoff are explicit higher-precedence opt-ins; default outboxes remain the
        # normal fallback and preserve v0.2 behavior when no opt-in profile is enabled.
        order = {"direct": 0, "handoff": 1, "outbox": 2}
        candidates.sort(key=lambda profile: (order[profile.delivery_mode], profile.id))
        return candidates[0]

    def public(self, health: dict[str, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        health = health or {}
        result = []
        for profile in self._profiles:
            item = profile.as_dict()
            item["health"] = health.get(profile.id)
            result.append(item)
        return result
