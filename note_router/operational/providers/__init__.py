"""Replaceable local OCR-provider registry and non-secret provider configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import hashlib
import json
import os
import tempfile

from ..models import OCRResult
from .base import ProviderError, ProviderStatus, RecognitionProvider, safe_metadata
from .external_command import ExternalCommandConfig, ExternalCommandProvider, _unsafe_executable_path
from .plain_text import PlainTextProvider, PreservedTranscriptionProvider
from .tesseract import TesseractProvider


PROVIDER_PROFILE_SCHEMA_VERSION = 1
DEFAULT_PROVIDER_PROFILES: dict[str, Any] = {"schema_version": PROVIDER_PROFILE_SCHEMA_VERSION, "providers": []}
_MAX_FINGERPRINT_EXECUTABLE_BYTES = 256 * 1024 * 1024


def _unsafe(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    import stat
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def validate_provider_profiles(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"schema_version", "providers"}:
        raise ProviderError("Provider profiles require schema_version and providers", code="invalid_config")
    if value["schema_version"] != PROVIDER_PROFILE_SCHEMA_VERSION or not isinstance(value["providers"], list):
        raise ProviderError("Unsupported provider profile configuration", code="invalid_config")
    if len(value["providers"]) > 16:
        raise ProviderError("Provider profile limit exceeded", code="invalid_config")
    profiles: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in value["providers"]:
        if not isinstance(raw, dict) or raw.get("kind") != "external_command":
            raise ProviderError("Only external_command provider profiles are supported", code="invalid_config")
        config_value = {key: item for key, item in raw.items() if key != "kind"}
        config = ExternalCommandConfig.from_dict(config_value)
        if config.id in seen:
            raise ProviderError("Provider profile IDs must be unique", code="invalid_config")
        seen.add(config.id)
        public = config.public()
        # Store the configured absolute path in the private runtime config, not reports/API.
        public["executable"] = str(config.executable)
        public["kind"] = "external_command"
        profiles.append(public)
    profiles.sort(key=lambda item: str(item["id"]))
    return {"schema_version": PROVIDER_PROFILE_SCHEMA_VERSION, "providers": profiles}


def write_provider_profiles(path: Path, value: object) -> Path:
    path = Path(path)
    if path.exists() and (not path.is_file() or _unsafe(path)):
        raise ProviderError("Provider profile target must be a safe regular file", code="invalid_config")
    canonical = validate_provider_profiles(value)
    data = (json.dumps(canonical, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def load_provider_profiles(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file() or _unsafe(path):
        raise ProviderError("Provider profile file is missing or unsafe", code="invalid_config")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProviderError("Provider profile file is invalid JSON", code="invalid_config") from exc
    return validate_provider_profiles(value)


class ProviderRegistry:
    def __init__(self, providers: list[RecognitionProvider]) -> None:
        identifiers = [provider.id for provider in providers]
        if len(identifiers) != len(set(identifiers)):
            raise ProviderError("Provider IDs must be unique", code="invalid_registry")
        self._providers = {provider.id: provider for provider in providers}
        self._ordered = tuple(providers)

    @classmethod
    def from_profiles(cls, profiles: dict[str, Any]) -> "ProviderRegistry":
        providers: list[RecognitionProvider] = [PlainTextProvider(), PreservedTranscriptionProvider()]
        for raw in profiles.get("providers", []):
            value = {key: item for key, item in raw.items() if key != "kind"}
            providers.append(ExternalCommandProvider(ExternalCommandConfig.from_dict(value)))
        # Configured providers are the reviewed replacement path for image OCR. Tesseract stays
        # as the local built-in fallback when no enabled extension accepts the source.
        providers.append(TesseractProvider())
        return cls(providers)

    def get(self, provider_id: str) -> RecognitionProvider:
        try:
            return self._providers[provider_id]
        except KeyError as exc:
            raise ProviderError(f"Unknown recognition provider: {provider_id}", code="unknown_provider") from exc

    def statuses(self) -> list[dict[str, Any]]:
        return [provider.status().as_dict() for provider in self._ordered]

    def status(self, provider_id: str) -> ProviderStatus:
        return self.get(provider_id).status()

    def recognize(self, source: Path, maximum_bytes: int, *, provider_id: str | None = None) -> OCRResult:
        candidates = [self.get(provider_id)] if provider_id else list(self._ordered)
        errors: list[ProviderError] = []
        for provider in candidates:
            status = provider.status()
            if not status.available or not provider.supports(source):
                continue
            try:
                return provider.recognize(source, maximum_bytes)
            except ProviderError as exc:
                errors.append(exc)
                if provider_id:
                    raise
        if errors:
            raise errors[-1]
        raise ProviderError("No configured local OCR provider can read this capture", code="unavailable")

    def fingerprint(self) -> str:
        payload: list[dict[str, Any]] = []
        for provider in self._ordered:
            status = provider.status().as_dict()
            material: dict[str, Any] = {
                "status": {key: value for key, value in status.items() if key != "diagnostics"},
            }
            if isinstance(provider, ExternalCommandProvider):
                config = provider.config
                executable_hash = None
                if config.executable.is_file() and not _unsafe_executable_path(config.executable):
                    digest = hashlib.sha256()
                    try:
                        before = config.executable.stat()
                        before_identity = (
                            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns
                        )
                        if before.st_size > _MAX_FINGERPRINT_EXECUTABLE_BYTES:
                            raise ProviderError(
                                "External provider executable exceeds the fingerprint limit",
                                code="fingerprint_unavailable",
                            )
                        total = 0
                        with config.executable.open("rb") as handle:
                            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                                total += len(chunk)
                                if total > _MAX_FINGERPRINT_EXECUTABLE_BYTES:
                                    raise ProviderError(
                                        "External provider executable grew beyond the fingerprint limit",
                                        code="fingerprint_unavailable",
                                    )
                                digest.update(chunk)
                        after = config.executable.stat()
                        if (
                            before_identity
                            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                            or total != before.st_size
                            or _unsafe_executable_path(config.executable)
                        ):
                            raise ProviderError(
                                "External provider executable changed during fingerprinting",
                                code="fingerprint_unavailable",
                            )
                        executable_hash = digest.hexdigest()
                    except OSError:
                        raise ProviderError(
                            "External provider executable could not be fingerprinted",
                            code="fingerprint_unavailable",
                        )
                material["external_configuration"] = {
                    "id": config.id,
                    "enabled": config.enabled,
                    "executable_name": config.executable.name,
                    "executable_path_hash": hashlib.sha256(
                        str(config.executable).encode("utf-8")
                    ).hexdigest(),
                    "executable_sha256": executable_hash,
                    "arguments": list(config.arguments),
                    "timeout_seconds": config.timeout_seconds,
                    "max_stdout_bytes": config.max_stdout_bytes,
                    "max_stderr_bytes": config.max_stderr_bytes,
                    "response_format": config.response_format,
                }
            payload.append(material)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


__all__ = [
    "DEFAULT_PROVIDER_PROFILES", "ExternalCommandConfig", "ExternalCommandProvider", "PlainTextProvider",
    "PreservedTranscriptionProvider", "ProviderError", "ProviderRegistry", "ProviderStatus", "TesseractProvider",
    "load_provider_profiles", "safe_metadata", "validate_provider_profiles", "write_provider_profiles",
]
