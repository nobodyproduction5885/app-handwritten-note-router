"""Normalized local recognition-provider protocol and safe shared helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
import hashlib
import json
import os
import stat

from ..models import OCRResult


class ProviderError(RuntimeError):
    """A visible, bounded recognition-provider failure."""

    def __init__(self, message: str, *, code: str = "provider_error") -> None:
        super().__init__(message)
        self.code = code


class ProviderUnavailable(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="unavailable")


@dataclass(frozen=True, slots=True)
class ProviderStatus:
    id: str
    available: bool
    version: str | None
    supported_input_types: tuple[str, ...]
    enabled: bool = True
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "available": self.available,
            "version": self.version,
            "supported_input_types": list(self.supported_input_types),
            "enabled": self.enabled,
            "diagnostics": safe_metadata(self.diagnostics),
        }


class RecognitionProvider(Protocol):
    id: str

    def status(self) -> ProviderStatus: ...

    def supports(self, source: Path) -> bool: ...

    def recognize(self, source: Path, maximum_bytes: int) -> OCRResult: ...


def unsafe_path(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def read_utf8_verified(path: Path, maximum: int) -> tuple[str, str]:
    if unsafe_path(path) or not path.is_file():
        raise ProviderError("Text source is not a safe regular file", code="unsafe_input")
    before = path.stat()
    if before.st_size > maximum:
        raise ProviderError(f"Text capture exceeds the {maximum}-byte limit", code="input_too_large")
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            total += len(chunk)
            if total > maximum:
                raise ProviderError(f"Text capture exceeds the {maximum}-byte limit", code="input_too_large")
            digest.update(chunk)
            chunks.append(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_dev, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_dev, after.st_ino
    ) or total != before.st_size:
        raise ProviderError("Text source changed while it was being read", code="input_changed")
    try:
        return b"".join(chunks).decode("utf-8-sig"), digest.hexdigest()
    except UnicodeDecodeError as exc:
        raise ProviderError("Text capture must use UTF-8", code="invalid_utf8") from exc


def safe_metadata(value: Any, *, maximum_bytes: int = 8192, maximum_string: int = 512) -> dict[str, Any]:
    """Keep provider diagnostics bounded and free of arbitrary nested objects."""
    if not isinstance(value, dict):
        return {}
    forbidden = ("authorization", "credential", "api_key", "api-key", "token", "secret", "cookie", "password")

    def clean(item: Any, depth: int = 0) -> Any:
        if depth > 4:
            return "[truncated]"
        if isinstance(item, str):
            return " ".join(item.split())[:maximum_string]
        if isinstance(item, bool) or item is None:
            return item
        if isinstance(item, (int, float)):
            return item
        if isinstance(item, list):
            return [clean(entry, depth + 1) for entry in item[:64]]
        if isinstance(item, dict):
            return {
                str(key)[:80]: "[redacted]" if any(word in str(key).lower() for word in forbidden) else clean(entry, depth + 1)
                for key, entry in sorted(item.items(), key=lambda pair: str(pair[0]))[:64]
            }
        return str(item)[:maximum_string]

    result = clean(value)
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(encoded) > maximum_bytes:
        return {"diagnostics": "[truncated]"}
    return result if isinstance(result, dict) else {}
