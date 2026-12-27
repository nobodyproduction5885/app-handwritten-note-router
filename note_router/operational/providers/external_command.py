"""Optional, disabled-by-default trusted local extension boundary."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import math
import os
import re
import subprocess
import threading
import time

from ..models import OCRResult
from .base import ProviderError, ProviderStatus, safe_metadata, unsafe_path


_CONFIG_KEYS = {
    "id", "enabled", "executable", "arguments", "timeout_seconds", "max_stdout_bytes",
    "max_stderr_bytes", "response_format",
}
EXTERNAL_PROVIDER_ID_RE = re.compile(r"^[a-z][a-z0-9-]{2,63}$")
RESERVED_PROVIDER_IDS = frozenset({"plain-text", "preserved-transcription", "tesseract"})
_MAX_EXECUTABLE_PATH = 2048
_MAX_JSON_NESTING = 64


def _json_nesting_within_limit(raw: bytes) -> bool:
    """Bound decoder structure without counting brackets embedded in JSON strings."""
    depth = 0
    quoted = False
    escaped = False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 0x5C:  # backslash
                escaped = True
            elif byte == 0x22:  # double quote
                quoted = False
            continue
        if byte == 0x22:
            quoted = True
        elif byte in (0x5B, 0x7B):  # [ {
            depth += 1
            if depth > _MAX_JSON_NESTING:
                return False
        elif byte in (0x5D, 0x7D):  # ] }
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and not quoted


def _unsafe_executable_path(path: Path) -> bool:
    """Reject a configured executable reached through any existing link/reparse ancestor."""
    for candidate in (path, *path.parents):
        if (candidate.exists() or candidate.is_symlink()) and unsafe_path(candidate):
            return True
    return False


@dataclass(frozen=True, slots=True)
class ExternalCommandConfig:
    id: str
    enabled: bool
    executable: Path
    arguments: tuple[str, ...]
    timeout_seconds: float
    max_stdout_bytes: int
    max_stderr_bytes: int
    response_format: str

    @classmethod
    def from_dict(cls, value: object) -> "ExternalCommandConfig":
        if not isinstance(value, dict):
            raise ProviderError("External provider configuration must be an object", code="invalid_config")
        unknown = set(value) - _CONFIG_KEYS
        if unknown:
            raise ProviderError(f"Unknown external provider field(s): {', '.join(sorted(unknown))}", code="invalid_config")
        required = _CONFIG_KEYS
        if set(value) != required:
            raise ProviderError("External provider configuration has missing fields", code="invalid_config")
        identifier = value["id"]
        if not isinstance(identifier, str) or not EXTERNAL_PROVIDER_ID_RE.fullmatch(identifier):
            raise ProviderError("External provider id must use lowercase letters, digits, and hyphens", code="invalid_config")
        if identifier in RESERVED_PROVIDER_IDS:
            raise ProviderError("External provider id collides with a built-in provider", code="invalid_config")
        enabled = value["enabled"]
        if not isinstance(enabled, bool):
            raise ProviderError("External provider enabled must be boolean", code="invalid_config")
        executable_raw = value["executable"]
        if (
            not isinstance(executable_raw, str)
            or not 1 <= len(executable_raw) <= _MAX_EXECUTABLE_PATH
            or executable_raw != executable_raw.strip()
            or any(ord(character) < 32 for character in executable_raw)
        ):
            raise ProviderError("External provider executable path is invalid", code="invalid_config")
        normalized_path = executable_raw.replace("/", "\\")
        if normalized_path.startswith(("\\\\", "\\?\\", "\\.\\")):
            raise ProviderError(
                "External provider executable must use a local filesystem path",
                code="invalid_config",
            )
        try:
            executable = Path(executable_raw)
        except (OSError, TypeError, ValueError) as exc:
            raise ProviderError("External provider executable path is invalid", code="invalid_config") from exc
        if not executable.is_absolute():
            raise ProviderError("External provider executable must be an absolute path", code="invalid_config")
        # A portable backup may legitimately reference an executable that is not installed on the
        # restore host.  Structural configuration remains valid; status/run fail closed until a
        # safe regular file appears at the reviewed absolute path.
        if _unsafe_executable_path(executable) or (executable.exists() and not executable.is_file()):
            raise ProviderError("External provider executable must be absent or a safe regular file", code="invalid_config")
        raw_args = value["arguments"]
        if (
            not isinstance(raw_args, list)
            or not raw_args
            or len(raw_args) > 32
            or not all(
                isinstance(item, str)
                and len(item) <= 512
                and not any(ord(character) < 32 for character in item)
                for item in raw_args
            )
        ):
            raise ProviderError("External provider arguments must be a bounded nonempty string array", code="invalid_config")
        if sum(item.count("{input}") for item in raw_args) != 1:
            raise ProviderError("External provider arguments must contain exactly one {input} placeholder", code="invalid_config")
        if any("{" in item.replace("{input}", "") or "}" in item.replace("{input}", "") for item in raw_args):
            raise ProviderError("External provider supports only the {input} placeholder", code="invalid_config")
        timeout_raw = value["timeout_seconds"]
        if isinstance(timeout_raw, bool) or not isinstance(timeout_raw, (int, float)):
            raise ProviderError("External provider timeout_seconds must be numeric", code="invalid_config")
        timeout = float(timeout_raw)
        if not math.isfinite(timeout) or not 0.1 <= timeout <= 300.0:
            raise ProviderError("External provider timeout_seconds must be between 0.1 and 300", code="invalid_config")
        limits: list[int] = []
        for key in ("max_stdout_bytes", "max_stderr_bytes"):
            candidate = value[key]
            if isinstance(candidate, bool) or not isinstance(candidate, int) or not 1 <= candidate <= 4 * 1024 * 1024:
                raise ProviderError(f"External provider {key} must be an integer between 1 and 4194304", code="invalid_config")
            limits.append(candidate)
        if value["response_format"] != "json":
            raise ProviderError("External provider response_format must be json", code="invalid_config")
        return cls(identifier, enabled, executable, tuple(raw_args), timeout, limits[0], limits[1], "json")

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "enabled": self.enabled,
            "executable": self.executable.name,
            "arguments": list(self.arguments),
            "timeout_seconds": self.timeout_seconds,
            "max_stdout_bytes": self.max_stdout_bytes,
            "max_stderr_bytes": self.max_stderr_bytes,
            "response_format": self.response_format,
        }


class _BoundedReader(threading.Thread):
    def __init__(self, stream, maximum: int) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.maximum = maximum
        self.data = bytearray()
        self.overflow = False

    def run(self) -> None:
        try:
            while True:
                # Ask for at most one byte beyond the safe limit.  This keeps process output
                # bounded even before the parent kills an overflowing child.
                remaining = self.maximum + 1 - len(self.data)
                if remaining <= 0:
                    self.overflow = True
                    return
                chunk = self.stream.read(min(8192, remaining))
                if not chunk:
                    return
                self.data.extend(chunk)
                if len(self.data) > self.maximum:
                    self.overflow = True
                    return
        finally:
            try:
                self.stream.close()
            except OSError:
                pass


class ExternalCommandProvider:
    """Runs a configured local executable without a shell or inherited secret environment."""

    def __init__(self, config: ExternalCommandConfig) -> None:
        self.config = config
        self.id = config.id

    def status(self) -> ProviderStatus:
        available = (
            self.config.enabled
            and self.config.executable.is_file()
            and not _unsafe_executable_path(self.config.executable)
        )
        reason = None if available else ("disabled" if not self.config.enabled else "executable_unavailable")
        return ProviderStatus(
            self.id, available, self.config.executable.name, ("configured-input",), enabled=self.config.enabled,
            diagnostics={"trusted_local_extension": True, "reason": reason, "response_format": self.config.response_format},
        )

    def supports(self, source: Path) -> bool:
        return self.config.enabled

    def _environment(self) -> dict[str, str]:
        # No process credentials, user profile, or proxy variables are deliberately inherited.
        environment = {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
        for key in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
            value = os.environ.get(key)
            if value:
                environment[key] = value
        return environment

    def recognize(self, source: Path, maximum_bytes: int) -> OCRResult:
        status = self.status()
        if not status.available:
            raise ProviderError("External command provider is unavailable", code="unavailable")
        if unsafe_path(source) or not source.is_file():
            raise ProviderError("External command input is not a safe regular file", code="unsafe_input")
        if source.stat().st_size > maximum_bytes:
            raise ProviderError(f"External command input exceeds the {maximum_bytes}-byte limit", code="input_too_large")
        # The input path is generated by this application and is substituted into exactly one
        # argument; no command string is ever parsed or shell-expanded.
        command = [str(self.config.executable)] + [item.replace("{input}", str(source)) for item in self.config.arguments]
        started = time.perf_counter()
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                shell=False, env=self._environment(), cwd=str(self.config.executable.parent),
            )
        except OSError as exc:
            raise ProviderError("External command could not be started", code="start_failed") from exc
        assert process.stdout is not None and process.stderr is not None
        stdout = _BoundedReader(process.stdout, self.config.max_stdout_bytes)
        stderr = _BoundedReader(process.stderr, self.config.max_stderr_bytes)
        stdout.start(); stderr.start()
        timed_out = False
        try:
            while process.poll() is None:
                if stdout.overflow or stderr.overflow:
                    process.kill()
                    break
                if time.perf_counter() - started > self.config.timeout_seconds:
                    timed_out = True
                    process.kill()
                    break
                time.sleep(0.01)
            return_code = process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            process.kill()
            return_code = process.wait(timeout=2.0)
        finally:
            stdout.join(timeout=2.0); stderr.join(timeout=2.0)
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if timed_out:
            raise ProviderError("External command provider timed out", code="timeout")
        if stdout.overflow:
            raise ProviderError("External command provider stdout exceeded its limit", code="stdout_too_large")
        if stderr.overflow:
            raise ProviderError("External command provider stderr exceeded its limit", code="stderr_too_large")
        if return_code != 0:
            # A trusted extension may echo source text or local paths to stderr. Persist only the
            # bounded return code; raw process output is never promoted into router diagnostics.
            raise ProviderError(f"External command provider failed with exit code {return_code}", code="nonzero_exit")
        raw_output = bytes(stdout.data)
        if not _json_nesting_within_limit(raw_output):
            raise ProviderError("External command provider must emit strict UTF-8 JSON", code="invalid_output")
        try:
            value = json.loads(raw_output.decode("utf-8", errors="strict"))
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            RecursionError,
            ValueError,
            OverflowError,
        ) as exc:
            # Python's bounded JSON input can still fail outside JSONDecodeError: deeply nested
            # structures raise RecursionError, and integer digit limits raise ValueError. Keep
            # every parser failure inside the provider boundary without retaining raw output.
            raise ProviderError("External command provider must emit strict UTF-8 JSON", code="invalid_output") from exc
        if not isinstance(value, dict) or set(value) != {"text", "confidence", "metadata"}:
            raise ProviderError("External command provider JSON must contain only text, confidence, and metadata", code="invalid_output")
        text = value["text"]
        confidence = value["confidence"]
        if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > maximum_bytes:
            raise ProviderError("External command provider text is invalid or too large", code="invalid_output")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ProviderError("External command provider confidence must be between 0 and 1", code="invalid_output")
        try:
            numeric_confidence = float(confidence)
        except (ValueError, OverflowError) as exc:
            raise ProviderError(
                "External command provider confidence must be between 0 and 1",
                code="invalid_output",
            ) from exc
        if not 0.0 <= numeric_confidence <= 1.0:
            raise ProviderError("External command provider confidence must be between 0 and 1", code="invalid_output")
        metadata = safe_metadata(value["metadata"], maximum_bytes=8192)
        metadata.update({
            "provider_id": self.id,
            "executable": self.config.executable.name,
            "command_mode": "argument-list",
            "duration_ms": duration_ms,
            "exit_status": return_code,
        })
        return OCRResult(text.strip(), self.id, numeric_confidence, metadata)
