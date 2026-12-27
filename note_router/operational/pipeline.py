from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import hashlib
import json
import mimetypes
import os
import re
import shutil
import stat
import subprocess
import threading
import time
import uuid

from .config import ConfigurationError, OperationalConfig, ensure_safe_directory
from .destinations import DestinationProfileError
from .models import NoteObject, OCRResult, ProcessingResult, RouteDecision
from .store import OperationalStore, StoreError
from .memory import suggest as correction_suggestion
from .preprocess import preprocess_image
from .planner import build_planner_bundle, validate_planner_data
from .providers import ProviderError, ProviderRegistry
from .adapters import AdapterRegistry, DestinationDeliveryError


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".txt", ".md"
}
_IMAGE_EXTENSIONS = SUPPORTED_EXTENSIONS - {".txt", ".md"}
_LINE_PREFIXES = {
    "task": ("task:", "todo:", "to-do:", "[ ]", "☐"),
    "idea": ("idea:",),
    "prompt": ("prompt:",),
    "reference": ("note:", "reference:", "ref:"),
}
_TAG_RE = re.compile(r"(?<!\w)#[TIPK](?!\w)", re.IGNORECASE)
_SAFE_TITLE_RE = re.compile(r"[^\w .,'()&+\-]+", re.UNICODE)
_LIST_MARKER_RE = re.compile(r"^(?:[-*•]+|\d+[.)])\s*")
# Deliberately narrow English imperatives, not a general part-of-speech classifier.
_ACTION_RE = re.compile(
    r"^(?:please\s+)?(?:"
    r"(?:add|book|bring|buy|call|check|clean|contact|create|email|finish|fix|"
    r"install|make|pay|prepare|read|renew|repair|replace|review|schedule|send|"
    r"submit|take|test|update|wash|write)\s+"
    r"(?:a|an|the|my|our|your|this|that|these|those|some)\s+\w"
    r"|(?:buy|fix)\s+\w"
    r"|(?:go\s+to|work\s+on|pick\s+up|take\s+out)\s+\w"
    r"|(?:ask|tell|remind)\s+\w+(?:\s+\w+)*\s+to\s+\w"
    r")", re.IGNORECASE,
)
_PERSON_ACTION_RE = re.compile(
    r"^(?i:please\s+)?(?i:call|email|text|contact)\s+([A-Z][a-z]+)"
    r"(?:[.!]?|\s+(?i:about|to|regarding)\s+.+)$"
)
_TIMED_ACTION_RE = re.compile(
    r"^(?:please\s+)?(?:shower|exercise|stretch|walk|rest|relax)\s+"
    r"(?:today|tomorrow|tonight|now)[.!]?$", re.IGNORECASE,
)
_TELL_ACTION_RE = re.compile(
    r"^(?:please\s+)?(?:tell|remind)\s+(?:(?:my|our|your|the)\s+)?\w+\s+"
    r"(?:that\s+\w|(?:he|she|they|we|you|it)\s+\w)", re.IGNORECASE,
)
_REFERENCE_SENTENCE_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|can|could|should|would|will|means|refers|"
    r"contains|requires|provides|represents|returns|uses)\b", re.IGNORECASE,
)
_ACTION_NOUNS = {"address", "addresses", "buffer", "center", "client", "convention",
                 "frame", "graph", "message", "messages", "order", "orders", "protocol",
                 "signal", "signals", "site", "stack", "type"}


class IngestionError(RuntimeError):
    """Raised when a capture cannot be preserved and verified safely."""


class OCRUnavailable(RuntimeError):
    """Raised when no configured local OCR path can read a capture."""

    def __init__(self, message: str, *, code: str = "provider_unavailable") -> None:
        super().__init__(message)
        self.code = code


_RECOGNITION_REASON_CODES = frozenset({
    "provider_unavailable",
    "provider_timeout",
    "invalid_provider_output",
    "empty_recognition",
    "unsafe_input",
    "transcription_invalid",
    "interpretation_empty",
    "recognition_failed",
})


def _stable_recognition_reason(exc: Exception, *, stage: str = "recognition") -> str:
    """Map provider internals to a bounded, reviewed evidence code.

    Exception messages remain useful operator diagnostics, but are deliberately not used to
    construct durable reason codes.
    """
    raw_code = getattr(exc, "code", None)
    if isinstance(raw_code, str) and raw_code in _RECOGNITION_REASON_CODES:
        return raw_code
    if stage == "interpretation":
        return "interpretation_empty"
    provider_codes = {
        "unavailable": "provider_unavailable",
        "unknown_provider": "provider_unavailable",
        "start_failed": "provider_unavailable",
        "termination_failed": "provider_unavailable",
        "nonzero_exit": "provider_unavailable",
        "timeout": "provider_timeout",
        "invalid_output": "invalid_provider_output",
        "stdout_too_large": "invalid_provider_output",
        "stderr_too_large": "invalid_provider_output",
        "empty_output": "empty_recognition",
        "empty_text": "empty_recognition",
        "unsafe_input": "unsafe_input",
        "input_changed": "unsafe_input",
        "input_too_large": "unsafe_input",
        "invalid_utf8": "transcription_invalid",
    }
    if isinstance(raw_code, str):
        return provider_codes.get(raw_code, "recognition_failed")
    return "provider_unavailable" if isinstance(exc, OCRUnavailable) else "recognition_failed"


def _validate_outbox_target(root: Path, path: Path, *, create_parent: bool) -> None:
    """Prove an outbox target and all ancestors are non-link, contained runtime paths."""
    root = Path(root)
    path = Path(path)
    try:
        path.relative_to(root)
        resolved_root = ensure_safe_directory(root, create=False)
        resolved_parent = ensure_safe_directory(
            path.parent, root=root, create=create_parent
        )
        resolved_target = path.resolve(strict=False)
    except (ConfigurationError, OSError, ValueError) as exc:
        raise StoreError("Local outbox path is unsafe or escaped its configured root") from exc
    if (
        resolved_parent != resolved_root
        and resolved_root not in resolved_parent.parents
    ):
        raise StoreError("Local outbox directory escaped its configured root")
    if resolved_target == resolved_root or resolved_root not in resolved_target.parents:
        raise StoreError("Local outbox artifact escaped its configured root")
    if _is_unsafe_file(path) or (path.exists() and not path.is_file()):
        raise StoreError("Local outbox artifact target is a link, reparse point, or non-file")


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _media_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _is_unsafe_file(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _bounded_sha256(path: Path, maximum: int) -> tuple[str, int]:
    if _is_unsafe_file(path):
        raise IngestionError("Symbolic links and reparse-point files are rejected")
    before = path.stat()
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    if not path.is_file():
        raise IngestionError("Capture is not a regular file")
    if before.st_size <= 0:
        raise IngestionError("Capture is empty")
    if before.st_size > maximum:
        raise IngestionError(f"Capture exceeds the {maximum}-byte limit")
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > maximum:
                raise IngestionError(f"Capture grew beyond the {maximum}-byte limit")
            digest.update(chunk)
    if _is_unsafe_file(path):
        raise IngestionError("Capture became a link or reparse point while it was being hashed")
    after = path.stat()
    if before_identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise IngestionError("Capture changed while it was being hashed")
    if total != before.st_size:
        raise IngestionError("Capture length changed while it was being hashed")
    return digest.hexdigest(), total


def _atomic_preserved_copy(source: Path, target: Path, expected_hash: str, maximum: int) -> None:
    if _is_unsafe_file(source) or not source.is_file():
        raise IngestionError("Source became an unsafe file before preservation")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        existing_hash, _ = _bounded_sha256(target, maximum)
        if existing_hash != expected_hash:
            raise IngestionError(f"Managed source conflicts with recorded hash: {target}")
        return
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    digest = hashlib.sha256()
    total = 0
    before = source.stat()
    before_identity = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
    try:
        with source.open("rb") as reader, temporary.open("xb") as writer:
            while True:
                chunk = reader.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > maximum:
                    raise IngestionError(f"Capture grew beyond the {maximum}-byte limit")
                digest.update(chunk)
                writer.write(chunk)
            writer.flush()
            os.fsync(writer.fileno())
        if _is_unsafe_file(source):
            raise IngestionError("Capture became a link or reparse point while it was being copied")
        after = source.stat()
        if before_identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise IngestionError("Capture changed while it was being copied")
        if total != before.st_size or digest.hexdigest() != expected_hash:
            raise IngestionError("Preserved copy did not match the claimed source")
        try:
            os.link(temporary, target)
        except FileExistsError:
            existing_hash, existing_bytes = _bounded_sha256(target, maximum)
            if existing_hash != expected_hash or existing_bytes != total:
                raise IngestionError(f"Managed source conflicts with recorded hash: {target}")
    finally:
        temporary.unlink(missing_ok=True)


def preserve_transcription(
    config: OperationalConfig,
    capture_id: str,
    supplied: str | Path,
    *,
    provider: str,
    expected_parent: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Preserve exact transcription bytes and return redaction-safe provenance metadata."""
    candidate = Path(supplied).expanduser()
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    if _is_unsafe_file(candidate):
        raise IngestionError("Transcription links and reparse points are rejected")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise IngestionError("Transcription source is unavailable") from exc
    if not resolved.is_file() or _is_unsafe_file(resolved):
        raise IngestionError("Transcription source is not a safe regular file")
    if expected_parent is not None and resolved.parent != expected_parent.resolve(strict=True):
        raise IngestionError("Transcription source escaped its expected directory")
    digest, byte_length = _bounded_sha256(resolved, config.max_file_bytes)
    root = (config.data_dir / "transcriptions" / capture_id).resolve()
    target = root / f"{digest}.txt"
    if target.parent.resolve() != root:
        raise IngestionError("Transcription destination escaped its managed root")
    _atomic_preserved_copy(resolved, target, digest, config.max_file_bytes)
    verified, verified_bytes = _bounded_sha256(target, config.max_file_bytes)
    if verified != digest or verified_bytes != byte_length:
        raise IngestionError("Preserved transcription failed post-copy verification")
    attempted_at = utc_now()
    safe_name = re.sub(r"[^A-Za-z0-9._ -]+", "_", resolved.name).strip(" .")[:255]
    if not safe_name:
        safe_name = "transcription.txt"
    identity = f"sha256:{digest}"
    metadata = {
        "provider": provider,
        "transcription_sha256": digest,
        "byte_length": byte_length,
        "preserved_relative_path": target.relative_to(config.data_dir).as_posix(),
        "source_filename": safe_name,
        "attempted_at": attempted_at,
        "content_identity": identity,
        "extraction_attempt_id": "xtr_" + hashlib.sha256(
            f"{capture_id}\0{provider}\0{identity}".encode("utf-8")
        ).hexdigest()[:24],
    }
    return target, metadata


def _atomic_write(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    digest = hashlib.sha256(data).hexdigest()
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def _read_text(path: Path, maximum: int) -> str:
    text,_ = _read_text_verified(path,maximum)
    return text


def _read_text_verified(path: Path, maximum: int) -> tuple[str,str]:
    if path.is_symlink() or not path.is_file(): raise IngestionError("Text source is not a safe regular file")
    before=path.stat(); digest=hashlib.sha256(); chunks=[]; total=0
    with path.open("rb") as handle:
        while chunk:=handle.read(1024*1024):
            total+=len(chunk)
            if total>maximum: raise IngestionError(f"Text capture exceeds the {maximum}-byte limit")
            chunks.append(chunk); digest.update(chunk)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or total!=before.st_size:
        raise IngestionError("Text source changed while it was being read")
    raw=b"".join(chunks)
    try:
        return raw.decode("utf-8-sig"),digest.hexdigest()
    except UnicodeDecodeError as exc:
        raise IngestionError("Text capture must use UTF-8") from exc


def _ready_for_ingestion(path: Path) -> bool:
    """Best-effort exclusive open probe; strong for ordinary restrictive Windows writers."""
    if os.name != "nt":
        return True
    import ctypes
    from ctypes import wintypes

    create_file = ctypes.windll.kernel32.CreateFileW
    create_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    create_file.restype = wintypes.HANDLE
    handle = create_file(str(path), 0x80000000, 0, None, 3, 0x80, None)
    invalid = wintypes.HANDLE(-1).value
    if handle == invalid:
        return False
    ctypes.windll.kernel32.CloseHandle(handle)
    return True


def _tesseract(path: Path) -> OCRResult:
    # Compatibility helper retained for integrations and tests; the implementation is now the
    # normalized provider rather than an ad-hoc subprocess branch.
    from .providers import TesseractProvider

    try:
        return TesseractProvider().recognize(path, 25 * 1024 * 1024)
    except ProviderError as exc:
        raise OCRUnavailable(str(exc), code=_stable_recognition_reason(exc)) from exc


def extract_text(source: Path, managed: Path, maximum: int) -> OCRResult:
    suffix = source.suffix.lower()
    if suffix in {".txt", ".md"}:
        text,_ = _read_text_verified(managed, maximum); text=text.strip()
        if not text:
            raise OCRUnavailable("Text capture contains no routable text", code="empty_recognition")
        return OCRResult(text, "plain-text", 1.0, {})
    return _tesseract(managed)


def _clean_line(line: str) -> str:
    line = _TAG_RE.sub("", line).strip()
    line = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", line)
    line = re.sub(r"^(?:\[\s*\]|☐)\s*", "", line)
    for prefixes in _LINE_PREFIXES.values():
        for prefix in prefixes:
            if line.lower().startswith(prefix.lower()):
                line = line[len(prefix):].strip()
                break
    return re.sub(r"\s+", " ", line).strip()


def _is_action_statement(line: str) -> bool:
    line = _LIST_MARKER_RE.sub("", line.strip())
    if re.search(r"[:=]|\s[-–—]\s", line):
        return False
    words = re.findall(r"\w+", line.lower())
    if words and words[0] == "please":
        words = words[1:]
    if len(words) < 2 or words[1] in _ACTION_NOUNS:
        return False
    # A fact inside an instruction to tell someone is still part of an action.
    if _TELL_ACTION_RE.match(line):
        return True
    if _REFERENCE_SENTENCE_RE.search(line):
        return False
    return bool(_ACTION_RE.match(line) or _PERSON_ACTION_RE.fullmatch(line)
                or _TIMED_ACTION_RE.fullmatch(line))


def _infer_kind(line: str) -> tuple[str, str | None]:
    tag_match = _TAG_RE.search(line)
    if tag_match:
        tag = tag_match.group(0).upper()
        return {"#T": "task", "#I": "idea", "#P": "prompt", "#K": "reference"}[tag], tag
    lowered = _LIST_MARKER_RE.sub("", line.strip()).lower()
    for kind, prefixes in _LINE_PREFIXES.items():
        if lowered.startswith(prefixes):
            return kind, None
    if line.rstrip().endswith("?"):
        return "question", None
    if _is_action_statement(line):
        return "task", None
    return "reference", None


def interpret(capture_id: str, text: str, confidence: float) -> list[NoteObject]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    objects: list[NoteObject] = []
    for index, raw in enumerate(lines):
        kind, explicit_tag = _infer_kind(raw)
        content = _clean_line(raw)
        if not content:
            continue
        title = _SAFE_TITLE_RE.sub("", content).strip()[:100] or f"{kind.title()} from note"
        object_id = "obj_" + hashlib.sha256(
            f"{capture_id}\0{index}\0{kind}\0{content}".encode("utf-8")
        ).hexdigest()[:24]
        object_confidence = max(0.0, min(float(confidence), 1.0))
        if explicit_tag:
            object_confidence = max(object_confidence, 0.98)
        inferred_action = kind == "task" and explicit_tag is None and _is_action_statement(raw)
        if inferred_action:
            object_confidence = min(object_confidence, 0.85)
        objects.append(
            NoteObject(
                id=object_id,
                capture_id=capture_id,
                kind=kind,
                title=title,
                content=content,
                confidence=object_confidence,
                payload={
                    "source_line": raw,
                    "line_index": index,
                    "explicit_tag": explicit_tag,
                    "inference": explicit_tag is None,
                    **({"inferred_action": True} if inferred_action else {}),
                },
            )
        )
    return objects


class OperationalRouter:
    def __init__(self, config: OperationalConfig, *, failure_hook=None):
        self.config = config
        self.config.ensure()
        self.store = OperationalStore(config.database_path, mutation_failure_hook=failure_hook)
        self.rules = config.load_rules()
        self.destination_profiles = config.load_destination_profiles()
        self.provider_profiles = config.load_provider_profiles()
        self.providers = ProviderRegistry.from_profiles(self.provider_profiles)
        self.adapters = AdapterRegistry(
            data_dir=config.data_dir,
            artifact_for=self._artifact_for,
            write_artifact=self._write_outbox_artifact,
        )
        self._mutation_lock = threading.RLock()
        self._failure_hook = failure_hook
        self._stability: dict[Path, tuple[tuple[Any, ...], float, int]] = {}
        self._completed: dict[Path, tuple[tuple[Any, ...], str, str]] = {}

    def _failpoint(self, stage: str) -> None:
        if self._failure_hook:
            self._failure_hook(stage)

    def _record_stage_timing(self, capture_id: str, stage: str, started: float, *, provider: str | None = None) -> float:
        duration = max(0.0, round((time.perf_counter() - started) * 1000.0, 3))
        self.store.record_stage_timing(capture_id, stage, duration, utc_now(), provider=provider)
        return duration

    def reload_rules(self) -> None:
        self.rules = self.config.load_rules()

    def reload_destinations(self) -> list[dict[str, Any]]:
        """Swap profiles only after their complete file has validated."""
        registry = self.config.load_destination_profiles()
        self.destination_profiles = registry
        return self.list_destinations()

    def reload_providers(self) -> list[dict[str, Any]]:
        profiles = self.config.load_provider_profiles()
        registry = ProviderRegistry.from_profiles(profiles)
        self.provider_profiles = profiles
        self.providers = registry
        return self.providers.statuses()

    def list_destinations(self) -> list[dict[str, Any]]:
        attempts = self.store.delivery_attempts(limit=200)
        latest_attempts: dict[str, dict[str, Any]] = {}
        for attempt in reversed(attempts):
            latest_attempts[str(attempt["profile_id"])] = attempt
        result = self.destination_profiles.public(self.store.latest_profile_health())
        for item in result:
            attempt = latest_attempts.get(str(item["id"]))
            if attempt:
                item["last_delivery"] = {
                    "status": attempt["status"],
                    "requested_mode": attempt["requested_mode"],
                    "actual_delivery_mode": attempt["actual_delivery_mode"],
                    "fallback_reason": attempt["fallback_reason"],
                    "completed_at": attempt["completed_at"],
                }
        return result

    def list_providers(self) -> list[dict[str, Any]]:
        return self.providers.statuses()

    def decide(self, obj: NoteObject) -> RouteDecision:
        thresholds = self.rules["thresholds"]
        assert isinstance(thresholds, dict)
        auto_threshold = float(thresholds["auto_route"])
        explicit_tag = obj.payload.get("explicit_tag")
        if explicit_tag:
            tag_routes = self.rules["tag_routes"]
            assert isinstance(tag_routes, dict)
            selected = tag_routes.get(str(explicit_tag).upper())
            if selected:
                assert isinstance(selected, dict)
                return RouteDecision(
                    str(selected["destination"]), str(selected["route_key"]),
                    max(obj.confidence, 0.98), f"explicit handwritten tag {explicit_tag}", True,
                )
        learned = correction_suggestion(obj, self.store.correction_examples(), auto_threshold)
        if learned is not None:
            if obj.payload.get("inferred_action"):
                return RouteDecision(
                    learned.destination, learned.route_key, min(obj.confidence, learned.confidence),
                    f"{learned.reason}; inferred action requires review", False,
                )
            return learned
        kind_routes = self.rules["kind_routes"]
        assert isinstance(kind_routes, dict)
        selected = kind_routes.get(obj.kind)
        if not isinstance(selected, dict):
            return RouteDecision("unrouted", "Inbox", obj.confidence, "no configured kind route", False)
        confidence = min(obj.confidence, 0.94 if obj.kind != "reference" else 0.88)
        if obj.payload.get("inferred_action"):
            return RouteDecision(
                str(selected["destination"]), str(selected["route_key"]), confidence,
                "inferred action requires review", False,
            )
        return RouteDecision(
            str(selected["destination"]), str(selected["route_key"]), confidence,
            f"configured {obj.kind} route", confidence >= auto_threshold,
        )

    def checkpoint_existing_text_capture(
        self,
        capture_id: str,
        checkpoint_root: str | Path,
        requested_capabilities: list[str],
        *,
        purpose: str = "evaluation",
    ) -> dict[str, Any]:
        """Opt-in, no-dispatch attachment of an already preserved text capture.

        This never invokes recognition, interpretation or delivery. The
        separate passive session adapter checks the managed original bytes and
        persists an inert source-bound plan outside runtime and Git.
        """
        from .capture_sessions import checkpoint_existing_text_capture

        return checkpoint_existing_text_capture(
            self, capture_id, checkpoint_root,
            requested_capabilities, purpose=purpose,
        )

    def checkpoint_reviewed_text_handoff(
        self,
        capture_id: str,
        checkpoint_root: str | Path,
        requested_capabilities: list[str],
        request: Any,
        result: Any,
        *,
        purpose: str = "evaluation",
    ) -> dict[str, Any]:
        """Bind independently supplied semantic evidence to an existing plan.

        Revalidates HNR's immutable managed text original. The semantic result
        remains review-required; no route, Folio or destination operation runs.
        """
        from .capture_sessions import checkpoint_reviewed_text_handoff

        return checkpoint_reviewed_text_handoff(
            self, capture_id, checkpoint_root, requested_capabilities,
            request, result, purpose=purpose,
        )

    def inspect_existing_text_capture_checkpoint(
        self,
        capture_id: str,
        checkpoint_root: str | Path,
        requested_capabilities: list[str],
        *,
        purpose: str = "evaluation",
    ) -> dict[str, Any]:
        """Read-only source/checkpoint reconciliation; no session transition.

        Returns private source and immutable stage digests only, not content,
        approval, delivery authority or a claimed downstream receipt.
        """
        from .capture_sessions import inspect_existing_text_capture_checkpoint

        return inspect_existing_text_capture_checkpoint(
            self, capture_id, checkpoint_root, requested_capabilities,
            purpose=purpose,
        )

    def process_path(self, source: str | Path) -> ProcessingResult:
        with self._mutation_lock:
            return self._process_path(Path(source))

    def _process_path(self, source: Path) -> ProcessingResult:
        source = source.expanduser().resolve()
        if not source.exists() or not source.is_file():
            raise FileNotFoundError(source)
        suffix = source.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise IngestionError(f"Unsupported capture type: {suffix or '<none>'}")
        digest, _ = _bounded_sha256(source, self.config.max_file_bytes)
        existing = self.store.get_capture_by_hash(digest)
        if existing:
            managed = Path(existing["managed_path"])
            try:
                if managed.exists():
                    managed_digest, _ = _bounded_sha256(managed, self.config.max_file_bytes)
                    if managed_digest != digest:
                        raise IngestionError("Existing managed source conflicts with recorded hash")
                else:
                    _atomic_preserved_copy(source, managed, digest, self.config.max_file_bytes)
                capture = self.store.get_capture(existing["id"]) or existing
                if capture.get("objects"):
                    extractions=capture.get("extractions",[])
                    expected=(interpret(existing["id"],extractions[-1]["text"],
                                        extractions[-1]["confidence"]) if extractions and extractions[-1]["text"] else [])
                    missing_route=any(self.store.latest_route_for_object(obj["id"]) is None
                                      and obj["status"]!="dismissed" for obj in capture["objects"])
                    if (expected and len(expected)!=len(capture["objects"])) or missing_route:
                        message="Existing capture has partial structured state; repair is required"
                        self.store.update_capture(existing["id"],status="partial",error=message,updated_at=utc_now())
                        raise StoreError(message)
                    self.recover_routes(existing["id"])
                    refreshed=self.store.get_capture(existing["id"]) or capture
                    return ProcessingResult(existing["id"],refreshed["status"],duplicate=True,
                        object_ids=[obj["id"] for obj in refreshed.get("objects",[])])
                return self._recognize_and_persist(capture, source, managed, duplicate=True)
            except Exception as exc:
                self.store.update_capture(existing["id"], error=str(exc), updated_at=utc_now())
                raise

        capture_id = "cap_" + digest[:24]
        now = utc_now()
        managed = self.config.originals_dir / f"{capture_id}{suffix}"
        record = {
            "id": capture_id,
            "sha256": digest,
            "source_path": str(source),
            "managed_path": str(managed),
            "media_type": _media_type(source),
            "status": "processing",
            "error": None,
            "captured_at": now,
            "created_at": now,
            "updated_at": now,
        }
        claimed, created = self.store.claim_capture(record)
        self._failpoint("after_capture_claim")
        if not created:
            return self._process_path(source)

        try:
            _atomic_preserved_copy(source, managed, digest, self.config.max_file_bytes)
            self._failpoint("after_managed_copy")
            return self._recognize_and_persist(record, source, managed)
        except Exception as exc:
            self.store.update_capture(
                capture_id, status="failed", error=str(exc), updated_at=utc_now()
            )
            raise

    def _recognize_and_persist(self, capture: dict[str, Any], source: Path, managed: Path,
                               *, duplicate: bool = False, ocr_override: OCRResult | None = None) -> ProcessingResult:
        capture_id=str(capture["id"]); suffix=managed.suffix.lower()
        recognition_source=managed
        preprocessing: dict[str, Any]={"status":"not-applicable"}
        failure_stage = "recognition"
        try:
            sidecar_ocr: OCRResult | None = None
            if suffix in _IMAGE_EXTENSIONS and ocr_override is None:
                sidecar = source.with_suffix(".txt")
                if sidecar.exists() or sidecar.is_symlink():
                    preserved, metadata = preserve_transcription(
                        self.config, capture_id, sidecar,
                        provider="sidecar-transcription", expected_parent=source.parent,
                    )
                    try:
                        text, verified_hash = _read_text_verified(
                            preserved, self.config.max_file_bytes
                        )
                        if verified_hash != metadata["transcription_sha256"]:
                            raise IngestionError(
                                "Preserved transcription hash changed before recognition"
                            )
                        text = text.strip()
                        if not text:
                            raise OCRUnavailable(
                                "Sidecar transcription contains no routable text",
                                code="transcription_invalid",
                            )
                    except (IngestionError, OCRUnavailable) as exc:
                        metadata.update({
                            "error": str(exc),
                            "failure_stage": "recognition",
                            "reason_code": (
                                "unsafe_input"
                                if isinstance(exc, IngestionError)
                                else _stable_recognition_reason(exc)
                            ),
                        })
                        self.store.insert_extraction(
                            capture_id, "", "sidecar-transcription-failure", 0.0,
                            metadata, metadata["attempted_at"],
                        )
                        self.store.update_capture(
                            capture_id, status="needs_review", error=str(exc), updated_at=utc_now()
                        )
                        return ProcessingResult(
                            capture_id, "needs_review", duplicate=duplicate, errors=[str(exc)]
                        )
                    sidecar_ocr = self.providers.recognize(
                        preserved, self.config.max_file_bytes, provider_id="preserved-transcription"
                    )
                    sidecar_ocr.text = text
                    sidecar_ocr.engine = "sidecar-transcription"
                    sidecar_ocr.confidence = 0.99
                    sidecar_ocr.metadata.update(metadata)
            if suffix in _IMAGE_EXTENSIONS:
                preprocess_started = time.perf_counter()
                processed=self.config.processed_dir/f"{capture_id}.png"
                preprocessing=preprocess_image(managed,processed)
                preprocessing["duration_ms"] = self._record_stage_timing(capture_id, "preprocessing", preprocess_started)
                if preprocessing["status"]=="processed":
                    recognition_source=processed
                    self.store.update_capture(capture_id,processed_path=str(processed),
                        processed_sha256=preprocessing["sha256"],updated_at=utc_now())
            recognition_started = time.perf_counter()
            if ocr_override is not None:
                ocr = ocr_override
            elif sidecar_ocr is not None:
                ocr = sidecar_ocr
            elif suffix in {".txt", ".md"}:
                ocr = self.providers.recognize(recognition_source, self.config.max_file_bytes, provider_id="plain-text")
            else:
                # Preserve the legacy seam for the default provider set while making configured
                # providers operational—not merely visible to status and benchmarks.
                if self.provider_profiles.get("providers"):
                    ocr = self.providers.recognize(recognition_source, self.config.max_file_bytes)
                else:
                    ocr = extract_text(source, recognition_source, self.config.max_file_bytes)
            ocr.metadata["recognition_duration_ms"] = self._record_stage_timing(
                capture_id, "recognition", recognition_started, provider=ocr.engine
            )
            ocr.metadata["preprocessing"]=preprocessing
            self.store.insert_extraction(capture_id,ocr.text,ocr.engine,ocr.confidence,ocr.metadata,utc_now())
            self._failpoint("after_extraction")
            failure_stage = "interpretation"
            interpretation_started = time.perf_counter()
            objects=interpret(capture_id,ocr.text,ocr.confidence)
            self._record_stage_timing(capture_id, "interpretation", interpretation_started, provider=ocr.engine)
            if not objects:
                raise OCRUnavailable(
                    "OCR produced no routable objects", code="interpretation_empty"
                )
            prepared=[]; automatic=[]
            failure_stage = "routing"
            routing_started = time.perf_counter()
            for obj in objects:
                decision=self.decide(obj); now=utc_now()
                delivery_id="delivery_"+hashlib.sha256(
                    f"{obj.id}\0{decision.destination}\0{decision.route_key}".encode()).hexdigest()[:28]
                prepared.append(({
                    "id":obj.id,"capture_id":obj.capture_id,"kind":obj.kind,"title":obj.title,
                    "content":obj.content,"confidence":obj.confidence,"payload":obj.payload,
                    "status":"proposed" if decision.auto_route else "needs_review",
                    "created_at":now,"updated_at":now},{
                    "object_id":obj.id,"delivery_id":delivery_id,"destination":decision.destination,
                    "route_key":decision.route_key,"confidence":decision.confidence,"reason":decision.reason,
                    "status":"proposed","created_at":now,"updated_at":now}))
                automatic.append(decision.auto_route)
            self._record_stage_timing(capture_id, "route_decision", routing_started)
            self._failpoint("after_object_preparation")
            route_ids=self.store.insert_object_route_batch(prepared,failure_hook=self._failure_hook)
            self.store.update_capture(capture_id,status="partial",error=None,updated_at=utc_now())
            errors=[]
            self._failpoint("before_first_delivery")
            for index,(route_id,auto) in enumerate(zip(route_ids,automatic)):
                if auto:
                    try: self.deliver_route(route_id)
                    except Exception as exc: errors.append(f"{prepared[index][0]['id']}: {exc}")
                    if index==0: self._failpoint("after_first_delivery")
            self._failpoint("before_final_capture_reconciliation")
            status=self.store.reconcile_capture(capture_id,utc_now())
            return ProcessingResult(capture_id,status,duplicate=duplicate,
                object_ids=[item[0]["id"] for item in prepared],errors=errors)
        except (OCRUnavailable, ProviderError) as exc:
            reason_code = _stable_recognition_reason(exc, stage=failure_stage)
            engine = "recognition-failure" if failure_stage == "recognition" else "interpretation-failure"
            self.store.insert_extraction(capture_id,"",engine,0.0,
                {"error":str(exc),"failure_stage":failure_stage,
                 "reason_code":reason_code,"preprocessing":preprocessing},utc_now())
            self.store.update_capture(capture_id,status="needs_review",error=str(exc),updated_at=utc_now())
            return ProcessingResult(capture_id,"needs_review",duplicate=duplicate,errors=[str(exc)])

    def _artifact_for(
        self, route: dict[str, Any], *, outbox_dir: Path | None = None
    ) -> tuple[Path, bytes]:
        outbox = outbox_dir or self.config.outbox_dir
        envelope = {
            "schema_version": 1,
            "delivery_id": route["delivery_id"],
            "destination": route["destination"],
            "route_key": route["route_key"],
            "source": {
                "capture_id": route["capture_id"],
                "object_id": route["object_id"],
                "kind": route["kind"],
            },
            "object": {
                "title": route["title"],
                "content": route["content"],
                "confidence": route["object_confidence"],
                "payload": route["payload"],
            },
            "routing": {
                "confidence": route["confidence"],
                "reason": route["reason"],
            },
        }
        destination = str(route["destination"])
        if destination == "planner_buckets":
            stable_route = dict(route)
            stable_route["updated_at"] = stable_route["created_at"]
            payload = validate_planner_data(self._planner_bundle([stable_route]))
            path = outbox / destination / f"{route['delivery_id']}.json"
            return path, (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if destination == "prompt_vault":
            prompt = {
                "schema_version": 2,
                "title": route["title"],
                "content": route["content"],
                "tags": sorted({str(tag).lower() for tag in route["payload"].get("tags", [])}),
                "category": route["route_key"],
                "capture_id": route["capture_id"],
                "object_id": route["object_id"],
                "delivery_id": route["delivery_id"],
                "created_at": route["created_at"],
                "updated_at": route["created_at"],
                "provenance": {"system": "handwritten-note-router", "kind": route["kind"]},
            }
            path = outbox / destination / f"{route['delivery_id']}.json"
            return path, self._prompt_bytes(prompt)
        if destination == "knowledge":
            path = outbox / destination / f"{route['delivery_id']}.md"
            return path, self._knowledge_bytes(route)
        path = outbox / destination / f"{route['delivery_id']}.json"
        return path, (json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")

    @staticmethod
    def _prompt_bytes(prompt: dict[str, Any]) -> bytes:
        required={"schema_version","title","content","tags","category","capture_id","object_id",
                  "delivery_id","created_at","updated_at","provenance"}
        if set(prompt)!=required or prompt["schema_version"]!=2 or not isinstance(prompt["tags"],list):
            raise StoreError("Prompt Vault staging payload failed validation")
        return (json.dumps(prompt,ensure_ascii=False,indent=2,sort_keys=True)+"\n").encode("utf-8")

    @staticmethod
    def _knowledge_bytes(route: dict[str, Any]) -> bytes:
        return (f"---\nschema_version: 1\ndelivery_id: {route['delivery_id']}\n"
                f"capture_id: {route['capture_id']}\nobject_id: {route['object_id']}\n"
                f"route_key: {route['route_key']}\n---\n\n# {route['title']}\n\n{route['content']}\n").encode("utf-8")

    @staticmethod
    def _planner_bundle(routes: list[dict[str, Any]]) -> dict[str, Any]:
        return build_planner_bundle(routes)

    def export_planner(self, target: Path | None = None) -> Path:
        data = self.planner_export_bytes()
        destination = target or (self.config.outbox_dir / "PlannerDataV2.json")
        _atomic_write(destination, data)
        return destination

    def planner_export_bytes(self) -> bytes:
        with self.store.connection() as db:
            rows = db.execute("""
                SELECT r.*, o.capture_id, o.kind, o.title, o.content,
                       o.confidence AS object_confidence, o.payload_json
                FROM routes r JOIN note_objects o ON o.id=r.object_id
                WHERE r.destination='planner_buckets' AND r.status='delivered'
                  AND r.is_active=1 AND o.status!='dismissed'
                ORDER BY r.delivery_id
            """).fetchall()
        routes = []
        for row in rows:
            item = dict(row); item["payload"] = json.loads(item.pop("payload_json")); routes.append(item)
        return (json.dumps(validate_planner_data(self._planner_bundle(routes)), ensure_ascii=False,
                           indent=2, sort_keys=True) + "\n").encode("utf-8")

    def _write_outbox_artifact(self, route: dict[str, Any]) -> tuple[Path, str]:
        """Publish once, or verify that a concurrent publisher wrote identical bytes."""
        path, data = self._artifact_for(route)
        expected_sha = hashlib.sha256(data).hexdigest()
        conflict = f"Existing artifact conflicts with delivery identity {route['delivery_id']}"
        _validate_outbox_target(self.config.outbox_dir, path, create_parent=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            # Retain the established atomic-write fault-injection boundary while publishing the
            # final delivery name create-if-absent below. The temporary name is unique and may be
            # replaced safely; the evidence-bearing destination never is.
            _atomic_write(temporary, data)
            _validate_outbox_target(self.config.outbox_dir, temporary, create_parent=False)
            try:
                # A hard-link publish is create-if-absent: it cannot replace evidence that won
                # the destination name between an earlier check and this publication attempt.
                _validate_outbox_target(self.config.outbox_dir, path, create_parent=False)
                os.link(temporary, path)
            except FileExistsError:
                try:
                    _validate_outbox_target(self.config.outbox_dir, path, create_parent=False)
                    actual_sha, actual_size = _bounded_sha256(path, len(data))
                except (IngestionError, OSError) as exc:
                    raise StoreError(conflict) from exc
                if actual_size != len(data) or actual_sha != expected_sha:
                    raise StoreError(conflict)
            except OSError as exc:
                raise StoreError("Local outbox artifact could not be published safely") from exc
            _validate_outbox_target(self.config.outbox_dir, path, create_parent=False)
            try:
                actual_sha, actual_size = _bounded_sha256(path, len(data))
            except (IngestionError, OSError) as exc:
                raise StoreError("Local outbox artifact failed post-publication verification") from exc
            if actual_size != len(data) or actual_sha != expected_sha:
                raise StoreError(conflict)
            _validate_outbox_target(self.config.outbox_dir, path, create_parent=False)
        finally:
            try:
                _validate_outbox_target(
                    self.config.outbox_dir, temporary, create_parent=False
                )
            except StoreError:
                # Never follow a directory swapped to a link/reparse point just to clean up a
                # temporary name. The runtime will fail closed; a now-unreachable private temp
                # stays with the original safe directory rather than deleting outside evidence.
                pass
            else:
                temporary.unlink(missing_ok=True)
        return path, expected_sha

    def _planner_handoff_routes(self, current: dict[str, Any]) -> list[dict[str, Any]]:
        """Aggregate only current/previously delivered active Planner routes."""
        routes = []
        for route in self.store.active_delivery_routes():
            if route["destination"] != "planner_buckets":
                continue
            if int(route["id"]) == int(current["id"]):
                routes.append(current)
            elif route["status"] == "delivered":
                routes.append(route)
        if not any(int(route["id"]) == int(current["id"]) for route in routes):
            routes.append(current)
        return sorted(routes, key=lambda item: str(item["delivery_id"]))

    def destination_health(self, profile_id: str) -> dict[str, Any]:
        profile = self.destination_profiles.get(profile_id)
        adapter = self.adapters.for_profile(profile)
        try:
            observation = adapter.health()
        except DestinationDeliveryError as exc:
            observation = {"status": exc.code, "detail": str(exc)}
        status = str(observation.get("status", "unknown"))[:120]
        detail = observation.get("detail") or observation.get("reason") or status
        self.store.record_profile_health(
            profile.id, profile.adapter, status, profile.credential_available, detail, utc_now()
        )
        return {"profile": profile.id, "credential_available": profile.credential_available, **observation}

    def destination_dry_run(self, profile_id: str, route: dict[str, Any]) -> dict[str, Any]:
        profile = self.destination_profiles.get(profile_id)
        adapter = self.adapters.for_profile(profile)
        result = adapter.dry_run(route)
        return {"profile": profile.id, "credential_available": profile.credential_available, **result}

    def destination_dry_run_fixture(self, profile_id: str, fixture: dict[str, Any] | None = None) -> dict[str, Any]:
        profile = self.destination_profiles.get(profile_id)
        fixture = fixture or {}
        title = str(fixture.get("title", "Dry-run prompt"))[:200] or "Dry-run prompt"
        content = str(fixture.get("content", "Dry-run content"))[:100_000] or "Dry-run content"
        route_key = str(fixture.get("route_key", "Inbox"))[:120] or "Inbox"
        tags = fixture.get("tags", [])
        if not isinstance(tags, list):
            raise ValueError("dry-run tags must be an array")
        route = {
            "id": 0,
            "delivery_id": "delivery_dry_run_" + hashlib.sha256(profile.id.encode("utf-8")).hexdigest()[:28],
            "destination": profile.destination,
            "route_key": route_key,
            "capture_id": "dry-run-capture",
            "object_id": "dry-run-object",
            "kind": "prompt" if profile.adapter == "prompt_vault" else "task",
            "title": title,
            "content": content,
            "object_confidence": 1.0,
            "confidence": 1.0,
            "reason": "dry run",
            "status": "proposed",
            "attempt_count": 1,
            "created_at": "1970-01-01T00:00:00+00:00",
            "updated_at": "1970-01-01T00:00:00+00:00",
            "payload": {"tags": [str(tag)[:80] for tag in tags[:20]]},
        }
        return self.destination_dry_run(profile_id, route)

    def _planner_handoff_profile(self, profile_id: str | None = None):
        if profile_id is not None:
            profile = self.destination_profiles.get(profile_id)
        else:
            profiles = [
                item for item in self.destination_profiles.profiles
                if item.adapter == "planner" and item.delivery_mode == "handoff" and item.enabled
            ]
            if not profiles:
                raise StoreError("No enabled Planner handoff profile is configured")
            profile = sorted(profiles, key=lambda item: item.id)[0]
        if profile.adapter != "planner" or profile.delivery_mode != "handoff":
            raise StoreError("Selected profile is not a Planner handoff profile")
        if not profile.enabled:
            raise StoreError("Selected Planner handoff profile is disabled")
        return profile

    def planner_handoff(self, profile_id: str | None = None) -> dict[str, Any]:
        """Write bounded contract-valid bundles without changing Planner storage or route state."""
        profile = self._planner_handoff_profile(profile_id)
        adapter = self.adapters.for_profile(profile)
        routes = [route for route in self.store.active_delivery_routes() if route["destination"] == "planner_buckets" and route["status"] == "delivered"]
        if not routes:
            return {"profile": profile.id, "delivery_count": 0, "status": "no-delivered-planner-routes"}
        bundles = []
        for route in routes:
            started = utc_now()
            try:
                outcome = adapter.deliver(route, aggregate_routes=routes)
            except DestinationDeliveryError as exc:
                self.store.record_delivery_attempt(
                    route_id=int(route["id"]), profile_id=profile.id, adapter="planner",
                    requested_mode="handoff", actual_delivery_mode="handoff", status="failed",
                    attempt_number=max(1, int(route["attempt_count"])), started_at=started,
                    completed_at=utc_now(), error=str(exc),
                    response_metadata={"reason_code": exc.code},
                )
                from .planner import PlannerContractError
                raise PlannerContractError(str(exc)) from exc
            self.store.record_delivery_attempt(
                route_id=int(route["id"]), profile_id=profile.id, adapter="planner", requested_mode="handoff",
                actual_delivery_mode="handoff", status=outcome.status, attempt_number=max(1, int(route["attempt_count"])),
                started_at=started, completed_at=utc_now(), external_ref=outcome.external_ref,
                response_metadata=outcome.response_metadata,
            )
            bundles.append({"delivery_id": route["delivery_id"], "status": outcome.status, "reference": outcome.external_ref})
        return {"profile": profile.id, "delivery_count": len(bundles), "bundles": bundles, "contract": "PlannerDataV2"}

    def planner_show_handoff(self, profile_id: str | None = None) -> dict[str, Any]:
        profile = self._planner_handoff_profile(profile_id)
        adapter = self.adapters.for_profile(profile)
        return {"profile": profile.id, **adapter.show_handoff()}  # type: ignore[attr-defined]

    def planner_open_handoff(self, profile_id: str | None = None) -> dict[str, Any]:
        profile = self._planner_handoff_profile(profile_id)
        adapter = self.adapters.for_profile(profile)
        adapter.open_handoff()  # type: ignore[attr-defined]
        return {"profile": profile.id, "opened": True}

    def deliver_route(self, route_id: int) -> dict[str, Any]:
        with self._mutation_lock:
            route = self.store.get_route(route_id)
            if route is None:
                raise KeyError(route_id)
            latest = self.store.latest_route_for_object(route["object_id"])
            if latest is None or int(latest["id"]) != route_id:
                raise StoreError(f"Route {route_id} is obsolete and cannot be delivered")
            if route["status"] == "delivered":
                external_ref = str(route.get("external_ref") or "")
                # Direct Prompt Vault and external Planner handoff references do not point into
                # this runtime, so recovery must not invent a local artifact for them.
                if external_ref.startswith(("prompt-vault:", "planner-handoff:")):
                    self.store.update_object_status(route["object_id"], "routed", utc_now())
                    return self.store.get_route(route_id) or route
                path, data = self._artifact_for(route)
                expected_sha = hashlib.sha256(data).hexdigest()
                existing_sha = None
                existing_size = None
                if path.is_file():
                    try:
                        existing_sha, existing_size = _bounded_sha256(path, len(data))
                    except (IngestionError, OSError):
                        pass
                if existing_size == len(data) and existing_sha == expected_sha:
                    if (route.get("artifact_sha256") != expected_sha
                            or route.get("external_ref") != str(path)):
                        self.store.finish_route(
                            route_id, status="delivered", now=utc_now(),
                            external_ref=str(path), artifact_sha256=expected_sha,
                        )
                    else:
                        self.store.update_object_status(route["object_id"], "routed", utc_now())
                    return self.store.get_route(route_id) or route
                self.store.reactivate_route(route_id, utc_now())
            self.store.begin_route_attempt(route_id, utc_now())
            started_at = utc_now()
            delivery_started = time.perf_counter()
            try:
                route = self.store.get_route(route_id)
                assert route is not None
                profile = self.destination_profiles.select(str(route["destination"]))
                if profile is None:
                    raise DestinationDeliveryError("No enabled destination profile is available", code="profile_unavailable")
                adapter = self.adapters.for_profile(profile)
                aggregate = self._planner_handoff_routes(route) if profile.adapter == "planner" else None
                try:
                    outcome = adapter.deliver(route, aggregate_routes=aggregate)
                    completed_at = utc_now()
                    self.store.record_delivery_attempt(
                        route_id=route_id, profile_id=profile.id, adapter=profile.adapter,
                        requested_mode=profile.delivery_mode, actual_delivery_mode=outcome.actual_delivery_mode,
                        status=outcome.status, attempt_number=int(route["attempt_count"]), started_at=started_at,
                        completed_at=completed_at, http_status=outcome.http_status, request_id=outcome.request_id,
                        destination_object_id=outcome.destination_object_id, external_ref=outcome.external_ref,
                        fallback_reason=outcome.fallback_reason, response_metadata=outcome.response_metadata,
                    )
                except DestinationDeliveryError as exc:
                    failed_at = utc_now()
                    self.store.record_delivery_attempt(
                        route_id=route_id, profile_id=profile.id, adapter=profile.adapter,
                        requested_mode=profile.delivery_mode, actual_delivery_mode=profile.delivery_mode,
                        status="failed", attempt_number=int(route["attempt_count"]), started_at=started_at,
                        completed_at=failed_at, http_status=exc.http_status, request_id=exc.request_id,
                        fallback_reason=None, error=str(exc),
                        response_metadata={"reason_code": exc.code, **exc.response_metadata},
                    )
                    if profile.failure_policy != "outbox_fallback" or profile.delivery_mode == "outbox":
                        raise
                    try:
                        path, artifact_sha = self._write_outbox_artifact(route)
                    except (OSError, RuntimeError) as fallback_exc:
                        fallback_completed_at = utc_now()
                        self.store.record_delivery_attempt(
                            route_id=route_id, profile_id=profile.id, adapter="outbox",
                            requested_mode=profile.delivery_mode, actual_delivery_mode="outbox", status="failed",
                            attempt_number=int(route["attempt_count"]), started_at=failed_at,
                            completed_at=fallback_completed_at, fallback_reason=exc.code,
                            error="Local outbox fallback failed without overwriting existing evidence",
                            response_metadata={"reason_code": "outbox_conflict", "fallback_from": exc.code},
                        )
                        raise DestinationDeliveryError(
                            "Local outbox fallback failed without overwriting existing evidence",
                            code="outbox_conflict", response_metadata={"fallback_from": exc.code},
                        ) from fallback_exc
                    # The fallback file was written through the same conflict-aware mechanism;
                    # record it without attempting another destination-specific direct call.
                    completed_at = utc_now()
                    self.store.record_delivery_attempt(
                        route_id=route_id, profile_id=profile.id, adapter="outbox",
                        requested_mode=profile.delivery_mode, actual_delivery_mode="outbox", status="delivered",
                        attempt_number=int(route["attempt_count"]), started_at=failed_at, completed_at=completed_at,
                        external_ref=str(path), fallback_reason=exc.code,
                        response_metadata={"artifact": path.name, "artifact_sha256": artifact_sha},
                    )
                    from .adapters.base import DeliveryResult
                    outcome = DeliveryResult("delivered", "outbox", external_ref=str(path), response_metadata={"artifact_sha256": artifact_sha}, fallback_reason=exc.code)
                except StoreError as exc:
                    # Preserve the v0.2 StoreError/message contract for local generation and
                    # conflict failures while adding the v0.3 durable adapter-attempt evidence.
                    failed_at = utc_now()
                    reason_code = "outbox_conflict" if "conflict" in str(exc).lower() else "outbox_error"
                    self.store.record_delivery_attempt(
                        route_id=route_id, profile_id=profile.id, adapter=profile.adapter,
                        requested_mode=profile.delivery_mode, actual_delivery_mode="outbox",
                        status="failed", attempt_number=int(route["attempt_count"]),
                        started_at=started_at, completed_at=failed_at, error=str(exc),
                        response_metadata={"reason_code": reason_code},
                    )
                    raise
                self.store.finish_route(
                    route_id,
                    status="delivered",
                    now=utc_now(),
                    external_ref=outcome.external_ref,
                    artifact_sha256=(outcome.response_metadata.get("artifact_sha256") if outcome.actual_delivery_mode == "outbox" else None),
                )
                self._record_stage_timing(str(route["capture_id"]), "delivery", delivery_started, provider=profile.adapter)
            except Exception as exc:
                try:
                    self.store.finish_route(
                        route_id, status="failed", now=utc_now(), error=str(exc)
                    )
                except Exception:
                    pass
                try:
                    self._record_stage_timing(str(route.get("capture_id", "")), "delivery", delivery_started, provider="failed")
                except Exception:
                    pass
                raise
            return self.store.get_route(route_id) or {}

    def retry_capture(self, capture_id: str, transcription: str | Path | None = None) -> ProcessingResult:
        """Retry recognition from the immutable managed source without re-ingestion."""
        with self._mutation_lock:
            capture = self.store.get_capture(capture_id)
            if capture is None:
                raise KeyError(capture_id)
            if capture["objects"]:
                raise StoreError("Capture retry is unsafe because structured objects already exist")
            managed = Path(capture["managed_path"])
            digest, _ = _bounded_sha256(managed, self.config.max_file_bytes)
            if digest != capture["sha256"]:
                raise IngestionError("Managed source no longer matches the recorded capture hash")
            source=Path(capture["source_path"])
            if transcription is not None:
                target,metadata=preserve_transcription(
                    self.config,capture_id,transcription,provider="operator-transcription"
                )
                sidecar_hash=str(metadata["transcription_sha256"])
                attempt_at=str(metadata["attempted_at"])
                try:
                    text,verified_hash=_read_text_verified(target,self.config.max_file_bytes)
                    if verified_hash!=sidecar_hash:
                        raise IngestionError("Preserved transcription hash changed before recognition")
                    text=text.strip()
                    if not text:
                        raise OCRUnavailable(
                            "Operator transcription contains no routable text",
                            code="transcription_invalid",
                        )
                except (IngestionError,OCRUnavailable) as exc:
                    metadata.update({
                        "error": str(exc),
                        "failure_stage": "recognition",
                        "reason_code": (
                            "unsafe_input"
                            if isinstance(exc, IngestionError)
                            else _stable_recognition_reason(exc)
                        ),
                    })
                    self.store.insert_extraction(
                        capture_id,"","operator-transcription-failure",0.0,metadata,attempt_at
                    )
                    self.store.update_capture(
                        capture_id,status="needs_review",error=str(exc),updated_at=utc_now()
                    )
                    return ProcessingResult(capture_id,"needs_review",duplicate=True,errors=[str(exc)])
                ocr=OCRResult(text,"operator-transcription",1.0,metadata)
                return self._recognize_and_persist(
                    capture,source,managed,duplicate=True,ocr_override=ocr
                )
            return self._recognize_and_persist(capture,source,managed,duplicate=True)

    def retry_route(self, route_id: int) -> dict[str, Any]:
        return self.deliver_route(route_id)

    def recover_routes(self, capture_id: str | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        attempted: set[int] = set()
        for route in self.store.recoverable_routes(capture_id):
            try:
                route_id=int(route["id"]); attempted.add(route_id)
                results.append(self.deliver_route(route_id))
            except Exception as exc:
                results.append({"id": route["id"], "status": "failed", "error": str(exc)})
        for inconsistency in self.delivery_inconsistencies(capture_id):
            route_id=int(inconsistency["route_id"])
            if route_id in attempted:
                continue
            try:
                results.append(self.deliver_route(route_id))
            except Exception as exc:
                results.append({"id":route_id,"status":"failed","error":str(exc)})
        capture_ids={str(route["capture_id"]) for route in self.store.active_delivery_routes(capture_id)}
        for capture_id in capture_ids:
            self.store.reconcile_capture(capture_id,utc_now())
        return results

    def delivery_inconsistencies(
        self,
        capture_id: str | None = None,
        *,
        artifact_outbox: Path | None = None,
        reference_outbox: Path | None = None,
    ) -> list[dict[str, Any]]:
        findings=[]
        for route in self.store.active_delivery_routes(capture_id):
            if route["status"]!="delivered":
                continue
            try:
                if str(route.get("external_ref") or "").startswith(("prompt-vault:", "planner-handoff:")):
                    continue
                path,data=self._artifact_for(route,outbox_dir=artifact_outbox)
                expected_reference_path,_=self._artifact_for(
                    route,outbox_dir=reference_outbox or artifact_outbox
                )
                expected=hashlib.sha256(data).hexdigest()
                if not path.is_file():
                    issue="artifact_missing"
                else:
                    try:
                        actual, actual_size = _bounded_sha256(path, len(data))
                    except (IngestionError, OSError):
                        issue="artifact_conflict"
                    else:
                        if actual_size != len(data) or actual!=expected: issue="artifact_conflict"
                        elif not route.get("artifact_sha256"): issue="checksum_missing"
                        elif route["artifact_sha256"]!=expected: issue="checksum_conflict"
                        elif route.get("external_ref")!=str(expected_reference_path): issue="external_reference_mismatch"
                        else: continue
            except Exception as exc:
                issue=f"artifact_generation_error: {exc}"
            findings.append({"route_id":route["id"],"delivery_id":route["delivery_id"],"issue":issue})
        return findings

    def approve_object(self, object_id: str) -> dict[str, Any]:
        with self._mutation_lock:
            obj = self.store.get_object(object_id)
            if obj is None:
                raise KeyError(object_id)
            route = self.store.latest_route_for_object(object_id)
            if route is None:
                raise StoreError("Object has no proposed route")
            if route["status"] == "delivered":
                self.store.reconcile_capture(obj["capture_id"], utc_now())
                return self.store.get_object(object_id) or obj
            self.deliver_route(int(route["id"]))
            return self.store.get_object(object_id) or {}

    def reroute_object(
        self,
        object_id: str,
        destination: str,
        route_key: str = "Inbox",
        note: str | None = None,
    ) -> dict[str, Any]:
        with self._mutation_lock:
            if destination not in {"planner_buckets", "prompt_vault", "knowledge", "unrouted"}:
                raise ValueError(f"Unsupported destination: {destination}")
            route_key = route_key.strip()
            if not route_key or len(route_key) > 120:
                raise ValueError("route_key must contain 1-120 characters")
            obj = self.store.get_object(object_id)
            if obj is None:
                raise KeyError(object_id)
            previous = self.store.latest_route_for_object(object_id)
            now = utc_now()
            delivery_id = "delivery_" + hashlib.sha256(
                f"{object_id}\0{destination}\0{route_key}".encode("utf-8")
            ).hexdigest()[:28]
            if previous and previous["delivery_id"]==delivery_id:
                self.deliver_route(int(previous["id"]))
                return self.store.get_object(object_id) or {}
            new_route_id,_=self.store.activate_route_with_correction(object_id,{
                "delivery_id":delivery_id,"destination":destination,"route_key":route_key,
                "confidence":1.0,"reason":"user correction","created_at":now,"updated_at":now},{
                "prior_destination":previous["destination"] if previous else None,
                "prior_route_key":previous["route_key"] if previous else None,
                "corrected_destination":destination,"corrected_route_key":route_key,
                "note":note,"created_at":now})
            self.deliver_route(new_route_id)
            return self.store.get_object(object_id) or {}

    def dismiss_object(self, object_id: str) -> dict[str, Any]:
        self.store.update_object_status(object_id, "dismissed", utc_now())
        return self.store.get_object(object_id) or {}

    def scan_once(self, *, force: bool = False) -> list[ProcessingResult]:
        results: list[ProcessingResult] = []
        now = time.monotonic()
        seen: set[Path] = set()
        for path in sorted(self.config.inbox_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if path.suffix.lower() == ".txt" and any(
                path.with_suffix(extension).exists() for extension in _IMAGE_EXTENSIONS
            ):
                continue
            try:
                unit=[path]
                if path.suffix.lower() in _IMAGE_EXTENSIONS and path.with_suffix(".txt").is_file():
                    unit.append(path.with_suffix(".txt"))
                signature=[]
                for item in unit:
                    stat=item.stat()
                    signature.extend((item.name,stat.st_size,stat.st_mtime_ns,
                                      getattr(stat,"st_dev",None),getattr(stat,"st_ino",None)))
                key=path.resolve(); seen.add(key); current=tuple(signature)
                completed=self._completed.get(key)
                if completed and completed[0]==current:
                    continue
                if completed:
                    self._completed.pop(key,None)
                observed=self._stability.get(key)
                if not force:
                    if observed is None or observed[0] != current:
                        self._stability[key]=(current,now,1); continue
                    self._stability[key]=(current,observed[1],observed[2]+1)
                    if observed[2]+1 < 2 or now-observed[1] < self.config.stable_seconds: continue
                if not all(_ready_for_ingestion(item) for item in unit):
                    continue
                result=self.process_path(path); results.append(result)
                if result.status in {"routed","needs_review","dismissed"}:
                    self._completed[key]=(current,result.capture_id,result.status)
                self._stability.pop(key,None)
            except Exception as exc:
                results.append(ProcessingResult("", "failed", errors=[f"{path.name}: {exc}"]))
        for key in set(self._stability)-seen:
            self._stability.pop(key,None)
        for key in set(self._completed)-seen:
            self._completed.pop(key,None)
        return results

    def watch_forever(self, stop_event: threading.Event | None = None) -> None:
        stop_event = stop_event or threading.Event()
        while not stop_event.is_set():
            self.scan_once()
            stop_event.wait(self.config.poll_seconds)

    def status(self) -> dict[str, Any]:
        state = self.store.status()
        executable = shutil.which("tesseract")
        state.update(
            {
                "data_dir": "configured",
                "inbox_dir": "configured",
                "rules_path": self.config.rules_path.name,
                "tesseract": Path(executable).name if executable else None,
                "destinations": self.list_destinations(),
                "providers": self.list_providers(),
                "latest_stage_timings": self.store.latest_stage_timings(limit=20),
                "latest_acceptance": self.store.latest_acceptance(),
                "benchmarks": self.store.benchmark_runs(limit=10),
            }
        )
        return state
