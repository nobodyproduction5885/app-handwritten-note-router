"""Private-corpus manifests, deterministic quality metrics, and redacted evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import hashlib
import json
import math
import os
import stat
import tempfile

from .config import OperationalConfig
from .pipeline import IngestionError, OperationalRouter, utc_now


class CorpusError(ValueError):
    pass


_KINDS = {"task", "idea", "prompt", "question", "reference"}
_V1_EXPECT = {"ocr_substrings", "object_kinds", "destinations", "route_keys", "review"}
_V2_CASE_KEYS = {"id", "source", "expected", "capture_quality", "excluded", "labels"}
_V2_EXPECT_KEYS = {
    "normalized_transcription", "object_kinds", "object_counts", "source_line_mapping",
    "destination", "route_key", "review_state",
}
_NORMALIZER_KEYS = {"casefold", "collapse_whitespace", "strip_punctuation"}
_DEFAULT_NORMALIZER = {"casefold": True, "collapse_whitespace": True, "strip_punctuation": False}
_MAX_CORPUS_CASES = 64
_MAX_LINE_EXPECTATIONS = 10_000
_MAX_LINE_EXPECTATIONS_PER_KIND = _MAX_LINE_EXPECTATIONS // len(_KINDS)
_MAX_TRANSCRIPTION_CODEPOINTS = 512 * 1024
_MAX_TRANSCRIPTION_UTF8_BYTES = 512 * 1024
_MAX_EDIT_DISTANCE_CELLS = 4_000_000
_CORPUS_IDENTITY_VERSION = 1
_CORRECTION_RATE_DEFINITION = (
    "Proportion of included ground-truth cases with at least one applicable expectation "
    "that require correction because any supplied expectation failed or recognition or "
    "processing prevented comparison. This is not an observed operator-edit rate."
)


@dataclass(frozen=True, slots=True)
class CorpusSourceIdentity:
    path: Path
    relative_name: str
    byte_length: int
    sha256: str


@dataclass(frozen=True, slots=True)
class PreparedCorpus:
    manifest: dict[str, Any]
    manifest_path: Path
    corpus_identity: str
    sources: dict[str, CorpusSourceIdentity]
    maximum_bytes: int


def _unsafe(path: Path) -> bool:
    if path.is_symlink():
        return True
    try:
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
    except OSError:
        return False
    return bool(attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _absolute_unresolved(path: Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def _assert_safe_output_ancestors(path: Path) -> None:
    """Reject existing link/reparse ancestors before creating or replacing output."""
    cursor = _absolute_unresolved(path)
    while True:
        if cursor.exists() and (_unsafe(cursor) or not cursor.is_dir()):
            raise CorpusError("Corpus output path contains an unsafe ancestor")
        if cursor.parent == cursor:
            break
        cursor = cursor.parent


def _atomic_json_publish(path: Path, value: object, *, replace: bool) -> Path:
    """Publish complete JSON bytes from a unique temporary file.

    New migration outputs use an atomic hard-link publication so a racing file can never be
    overwritten. Generated private diagnostics use an atomic replacement after preflight.
    """
    path = _absolute_unresolved(path)
    _assert_safe_output_ancestors(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_safe_output_ancestors(path.parent)
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            if path.exists() and (not path.is_file() or _unsafe(path)):
                raise CorpusError("Corpus output target is unsafe")
            os.replace(temporary, path)
        else:
            if path.exists():
                raise CorpusError("Corpus migration destination must not already exist")
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise CorpusError("Corpus migration destination must not already exist") from exc
            except OSError as exc:
                raise CorpusError("Corpus migration output could not be published atomically") from exc
            temporary.unlink()
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _contained(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise CorpusError("Corpus source path is invalid")
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts or "\\" in relative:
        raise CorpusError("Corpus source paths must be relative and contained")
    root = root.resolve()
    resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise CorpusError("Corpus source escaped manifest directory")
    cursor = root / candidate
    while True:
        if cursor.exists() and _unsafe(cursor):
            raise CorpusError("Corpus sources may not be links or reparse points")
        if cursor == root:
            break
        cursor = cursor.parent
    return resolved


def _require_string(value: object, context: str, *, maximum: int = 400) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum or "\x00" in value:
        raise CorpusError(f"{context} must be a bounded nonempty string")
    return value


def _normalizer(value: object) -> dict[str, bool]:
    if value is None:
        return dict(_DEFAULT_NORMALIZER)
    if not isinstance(value, dict) or set(value) - _NORMALIZER_KEYS:
        raise CorpusError("normalization contains unknown fields")
    result = dict(_DEFAULT_NORMALIZER)
    for key, item in value.items():
        if not isinstance(item, bool):
            raise CorpusError(f"normalization.{key} must be boolean")
        result[key] = item
    return result


def normalize_text(value: str, policy: dict[str, bool] | None = None) -> str:
    policy = policy or _DEFAULT_NORMALIZER
    text = value
    if policy.get("casefold", True):
        text = text.casefold()
    if policy.get("strip_punctuation", False):
        text = "".join(character for character in text if character.isalnum() or character.isspace())
    if policy.get("collapse_whitespace", True):
        text = " ".join(text.split())
    return text.strip()


def levenshtein_distance(expected: str | list[str], actual: str | list[str]) -> int:
    """Deterministic O(min(n,m)) edit distance used by CER and WER."""
    left = list(expected)
    right = list(actual)
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    cells = (len(left) + 1) * (len(right) + 1)
    if cells > _MAX_EDIT_DISTANCE_CELLS:
        raise CorpusError(
            f"CER/WER comparison exceeds the {_MAX_EDIT_DISTANCE_CELLS}-cell work limit"
        )
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_value in enumerate(left, 1):
        current = [left_index]
        for right_index, right_value in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[right_index] + 1, previous[right_index - 1] + (left_value != right_value)))
        previous = current
    return previous[-1]


def character_error_rate(expected: str, actual: str) -> float:
    """CER is 0 for two empty strings, 1 for one empty string, else edits/expected chars.

    As in conventional OCR evaluation, insertions can make CER exceed 1.0 when the expected
    transcription is short.  The value is rounded only in reports, never while aggregating.
    """
    if not expected and not actual:
        return 0.0
    if not expected or not actual:
        return 1.0
    return levenshtein_distance(expected, actual) / len(expected)


def word_error_rate(expected: str, actual: str) -> float:
    expected_words = expected.split()
    actual_words = actual.split()
    if not expected_words and not actual_words:
        return 0.0
    if not expected_words or not actual_words:
        return 1.0
    return levenshtein_distance(expected_words, actual_words) / len(expected_words)


def _validate_v1(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"schema_version", "cases"} or value.get("schema_version") != 1:
        raise CorpusError("Unsupported corpus manifest")
    cases = value.get("cases")
    if not isinstance(cases, list) or not cases:
        raise CorpusError("Corpus manifest must contain at least one case")
    if len(cases) > _MAX_CORPUS_CASES:
        raise CorpusError(f"Corpus manifest exceeds the {_MAX_CORPUS_CASES}-case limit")
    normalized_cases = []
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) - {"id", "source", "expect"}:
            raise CorpusError("Malformed corpus case")
        identifier = _require_string(case.get("id"), "Corpus case id", maximum=100)
        source = _require_string(case.get("source"), "Corpus case source", maximum=240)
        expect = case.get("expect", {})
        if not isinstance(expect, dict) or set(expect) - _V1_EXPECT:
            raise CorpusError("Malformed corpus expectations")
        for key in ("ocr_substrings", "object_kinds", "destinations", "route_keys"):
            if key not in expect:
                continue
            items = expect[key]
            if (
                not isinstance(items, list)
                or len(items) > _MAX_LINE_EXPECTATIONS
                or not all(isinstance(item, str) and item for item in items)
            ):
                raise CorpusError(f"Corpus expectation {key} must be a bounded string array")
            if key == "ocr_substrings" and any(
                len(item) > _MAX_TRANSCRIPTION_CODEPOINTS
                or len(item.encode("utf-8")) > _MAX_TRANSCRIPTION_UTF8_BYTES
                for item in items
            ):
                raise CorpusError("Corpus OCR substring expectation is too large")
            if key in {"destinations", "route_keys"} and any(len(item) > 120 for item in items):
                raise CorpusError(f"Corpus expectation {key} contains an oversized value")
        if "object_kinds" in expect and any(item not in _KINDS for item in expect["object_kinds"]):
            raise CorpusError("Corpus expectation contains unsupported object kind")
        if "review" in expect and not isinstance(expect["review"], bool):
            raise CorpusError("Corpus expectation review must be boolean")
        if identifier in seen:
            raise CorpusError("Corpus case IDs must be unique")
        seen.add(identifier)
        normalized_cases.append({"id": identifier, "source": source, "expect": dict(expect)})
    return {"schema_version": 1, "cases": normalized_cases}


def _line_mapping(value: object) -> list[dict[str, Any]]:
    if value is None:
        return []
    entries: list[dict[str, Any]] = []
    if isinstance(value, dict):
        for kind, lines in value.items():
            if (
                kind not in _KINDS
                or not isinstance(lines, list)
                or len(lines) > _MAX_LINE_EXPECTATIONS_PER_KIND
            ):
                raise CorpusError("source_line_mapping must map object kinds to line arrays")
            entries.extend({"kind": kind, "line": line} for line in lines)
    elif isinstance(value, list):
        entries = value
    else:
        raise CorpusError("source_line_mapping must be an array or object")
    if len(entries) > _MAX_LINE_EXPECTATIONS:
        raise CorpusError("source_line_mapping exceeds the entry limit")
    normalized = []
    for item in entries:
        if not isinstance(item, dict) or set(item) != {"kind", "line"} or item.get("kind") not in _KINDS:
            raise CorpusError("source_line_mapping entries require kind and line")
        line = item.get("line")
        if isinstance(line, bool) or not isinstance(line, int) or line < 0 or line > 100_000:
            raise CorpusError("source_line_mapping line is invalid")
        normalized.append({"kind": item["kind"], "line": line})
    return sorted(normalized, key=lambda item: (item["kind"], item["line"]))


def _validate_object_expectation_consistency(expected: dict[str, Any]) -> None:
    """Require every supplied object-ground-truth form to encode the same kind counts."""
    representations: list[tuple[str, Counter[str]]] = []
    if "object_kinds" in expected:
        representations.append(("object_kinds", Counter(expected["object_kinds"])))
    if "object_counts" in expected:
        representations.append(("object_counts", Counter(expected["object_counts"])))
    if "source_line_mapping" in expected:
        representations.append((
            "source_line_mapping",
            Counter(item["kind"] for item in expected["source_line_mapping"]),
        ))
    if len(representations) < 2:
        return
    reference_name, reference = representations[0]
    for name, counts in representations[1:]:
        if counts != reference:
            raise CorpusError(
                f"expected.{name} is inconsistent with expected.{reference_name} kind counts"
            )


def _validate_v2(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"schema_version", "normalization", "cases"} or value.get("schema_version") != 2:
        raise CorpusError("Unsupported corpus v2 manifest")
    if not isinstance(value.get("normalization"), dict):
        raise CorpusError("normalization must be an object")
    policy = _normalizer(value["normalization"])
    raw_cases = value.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise CorpusError("Corpus manifest must contain at least one case")
    if len(raw_cases) > _MAX_CORPUS_CASES:
        raise CorpusError(f"Corpus manifest exceeds the {_MAX_CORPUS_CASES}-case limit")
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in raw_cases:
        if not isinstance(raw, dict) or set(raw) - _V2_CASE_KEYS:
            raise CorpusError("Malformed corpus v2 case")
        identifier = _require_string(raw.get("id"), "Corpus case id", maximum=100)
        source = _require_string(raw.get("source"), "Corpus case source", maximum=240)
        if identifier in seen:
            raise CorpusError("Corpus case IDs must be unique")
        seen.add(identifier)
        expected = raw.get("expected", {})
        if not isinstance(expected, dict) or set(expected) - _V2_EXPECT_KEYS:
            raise CorpusError("Malformed corpus v2 expectations")
        normalized_expected: dict[str, Any] = {}
        if "normalized_transcription" in expected:
            transcription = expected["normalized_transcription"]
            if (
                not isinstance(transcription, str)
                or len(transcription) > _MAX_TRANSCRIPTION_CODEPOINTS
                or len(transcription.encode("utf-8")) > _MAX_TRANSCRIPTION_UTF8_BYTES
            ):
                raise CorpusError("expected.normalized_transcription is invalid")
            normalized_expected["normalized_transcription"] = normalize_text(transcription, policy)
        if "object_kinds" in expected:
            kinds = expected["object_kinds"]
            if (
                not isinstance(kinds, list)
                or len(kinds) > _MAX_LINE_EXPECTATIONS
                or not all(item in _KINDS for item in kinds)
            ):
                raise CorpusError("expected.object_kinds contains an unsupported kind")
            normalized_expected["object_kinds"] = list(kinds)
        if "object_counts" in expected:
            counts = expected["object_counts"]
            if not isinstance(counts, dict) or any(kind not in _KINDS or isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= 10_000 for kind, count in counts.items()):
                raise CorpusError("expected.object_counts is invalid")
            normalized_expected["object_counts"] = {kind: counts[kind] for kind in sorted(counts)}
        if "source_line_mapping" in expected:
            normalized_expected["source_line_mapping"] = _line_mapping(expected["source_line_mapping"])
        _validate_object_expectation_consistency(normalized_expected)
        for key in ("destination", "route_key"):
            if key in expected:
                normalized_expected[key] = _require_string(expected[key], f"expected.{key}", maximum=120)
        if "review_state" in expected:
            review = expected["review_state"]
            if isinstance(review, bool):
                review = "needs_review" if review else "routed"
            if review not in {"routed", "needs_review", "partial", "dismissed"}:
                raise CorpusError("expected.review_state is invalid")
            normalized_expected["review_state"] = review
        quality = raw.get("capture_quality", {})
        if not isinstance(quality, dict) or len(quality) > 20 or any(
            not isinstance(key, str)
            or not 1 <= len(key) <= 80
            or not isinstance(item, (str, int, float, bool, type(None)))
            or (isinstance(item, str) and len(item) > 160)
            or (isinstance(item, float) and not math.isfinite(item))
            for key, item in quality.items()
        ):
            raise CorpusError("capture_quality annotations are invalid")
        excluded = raw.get("excluded", False)
        if not isinstance(excluded, bool):
            raise CorpusError("excluded must be boolean")
        labels = raw.get("labels", [])
        if (
            not isinstance(labels, list)
            or len(labels) > 20
            or not all(isinstance(label, str) and 1 <= len(label) <= 80 for label in labels)
            or len(labels) != len(set(labels))
        ):
            raise CorpusError("labels are invalid")
        cases.append({
            "id": identifier, "source": source, "expected": normalized_expected,
            "capture_quality": dict(sorted(quality.items())), "excluded": excluded, "labels": sorted(labels),
        })
    return {"schema_version": 2, "normalization": policy, "cases": cases}


def load_manifest(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file() or _unsafe(path):
        raise CorpusError("Corpus manifest is missing or unsafe")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CorpusError("Corpus manifest is invalid JSON") from exc
    if isinstance(value, dict) and value.get("schema_version") == 1:
        return _validate_v1(value)
    return _validate_v2(value)


def _bounded_source_identity(path: Path, maximum_bytes: int) -> tuple[str, int]:
    """Hash a safe regular source through one descriptor and reject concurrent mutation."""
    if isinstance(maximum_bytes, bool) or not isinstance(maximum_bytes, int) or maximum_bytes < 1:
        raise CorpusError("Corpus source byte limit is invalid")
    if _unsafe(path):
        raise CorpusError("Corpus sources may not be links or reparse points")
    try:
        before = path.stat()
    except OSError as exc:
        raise CorpusError("Corpus source is missing or unreadable") from exc
    if not stat.S_ISREG(before.st_mode):
        raise CorpusError("Corpus source must be a safe regular file")
    if before.st_size > maximum_bytes:
        raise CorpusError(f"Corpus source exceeds the {maximum_bytes}-byte limit")
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    digest = hashlib.sha256()
    total = 0
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            opened = os.fstat(handle.fileno())
            opened_identity = (
                opened.st_dev,
                opened.st_ino,
                opened.st_size,
                opened.st_mtime_ns,
            )
            if not stat.S_ISREG(opened.st_mode) or opened_identity != before_identity:
                raise CorpusError("Corpus source changed before it could be hashed")
            while chunk := handle.read(1024 * 1024):
                total += len(chunk)
                if total > maximum_bytes:
                    raise CorpusError(
                        f"Corpus source exceeds the {maximum_bytes}-byte limit"
                    )
                digest.update(chunk)
            after_handle = os.fstat(handle.fileno())
    except CorpusError:
        raise
    except OSError as exc:
        raise CorpusError("Corpus source is missing, unreadable, or unsafe") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if _unsafe(path):
        raise CorpusError("Corpus source became a link or reparse point while hashing")
    try:
        after = path.stat()
    except OSError as exc:
        raise CorpusError("Corpus source changed while it was being hashed") from exc
    after_handle_identity = (
        after_handle.st_dev,
        after_handle.st_ino,
        after_handle.st_size,
        after_handle.st_mtime_ns,
    )
    after_path_identity = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if (
        before_identity != after_handle_identity
        or before_identity != after_path_identity
        or total != before.st_size
    ):
        raise CorpusError("Corpus source changed while it was being hashed")
    return digest.hexdigest(), total


def _canonical_case_identity(
    manifest_schema_version: int,
    case: dict[str, Any],
    source: CorpusSourceIdentity,
) -> dict[str, Any]:
    if manifest_schema_version == 1:
        expect: dict[str, Any] = {}
        for key, value in sorted(case.get("expect", {}).items()):
            expect[key] = sorted(value) if isinstance(value, list) else value
        semantics: dict[str, Any] = {
            "id": case["id"],
            "source": case["source"],
            "expect": expect,
        }
    else:
        expected = dict(case.get("expected", {}))
        if "object_kinds" in expected:
            expected["object_kinds"] = sorted(expected["object_kinds"])
        semantics = {
            "id": case["id"],
            "source": case["source"],
            "expected": expected,
            "capture_quality": case.get("capture_quality", {}),
            "excluded": case.get("excluded", False),
            "labels": sorted(case.get("labels", [])),
        }
    semantics["source_bytes"] = {
        "byte_length": source.byte_length,
        "sha256": source.sha256,
    }
    return semantics


def prepare_corpus(manifest_path: Path, maximum_bytes: int) -> PreparedCorpus:
    """Validate corpus semantics and every source before any recognition can execute.

    The returned identity is content-addressed over canonical validated semantics and source
    bytes. It intentionally contains no machine path and is shared by evaluation, benchmarking,
    pseudonyms, and persisted evidence.
    """
    manifest_input = Path(manifest_path)
    manifest = load_manifest(manifest_input)
    resolved_manifest = manifest_input.resolve()
    root = resolved_manifest.parent.resolve()
    sources: dict[str, CorpusSourceIdentity] = {}
    for case in manifest["cases"]:
        case_id = str(case["id"])
        relative_name = str(case["source"])
        source_path = _contained(root, relative_name)
        digest, byte_length = _bounded_source_identity(source_path, maximum_bytes)
        sources[case_id] = CorpusSourceIdentity(
            path=source_path,
            relative_name=relative_name,
            byte_length=byte_length,
            sha256=digest,
        )
    canonical_material = {
        "identity_schema_version": _CORPUS_IDENTITY_VERSION,
        "manifest_schema_version": manifest["schema_version"],
        "normalization_policy": manifest.get(
            "normalization", dict(_DEFAULT_NORMALIZER)
        ),
        "cases": [
            _canonical_case_identity(
                int(manifest["schema_version"]), case, sources[str(case["id"])]
            )
            for case in sorted(manifest["cases"], key=lambda item: str(item["id"]))
        ],
    }
    encoded = json.dumps(
        canonical_material, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return PreparedCorpus(
        manifest=manifest,
        manifest_path=resolved_manifest,
        corpus_identity=hashlib.sha256(encoded).hexdigest(),
        sources=sources,
        maximum_bytes=maximum_bytes,
    )


def verify_corpus_source(prepared: PreparedCorpus, case_id: str) -> Path:
    """Revalidate a preflighted source against the identity before evidence is committed."""
    try:
        source = prepared.sources[case_id]
    except KeyError as exc:
        raise CorpusError("Corpus source identity is missing") from exc
    digest, byte_length = _bounded_source_identity(source.path, prepared.maximum_bytes)
    if digest != source.sha256 or byte_length != source.byte_length:
        raise CorpusError("Corpus source changed after identity preflight")
    return source.path


def verify_all_corpus_sources(prepared: PreparedCorpus) -> None:
    """Revalidate every original immediately before durable evidence is published."""
    for case in prepared.manifest["cases"]:
        verify_corpus_source(prepared, str(case["id"]))


def _snapshot_verified_source(
    source: CorpusSourceIdentity,
    destination: Path,
    maximum_bytes: int,
) -> None:
    """Copy identity-matched bytes through one no-follow descriptor into owned storage."""
    if _unsafe(source.path):
        raise CorpusError("Corpus sources may not be links or reparse points")
    try:
        before = source.path.stat()
    except OSError as exc:
        raise CorpusError("Corpus source is missing or unreadable") from exc
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum_bytes:
        raise CorpusError("Corpus source is not a bounded safe regular file")
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor: int | None = None
    digest = hashlib.sha256()
    total = 0
    try:
        descriptor = os.open(source.path, flags)
        with os.fdopen(descriptor, "rb") as reader:
            descriptor = None
            opened = os.fstat(reader.fileno())
            opened_identity = (
                opened.st_dev,
                opened.st_ino,
                opened.st_size,
                opened.st_mtime_ns,
            )
            if not stat.S_ISREG(opened.st_mode) or opened_identity != before_identity:
                raise CorpusError("Corpus source changed before it could be snapshotted")
            with destination.open("xb") as writer:
                while chunk := reader.read(1024 * 1024):
                    total += len(chunk)
                    if total > maximum_bytes:
                        raise CorpusError(
                            f"Corpus source exceeds the {maximum_bytes}-byte limit"
                        )
                    digest.update(chunk)
                    writer.write(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            after_handle = os.fstat(reader.fileno())
    except CorpusError:
        raise
    except OSError as exc:
        raise CorpusError("Corpus source could not be snapshotted safely") from exc
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if _unsafe(source.path):
        raise CorpusError("Corpus source became a link or reparse point while snapshotting")
    try:
        after = source.path.stat()
    except OSError as exc:
        raise CorpusError("Corpus source changed while it was being snapshotted") from exc
    after_handle_identity = (
        after_handle.st_dev,
        after_handle.st_ino,
        after_handle.st_size,
        after_handle.st_mtime_ns,
    )
    after_path_identity = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if (
        before_identity != after_handle_identity
        or before_identity != after_path_identity
        or total != source.byte_length
        or digest.hexdigest() != source.sha256
    ):
        raise CorpusError("Corpus source changed or did not match its identity snapshot")
    snapshot_digest, snapshot_bytes = _bounded_source_identity(destination, maximum_bytes)
    if snapshot_digest != source.sha256 or snapshot_bytes != source.byte_length:
        raise CorpusError("Corpus source snapshot failed hash verification")


def snapshot_corpus_sources(
    prepared: PreparedCorpus, snapshot_root: Path
) -> dict[str, Path]:
    """Materialize every source before execution and return case-to-owned-path mappings."""
    snapshot_root = _absolute_unresolved(snapshot_root)
    _assert_safe_output_ancestors(snapshot_root.parent)
    if snapshot_root.exists():
        if _unsafe(snapshot_root) or not snapshot_root.is_dir() or any(snapshot_root.iterdir()):
            raise CorpusError("Corpus snapshot directory must be a safe empty directory")
    else:
        snapshot_root.mkdir(parents=True)
    _assert_safe_output_ancestors(snapshot_root)
    snapshots: dict[str, Path] = {}
    try:
        for index, case in enumerate(prepared.manifest["cases"]):
            case_id = str(case["id"])
            source = prepared.sources[case_id]
            # Preserve the source suffix for provider selection without exposing a private ID.
            suffix = Path(source.relative_name).suffix
            destination = snapshot_root / f"source-{index:03d}{suffix}"
            _snapshot_verified_source(source, destination, prepared.maximum_bytes)
            snapshots[case_id] = destination
    except Exception:
        for path in snapshots.values():
            path.unlink(missing_ok=True)
        raise
    return snapshots


def verify_corpus_snapshot(
    prepared: PreparedCorpus, snapshots: dict[str, Path], case_id: str
) -> Path:
    try:
        source = prepared.sources[case_id]
        snapshot = snapshots[case_id]
    except KeyError as exc:
        raise CorpusError("Corpus source snapshot is missing") from exc
    digest, byte_length = _bounded_source_identity(snapshot, prepared.maximum_bytes)
    if digest != source.sha256 or byte_length != source.byte_length:
        raise CorpusError("Corpus source snapshot changed after materialization")
    return snapshot


def verify_all_corpus_snapshots(
    prepared: PreparedCorpus, snapshots: dict[str, Path]
) -> None:
    for case in prepared.manifest["cases"]:
        verify_corpus_snapshot(prepared, snapshots, str(case["id"]))


def migrate_v1_to_v2(value: object) -> dict[str, Any]:
    legacy = _validate_v1(value)
    cases = []
    for case in legacy["cases"]:
        expect = case["expect"]
        expected: dict[str, Any] = {}
        if len(expect.get("destinations", [])) > 1:
            raise CorpusError("v1 destination expectations cannot be migrated losslessly")
        if len(expect.get("route_keys", [])) > 1:
            raise CorpusError("v1 route-key expectations cannot be migrated losslessly")
        if expect.get("object_kinds"):
            expected["object_kinds"] = list(expect["object_kinds"])
        if expect.get("destinations"):
            expected["destination"] = expect["destinations"][0]
        if expect.get("route_keys"):
            expected["route_key"] = expect["route_keys"][0]
        if "review" in expect:
            expected["review_state"] = "needs_review" if expect["review"] else "routed"
        # v1 had only substring assertions, not ground-truth transcription.  Preserve that
        # fact as a redaction-safe label rather than inventing a false exact transcript.
        labels = ["migrated-v1"] + (["legacy-ocr-substrings"] if expect.get("ocr_substrings") else [])
        cases.append({"id": case["id"], "source": case["source"], "expected": expected, "capture_quality": {}, "excluded": False, "labels": labels})
    return _validate_v2({"schema_version": 2, "normalization": dict(_DEFAULT_NORMALIZER), "cases": cases})


def migrate_manifest_v1(source: Path, destination: Path) -> Path:
    source = Path(source)
    parsed = load_manifest(source)
    if parsed["schema_version"] != 1:
        raise CorpusError("Only v1 corpus manifests can be migrated")
    migrated = migrate_v1_to_v2(parsed)
    source_resolved = source.resolve()
    destination = _absolute_unresolved(Path(destination))
    destination_resolved = destination.resolve(strict=False)
    if destination_resolved == source_resolved:
        raise CorpusError("Corpus migration destination must be distinct from its source")
    if destination.exists():
        raise CorpusError("Corpus migration destination must not already exist")
    _assert_safe_output_ancestors(destination.parent)
    return _atomic_json_publish(destination, migrated, replace=False)


def manifest_template(path: Path, *, version: int = 2) -> Path:
    path = Path(path)
    if version == 1:
        value: dict[str, Any] = {"schema_version": 1, "cases": [{
            "id": "synthetic-task", "source": "fixtures/task.txt",
            "expect": {"ocr_substrings": ["Buy"], "object_kinds": ["task"], "destinations": ["planner_buckets"], "route_keys": ["Inbox"], "review": False},
        }]}
    elif version == 2:
        value = {"schema_version": 2, "normalization": dict(_DEFAULT_NORMALIZER), "cases": [{
            "id": "synthetic-task", "source": "fixtures/task.txt",
            "expected": {"normalized_transcription": "Buy fence posts", "object_counts": {"task": 1}, "source_line_mapping": [{"kind": "task", "line": 0}], "destination": "planner_buckets", "route_key": "Inbox", "review_state": "routed"},
            "capture_quality": {"label": "synthetic"}, "excluded": False, "labels": ["synthetic"],
        }]}
    else:
        raise CorpusError("Corpus template version must be 1 or 2")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _ratio(numerator: int, denominator: int, *, empty_value: float = 1.0) -> float:
    return empty_value if denominator == 0 else numerator / denominator


def _object_metrics(
    expected: dict[str, Any],
    objects: list[dict[str, Any]],
    *,
    force_zero_matches: bool = False,
) -> dict[str, Any]:
    has_expectation = any(
        key in expected for key in ("object_counts", "object_kinds", "source_line_mapping")
    )
    if not has_expectation:
        return {}
    expected_counts = Counter(expected.get("object_counts", {}))
    if "object_counts" not in expected and expected.get("object_kinds") is not None:
        expected_counts = Counter(expected["object_kinds"])
    if (
        "object_counts" not in expected
        and "object_kinds" not in expected
        and expected.get("source_line_mapping") is not None
    ):
        expected_counts = Counter(item["kind"] for item in expected["source_line_mapping"])
    actual_counts = Counter(str(item["kind"]) for item in objects)
    expected_total = sum(expected_counts.values())
    actual_total = sum(actual_counts.values())
    matched_counts = Counter({
        kind: (
            0
            if force_zero_matches
            else min(expected_counts[kind], actual_counts[kind])
        )
        for kind in _KINDS
    })
    matched = sum(matched_counts.values())
    precision = _ratio(matched, actual_total)
    recall = _ratio(matched, expected_total)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    per_kind = {
        kind: _ratio(matched_counts[kind], expected_counts[kind])
        for kind in sorted(_KINDS)
        if expected_counts[kind]
    }
    mapping = expected.get("source_line_mapping")
    source_line_match = None
    if mapping is not None:
        expected_pairs = Counter((item["kind"], item["line"]) for item in mapping)
        actual_pairs = Counter((str(item["kind"]), int(item.get("payload", {}).get("line_index", -1))) for item in objects)
        line_matched = sum(min(expected_pairs[pair], actual_pairs[pair]) for pair in expected_pairs)
        source_line_match = (
            0.0
            if force_zero_matches
            else _ratio(line_matched, sum(expected_pairs.values()))
        )
    return {
        "has_expectation": True,
        "object_kind_precision": precision,
        "object_kind_recall": recall,
        "object_kind_f1": f1,
        "per_kind_extraction_recall": per_kind,
        "object_count_match": not force_zero_matches and actual_counts == expected_counts,
        "source_line_match": source_line_match,
        "matched": matched,
        "expected_total": expected_total,
        "actual_total": actual_total,
        "expected_by_kind": {kind: expected_counts[kind] for kind in sorted(_KINDS)},
        "actual_by_kind": {kind: actual_counts[kind] for kind in sorted(_KINDS)},
        "matched_by_kind": {kind: matched_counts[kind] for kind in sorted(_KINDS)},
    }


def _route_metrics(expected: dict[str, Any], status: str, objects: list[dict[str, Any]], routes: list[dict[str, Any]], result_status: str) -> dict[str, Any]:
    destinations = {str(route.get("destination")) for route in routes}
    route_keys = {str(route.get("route_key")) for route in routes}
    review_required = result_status == "needs_review" or any(item.get("status") == "needs_review" for item in objects)
    active = [item for item in objects if item.get("status") != "dismissed"]
    no_touch = result_status == "routed" and bool(active) and all(item.get("status") == "routed" for item in active) and all(route.get("status") == "delivered" for route in routes)
    return {
        "destination_accuracy": (expected.get("destination") in destinations) if "destination" in expected else None,
        "route_key_accuracy": (expected.get("route_key") in route_keys) if "route_key" in expected else None,
        "review_state_accuracy": (status == expected.get("review_state")) if "review_state" in expected else None,
        "actual_review_required": review_required,
        "actual_no_touch_routed": no_touch,
    }


_FAILURE_CODES = frozenset({
    "provider_unavailable",
    "provider_timeout",
    "invalid_provider_output",
    "empty_recognition",
    "unsafe_input",
    "transcription_invalid",
    "interpretation_empty",
    "recognition_failed",
    "routing_incomplete",
    "persistence_failed",
    "configuration_invalid",
    "processing_invalid",
    "processing_failed",
})


def _reviewed_failure_code(value: object, fallback: str) -> str:
    return value if isinstance(value, str) and value in _FAILURE_CODES else fallback


def _exception_failure(
    exc: Exception, *, capture_preserved: bool = False
) -> tuple[str, str]:
    """Classify failures without turning private exception text into durable evidence."""
    if isinstance(exc, OSError):
        if capture_preserved:
            return "processing", "processing_failed"
        return "capture", "unsafe_input"
    if isinstance(exc, IngestionError):
        return "capture", "unsafe_input"
    names = {
        "ConfigurationError": ("processing", "configuration_invalid"),
        "StoreError": ("processing", "persistence_failed"),
        "ProviderError": ("recognition", "recognition_failed"),
        "OCRUnavailable": ("recognition", "recognition_failed"),
        "ValueError": ("processing", "processing_invalid"),
        "KeyError": ("processing", "processing_invalid"),
    }
    return names.get(exc.__class__.__name__, ("processing", "processing_failed"))


def _processing_facts(
    capture: dict[str, Any],
    objects: list[dict[str, Any]],
    active_objects: list[dict[str, Any]],
    routes: list[dict[str, Any]],
    actual_status: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    extractions = capture.get("extractions") or []
    successful = [
        item
        for item in extractions
        if not str(item.get("engine", "")).endswith("-failure")
        and isinstance(item.get("text"), str)
        and bool(item["text"].strip())
    ]
    latest = extractions[-1] if extractions else {}
    failures = (
        [latest] if str(latest.get("engine", "")).endswith("-failure") else []
    )
    recognition_succeeded = bool(successful)
    interpretation_succeeded = recognition_succeeded and bool(objects)
    routing_completed = (
        interpretation_succeeded
        and len(routes) == len(active_objects)
        and all(bool(route) for route in routes)
        and actual_status not in {"failed", "partial"}
    )
    failure_stage: str | None = None
    failure_code: str | None = None
    if failures:
        metadata = failures[-1].get("metadata", {})
        raw_stage = metadata.get("failure_stage") if isinstance(metadata, dict) else None
        if raw_stage in {"recognition", "interpretation", "routing", "processing"}:
            failure_stage = str(raw_stage)
        else:
            failure_stage = "recognition"
        fallback = "interpretation_empty" if failure_stage == "interpretation" else "recognition_failed"
        raw_code = metadata.get("reason_code") if isinstance(metadata, dict) else None
        failure_code = _reviewed_failure_code(raw_code, fallback)
    elif not recognition_succeeded:
        failure_stage, failure_code = "recognition", "recognition_failed"
    elif not interpretation_succeeded:
        failure_stage, failure_code = "interpretation", "interpretation_empty"
    elif not routing_completed:
        failure_stage, failure_code = "routing", "routing_incomplete"
    return (
        {
            "capture_preserved": True,
            "recognition_succeeded": recognition_succeeded,
            "interpretation_succeeded": interpretation_succeeded,
            "routing_completed": routing_completed,
            "processing_succeeded": (
                recognition_succeeded and interpretation_succeeded and routing_completed
            ),
            "failure_stage": failure_stage,
            "failure_code": failure_code,
        },
        successful[-1] if successful else {},
    )


def _capture_matches_source(
    capture: dict[str, Any], source: CorpusSourceIdentity, maximum_bytes: int
) -> bool:
    managed = capture.get("managed_path")
    if not isinstance(managed, str) or not managed:
        return False
    try:
        digest, byte_length = _bounded_source_identity(Path(managed), maximum_bytes)
    except CorpusError:
        return False
    return digest == source.sha256 and byte_length == source.byte_length


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _legacy_expectations(expect: dict[str, Any], text: str, objects: list[dict[str, Any]], routes: list[dict[str, Any]], review: bool) -> dict[str, bool]:
    return {
        "ocr_expectation_matched": all(fragment.casefold() in text.casefold() for fragment in expect.get("ocr_substrings", [])),
        "object_expectation_matched": all(kind in {item["kind"] for item in objects} for kind in expect.get("object_kinds", [])),
        "route_expectation_matched": all(item in {route.get("destination") for route in routes} for item in expect.get("destinations", [])) and all(item in {route.get("route_key") for route in routes} for item in expect.get("route_keys", [])),
        "review_expectation_matched": review == bool(expect.get("review", False)),
    }


def _private_path_allowed(path: Path) -> bool:
    return any(parent.name in {"private-corpus", ".private-corpus"} for parent in (path.parent, *path.parents))


def _case_pseudonym(corpus_identity: str, identifier: str) -> str:
    digest = hashlib.sha256(f"{corpus_identity}\0{identifier}".encode("utf-8")).hexdigest()[:24]
    return f"case_{digest}"


def _preflight_private_diagnostic(path: Path, *, forbidden: set[Path]) -> Path:
    candidate = _absolute_unresolved(path)
    resolved = candidate.resolve(strict=False)
    if not _private_path_allowed(resolved):
        raise CorpusError("Private diagnostic reports must be written beneath an ignored private-corpus path")
    _assert_safe_output_ancestors(candidate.parent)
    if candidate.exists() and (not candidate.is_file() or _unsafe(candidate)):
        raise CorpusError("Private diagnostic report target is unsafe")
    if resolved in forbidden:
        raise CorpusError("Private diagnostic report must not replace a manifest or corpus source")
    return resolved


def _isolated_router_like(router: OperationalRouter, isolated_root: Path) -> OperationalRouter:
    """Create temporary acceptance state with the operator's reviewed rules/providers/limits."""
    source = router.config
    config = OperationalConfig.from_paths(
        isolated_root / "data",
        isolated_root / "inbox",
        host=source.host,
        port=source.port,
        poll_seconds=source.poll_seconds,
        stable_seconds=source.stable_seconds,
        max_file_bytes=source.max_file_bytes,
        max_request_bytes=source.max_request_bytes,
    )
    config.ensure()
    # Snapshot only routing/provider configuration. Destination profiles intentionally remain
    # safe local defaults so acceptance cannot contact or write an operator destination.
    rules = json.loads(json.dumps(router.rules, ensure_ascii=False))
    providers = json.loads(json.dumps(router.provider_profiles, ensure_ascii=False))
    _atomic_json_publish(config.rules_path, rules, replace=True)
    _atomic_json_publish(config.provider_profiles_path, providers, replace=True)
    return OperationalRouter(config)


def _correction_requirement(
    manifest_schema_version: int,
    case: dict[str, Any],
    result: dict[str, Any],
) -> tuple[bool, bool | None]:
    if manifest_schema_version == 2:
        expected = case.get("expected", {})
        measurable = any(key in expected for key in _V2_EXPECT_KEYS)
        if not measurable:
            return False, None
        checks: list[bool] = []
        if "normalized_transcription" in expected:
            checks.append(
                result.get("recognition_succeeded") is True
                and result.get("ocr", {}).get("character_error_rate") == 0.0
            )
        if any(
            key in expected for key in ("object_counts", "object_kinds", "source_line_mapping")
        ):
            checks.append(bool(result.get("object_metrics", {}).get("object_count_match")))
        if "source_line_mapping" in expected:
            checks.append(result.get("object_metrics", {}).get("source_line_match") == 1.0)
        routing = result.get("routing_metrics", {})
        if "destination" in expected:
            checks.append(
                result.get("routing_completed") is True
                and routing.get("destination_accuracy") is True
            )
        if "route_key" in expected:
            checks.append(
                result.get("routing_completed") is True
                and routing.get("route_key_accuracy") is True
            )
        if "review_state" in expected:
            checks.append(routing.get("review_state_accuracy") is True)
        return True, not all(checks)
    expect = case.get("expect", {})
    measurable = any(
        key in expect for key in ("object_kinds", "destinations", "route_keys", "review")
    )
    if not measurable:
        return False, None
    checks = []
    if "object_kinds" in expect:
        checks.append(result.get("object_expectation_matched") is True)
    if "destinations" in expect or "route_keys" in expect:
        checks.append(
            result.get("routing_completed") is True
            and result.get("route_expectation_matched") is True
        )
    if "review" in expect:
        checks.append(result.get("review_expectation_matched") is True)
    return True, not all(checks)


def evaluate(router: OperationalRouter, manifest_path: Path, *, private_diagnostic_path: Path | None = None) -> dict[str, Any]:
    """Evaluate a corpus in isolated temporary operational state and persist only redacted facts."""
    prepared = prepare_corpus(Path(manifest_path), router.config.max_file_bytes)
    manifest = prepared.manifest
    corpus_identity = prepared.corpus_identity
    diagnostic_destination = None
    if private_diagnostic_path is not None:
        diagnostic_destination = _preflight_private_diagnostic(
            Path(private_diagnostic_path),
            forbidden={
                prepared.manifest_path,
                *(source.path.resolve(strict=False) for source in prepared.sources.values()),
            },
        )
    policy = manifest.get("normalization", dict(_DEFAULT_NORMALIZER))
    results: list[dict[str, Any]] = []
    private_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="note-router-acceptance-") as temporary:
        isolated_root = Path(temporary)
        snapshots = snapshot_corpus_sources(
            prepared, isolated_root / "corpus-snapshots"
        )
        isolated = _isolated_router_like(router, isolated_root)
        for case in manifest["cases"]:
            raw_case_id = str(case["id"])
            public_case_id = _case_pseudonym(corpus_identity, raw_case_id)
            if case.get("excluded", False):
                results.append({
                    "id": public_case_id,
                    "excluded": True,
                    "capture_succeeded": False,
                    "capture_preserved": False,
                    "recognition_succeeded": False,
                    "interpretation_succeeded": False,
                    "routing_completed": False,
                    "processing_succeeded": False,
                    "actual_status": "excluded",
                    "failure_stage": "excluded",
                    "failure_code": "excluded",
                    "correction_measured": False,
                    "correction_required": None,
                })
                private_rows.append({"id": raw_case_id, "expected": None, "actual": None, "failure_code": "excluded"})
                continue
            expected = case.get("expected", {}) if manifest["schema_version"] == 2 else {}
            metric_expected = expected
            if manifest["schema_version"] == 1 and case.get("expect", {}).get("object_kinds") is not None:
                metric_expected = {"object_kinds": list(case["expect"]["object_kinds"])}
            try:
                source = verify_corpus_snapshot(prepared, snapshots, raw_case_id)
                processed = isolated.process_path(source)
                capture = isolated.store.get_capture(processed.capture_id) or {}
                objects = capture.get("objects", [])
                active = [item for item in objects if item.get("status") != "dismissed"]
                routes = [isolated.store.latest_route_for_object(item["id"]) or {} for item in active]
                facts, extraction = _processing_facts(
                    capture, objects, active, routes, str(processed.status)
                )
                actual_text = str(extraction.get("text", ""))
                object_metrics = _object_metrics(
                    metric_expected,
                    objects,
                    force_zero_matches=not (
                        facts["recognition_succeeded"]
                        and facts["interpretation_succeeded"]
                    ),
                )
                route_metrics = _route_metrics(expected, str(processed.status), objects, routes, processed.status)
                ocr = {"character_error_rate": None, "word_error_rate": None}
                if "normalized_transcription" in expected:
                    expected_text = expected["normalized_transcription"]
                    recognized = normalize_text(actual_text, policy)
                    ocr = {"character_error_rate": character_error_rate(expected_text, recognized), "word_error_rate": word_error_rate(expected_text, recognized)}
                legacy = _legacy_expectations(case.get("expect", {}), actual_text, objects, routes, route_metrics["actual_review_required"]) if manifest["schema_version"] == 1 else {}
                stages = isolated.store.latest_stage_timings(processed.capture_id, limit=50)
                stage_totals: dict[str, float] = {}
                for timing in stages:
                    stage_totals[timing["stage"]] = stage_totals.get(timing["stage"], 0.0) + float(timing["duration_ms"])
                result = {
                    "id": public_case_id,
                    "excluded": False,
                    # Backward-compatible alias: capture_succeeded means preservation only.
                    "capture_succeeded": facts["capture_preserved"],
                    "actual_status": processed.status, "provider": extraction.get("engine"),
                    "ocr": ocr, "object_metrics": object_metrics, "routing_metrics": route_metrics,
                    "stage_timing_ms": stage_totals,
                    **facts,
                    **legacy,
                    # Backward-compatible top-level facts retained for automation built in v0.2.
                    "actual_review_required": route_metrics["actual_review_required"],
                    "actual_no_touch_routed": route_metrics["actual_no_touch_routed"],
                }
                private_rows.append({"id": raw_case_id, "expected": expected.get("normalized_transcription"), "actual": actual_text, "failure_code": facts["failure_code"]})
            except CorpusError:
                raise
            except Exception as exc:
                capture = (
                    isolated.store.get_capture_by_hash(
                        prepared.sources[raw_case_id].sha256
                    )
                    or {}
                )
                capture_preserved = _capture_matches_source(
                    capture,
                    prepared.sources[raw_case_id],
                    prepared.maximum_bytes,
                )
                failure_stage, failure_code = _exception_failure(
                    exc, capture_preserved=capture_preserved
                )
                objects = capture.get("objects", [])
                active = [item for item in objects if item.get("status") != "dismissed"]
                routes = [
                    isolated.store.latest_route_for_object(item["id"]) or {}
                    for item in active
                ]
                if capture:
                    facts, extraction = _processing_facts(
                        capture, objects, active, routes, "failed"
                    )
                else:
                    facts, extraction = ({
                        "capture_preserved": False,
                        "recognition_succeeded": False,
                        "interpretation_succeeded": False,
                        "routing_completed": False,
                        "processing_succeeded": False,
                        "failure_stage": failure_stage,
                        "failure_code": failure_code,
                    }, {})
                facts.update({
                    "capture_preserved": capture_preserved,
                    "routing_completed": False,
                    "processing_succeeded": False,
                    "failure_stage": failure_stage,
                    "failure_code": failure_code,
                })
                actual_text = str(extraction.get("text", ""))
                object_metrics = _object_metrics(
                    metric_expected,
                    objects,
                    force_zero_matches=not (
                        facts["recognition_succeeded"]
                        and facts["interpretation_succeeded"]
                    ),
                )
                route_metrics = _route_metrics(expected, "failed", objects, routes, "failed")
                ocr = {"character_error_rate": None, "word_error_rate": None}
                if facts["recognition_succeeded"] and "normalized_transcription" in expected:
                    recognized_text = normalize_text(actual_text, policy)
                    ocr = {
                        "character_error_rate": character_error_rate(
                            expected["normalized_transcription"], recognized_text
                        ),
                        "word_error_rate": word_error_rate(
                            expected["normalized_transcription"], recognized_text
                        ),
                    }
                stages = (
                    isolated.store.latest_stage_timings(str(capture["id"]), limit=50)
                    if capture.get("id")
                    else []
                )
                stage_totals: dict[str, float] = {}
                for timing in stages:
                    stage_totals[timing["stage"]] = stage_totals.get(
                        timing["stage"], 0.0
                    ) + float(timing["duration_ms"])
                result = {
                    "id": public_case_id,
                    "excluded": False,
                    "capture_succeeded": facts["capture_preserved"],
                    "actual_status": str(capture.get("status") or "failed"),
                    "provider": extraction.get("engine"),
                    "ocr": ocr,
                    "object_metrics": object_metrics, "routing_metrics": route_metrics,
                    "stage_timing_ms": stage_totals,
                    **facts,
                    "actual_review_required": False, "actual_no_touch_routed": False,
                    "ocr_expectation_matched": False, "object_expectation_matched": False,
                    "route_expectation_matched": False, "review_expectation_matched": False,
                }
                private_rows.append({"id": raw_case_id, "expected": expected.get("normalized_transcription"), "actual": actual_text or None, "failure_code": failure_code})
            finally:
                verify_corpus_snapshot(prepared, snapshots, raw_case_id)
            measured, correction_required = _correction_requirement(
                int(manifest["schema_version"]), case, result
            )
            result["correction_measured"] = measured
            result["correction_required"] = correction_required
            results.append(result)
        verify_all_corpus_snapshots(prepared, snapshots)
    included = [item for item in results if not item.get("excluded")]
    total = len(included)
    if not total:
        raise CorpusError("Corpus contains no included cases")
    preserved = [item for item in included if item["capture_preserved"]]
    recognized = [item for item in included if item["recognition_succeeded"]]
    processing_successes = [item for item in included if item["processing_succeeded"]]
    cer_values = [float(item["ocr"]["character_error_rate"]) for item in recognized if item["ocr"].get("character_error_rate") is not None]
    wer_values = [float(item["ocr"]["word_error_rate"]) for item in recognized if item["ocr"].get("word_error_rate") is not None]
    object_measured = [
        item for item in included
        if item.get("object_metrics", {}).get("has_expectation") is True
    ]
    expected_total = sum(int(item["object_metrics"]["expected_total"]) for item in object_measured)
    actual_total = sum(int(item["object_metrics"]["actual_total"]) for item in object_measured)
    matched_total = sum(int(item["object_metrics"]["matched"]) for item in object_measured)
    precision = _ratio(matched_total, actual_total) if object_measured else None
    recall = _ratio(matched_total, expected_total) if object_measured else None
    f1 = (
        None
        if precision is None or recall is None
        else (0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    )
    per_kind_recall: dict[str, dict[str, Any]] = {}
    for kind in sorted(_KINDS):
        kind_expected = sum(
            int(item["object_metrics"]["expected_by_kind"][kind]) for item in object_measured
        )
        kind_matched = sum(
            int(item["object_metrics"]["matched_by_kind"][kind]) for item in object_measured
        )
        per_kind_recall[kind] = {
            "expected_count": kind_expected,
            "matched_count": kind_matched,
            "recall": None if kind_expected == 0 else kind_matched / kind_expected,
        }
    def metric_rate(predicate) -> float | None:
        values = [item for item in included if predicate(item) is not None]
        return (sum(bool(predicate(item)) for item in values) / len(values)) if values else None
    failures = Counter(item["failure_code"] for item in included if item.get("failure_code"))
    failure_stages = Counter(item["failure_stage"] for item in included if item.get("failure_stage"))
    correction_measured = [item for item in included if item.get("correction_measured")]
    correction_required = [item for item in correction_measured if item.get("correction_required")]
    legacy_rate = lambda key: sum(bool(item.get(key)) for item in included) / total
    report = {
        "schema_version": 2,
        "manifest_schema_version": manifest["schema_version"],
        "corpus_identity": corpus_identity,
        "case_count": total,
        "cases": results,
        "metrics": {
            "capture_preservation_rate": len(preserved) / total,
            "recognition_success_rate": len(recognized) / total,
            "processing_success_rate": len(processing_successes) / total,
            "capture_success": len(preserved) / total,
            "capture_success_definition": (
                "Backward-compatible alias for capture_preservation_rate; it does not imply "
                "successful recognition or processing."
            ),
            "failure_rate": 1.0 - len(processing_successes) / total,
            "character_error_rate": _mean(cer_values),
            "word_error_rate": _mean(wer_values),
            "object_kind_precision": precision,
            "object_kind_recall": recall,
            "object_kind_f1": f1,
            "per_kind_extraction_recall": per_kind_recall,
            "object_measured_cases": len(object_measured),
            "object_count_match_rate": metric_rate(lambda item: item.get("object_metrics", {}).get("object_count_match")),
            "source_line_match_rate": metric_rate(lambda item: item.get("object_metrics", {}).get("source_line_match")),
            "destination_accuracy": metric_rate(lambda item: item.get("routing_metrics", {}).get("destination_accuracy")),
            "route_key_accuracy": metric_rate(lambda item: item.get("routing_metrics", {}).get("route_key_accuracy")),
            "review_state_accuracy": metric_rate(lambda item: item.get("routing_metrics", {}).get("review_state_accuracy")),
            "no_touch_routing_rate": sum(bool(item.get("actual_no_touch_routed")) for item in included) / total,
            "review_rate": sum(bool(item.get("actual_review_required")) for item in included) / total,
            "correction_rate": (
                len(correction_required) / len(correction_measured)
                if correction_measured
                else None
            ),
            "correction_measured_cases": len(correction_measured),
            "correction_required_cases": len(correction_required),
            "correction_rate_definition": _CORRECTION_RATE_DEFINITION,
            "failures_by_stage": dict(sorted(failure_stages.items())),
            "failures_by_reason": dict(sorted(failures.items())),
            # v1 compatibility metrics remain deterministic and redacted.
            "ocr_assertion_success": legacy_rate("ocr_expectation_matched"),
            "object_match_rate": legacy_rate("object_expectation_matched"),
            "route_match_rate": legacy_rate("route_expectation_matched"),
            "review_expectation_match_rate": legacy_rate("review_expectation_matched"),
        },
    }
    run_id = "acceptance_" + hashlib.sha256((corpus_identity + json.dumps(report, sort_keys=True, separators=(",", ":"))).encode("utf-8")).hexdigest()[:24]
    report["run_id"] = run_id
    verify_all_corpus_sources(prepared)
    if diagnostic_destination is not None:
        sensitive = {"sensitive": True, "warning": "Contains private expected and recognized transcription. Do not commit.", "rows": private_rows}
        _atomic_json_publish(diagnostic_destination, sensitive, replace=True)
    router.store.record_acceptance_run(run_id, corpus_identity, total, report, utc_now())
    return report
