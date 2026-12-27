"""Isolated provider benchmarking that never creates operational captures or routes."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any
import tempfile
import time
import uuid

from .corpus import (
    CorpusError,
    _case_pseudonym,
    character_error_rate,
    normalize_text,
    prepare_corpus,
    snapshot_corpus_sources,
    verify_all_corpus_snapshots,
    verify_all_corpus_sources,
    verify_corpus_snapshot,
    word_error_rate,
)
from .pipeline import OperationalRouter, _stable_recognition_reason, utc_now
from .providers import ProviderError


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def benchmark_corpus(router: OperationalRouter, manifest_path: Path, provider_ids: list[str]) -> dict[str, Any]:
    """Run selected providers directly on corpus files and persist only redacted summaries."""
    prepared = prepare_corpus(Path(manifest_path), router.config.max_file_bytes)
    manifest = prepared.manifest
    if not provider_ids:
        raise CorpusError("At least one provider must be selected")
    if len(provider_ids) != len(set(provider_ids)):
        raise CorpusError("Benchmark provider IDs must be unique")
    corpus_identity = prepared.corpus_identity
    public_case_ids = {
        str(case["id"]): _case_pseudonym(corpus_identity, str(case["id"]))
        for case in manifest["cases"]
    }
    policy = manifest.get("normalization", {"casefold": True, "collapse_whitespace": True, "strip_punctuation": False})
    configuration_fingerprint = router.providers.fingerprint()
    provider_results: list[dict[str, Any]] = []
    case_summaries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="note-router-benchmark-") as temporary:
        snapshots = snapshot_corpus_sources(prepared, Path(temporary) / "corpus-snapshots")
        for provider_id in provider_ids:
            provider = router.providers.get(provider_id)
            status = provider.status()
            durations: list[float] = []
            cer_values: list[float] = []
            wer_values: list[float] = []
            failures: Counter[str] = Counter()
            measured = 0
            succeeded = 0
            for case in manifest["cases"]:
                if case.get("excluded", False):
                    continue
                expected = case.get("expected", {}) if manifest["schema_version"] == 2 else {}
                expected_text = expected.get("normalized_transcription")
                raw_case_id = str(case["id"])
                public_case_id = public_case_ids[raw_case_id]
                started = time.perf_counter()
                try:
                    source = verify_corpus_snapshot(prepared, snapshots, raw_case_id)
                    if not status.available:
                        raise ProviderError("Provider is unavailable", code="unavailable")
                    result = provider.recognize(source, router.config.max_file_bytes)
                    duration = round((time.perf_counter() - started) * 1000.0, 3)
                    durations.append(duration)
                    succeeded += 1
                    metrics: dict[str, Any] = {"duration_ms": duration}
                    if expected_text is not None:
                        measured += 1
                        actual = normalize_text(result.text, policy)
                        cer = character_error_rate(expected_text, actual)
                        wer = word_error_rate(expected_text, actual)
                        cer_values.append(cer)
                        wer_values.append(wer)
                        metrics.update({"character_error_rate": cer, "word_error_rate": wer})
                    case_summaries.append({"provider_id": provider_id, "case_id": public_case_id, "metrics": metrics, "failure_code": None})
                except CorpusError:
                    raise
                except Exception as exc:
                    duration = round((time.perf_counter() - started) * 1000.0, 3)
                    durations.append(duration)
                    code = _stable_recognition_reason(exc)
                    failures[code] += 1
                    case_summaries.append({"provider_id": provider_id, "case_id": public_case_id, "metrics": {"duration_ms": duration}, "failure_code": code})
                finally:
                    verify_corpus_snapshot(prepared, snapshots, raw_case_id)
            provider_results.append({
                "provider_id": provider_id,
                "provider_version": status.version,
                "available": status.available,
                "metrics": {
                    "case_count": sum(not case.get("excluded", False) for case in manifest["cases"]),
                    "succeeded": succeeded,
                    "measured_cases": measured,
                    "character_error_rate": _mean(cer_values),
                    "word_error_rate": _mean(wer_values),
                },
                "timing": {"total_duration_ms": round(sum(durations), 3), "mean_duration_ms": _mean(durations)},
                "failures": dict(sorted(failures.items())),
            })
        verify_all_corpus_snapshots(prepared, snapshots)
        if router.providers.fingerprint() != configuration_fingerprint:
            raise CorpusError(
                "Recognition-provider configuration changed during benchmarking; no evidence was persisted"
            )
        verify_all_corpus_sources(prepared)
        run_id = "bench_" + uuid.uuid4().hex
        router.store.record_benchmark_run(
            run_id, corpus_identity, configuration_fingerprint,
            sum(not case.get("excluded", False) for case in manifest["cases"]), utc_now(), provider_results, case_summaries,
        )
    result = router.store.benchmark_report(run_id)
    assert result is not None
    return result


def benchmark_report(router: OperationalRouter, run_id: str) -> dict[str, Any]:
    result = router.store.benchmark_report(run_id)
    if result is None:
        raise KeyError(run_id)
    return result
