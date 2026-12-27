from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import Mock, patch

from note_router.operational.benchmarking import benchmark_corpus
from note_router.operational.config import OperationalConfig
from note_router.operational.corpus import (
    CorpusError,
    _bounded_source_identity,
    evaluate,
    prepare_corpus,
)
from note_router.operational.pipeline import OperationalRouter, _stable_recognition_reason
from note_router.operational.providers import ProviderError


class QualityEvidenceTests(unittest.TestCase):
    @staticmethod
    def router(root: Path, *, maximum: int = 1024 * 1024) -> OperationalRouter:
        return OperationalRouter(
            OperationalConfig.from_paths(
                root / "data",
                root / "inbox",
                stable_seconds=0,
                max_file_bytes=maximum,
            )
        )

    @staticmethod
    def manifest(cases: list[dict[str, object]]) -> dict[str, object]:
        return {
            "schema_version": 2,
            "normalization": {
                "casefold": True,
                "collapse_whitespace": True,
                "strip_punctuation": False,
            },
            "cases": cases,
        }

    @staticmethod
    def write_manifest(path: Path, value: dict[str, object], **kwargs: object) -> None:
        path.write_text(json.dumps(value, **kwargs), encoding="utf-8")

    def test_canonical_identity_is_semantic_order_independent_and_content_addressed(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "a.txt").write_text("#T Alpha", encoding="utf-8")
            (root / "b.txt").write_text("#I Beta", encoding="utf-8")
            manifest_path = root / "manifest.json"
            base = self.manifest(
                [
                    {
                        "id": "private-a",
                        "source": "a.txt",
                        "expected": {
                            "normalized_transcription": "#t alpha",
                            "object_counts": {"task": 1},
                            "destination": "planner_buckets",
                            "route_key": "Inbox",
                            "review_state": "routed",
                        },
                        "capture_quality": {"page": 1},
                        "excluded": False,
                        "labels": ["daily", "synthetic"],
                    },
                    {
                        "id": "private-b",
                        "source": "b.txt",
                        "expected": {"object_counts": {"idea": 1}},
                        "excluded": True,
                        "labels": ["excluded"],
                    },
                ]
            )
            self.write_manifest(manifest_path, base)
            first = prepare_corpus(manifest_path, 4096)

            reordered = deepcopy(base)
            reordered["cases"] = list(reversed(reordered["cases"]))
            self.write_manifest(manifest_path, reordered, indent=4, sort_keys=True)
            second = prepare_corpus(manifest_path, 4096)
            self.assertEqual(first.corpus_identity, second.corpus_identity)

            (root / "b.txt").write_text("#I Replaced", encoding="utf-8")
            source_changed = prepare_corpus(manifest_path, 4096)
            self.assertNotEqual(first.corpus_identity, source_changed.corpus_identity)
            (root / "b.txt").write_text("#I Beta", encoding="utf-8")

            variants: list[tuple[str, object]] = [
                ("normalized_transcription", "#t changed"),
                ("object_counts", {"task": 2}),
                ("destination", "knowledge"),
                ("route_key", "Later"),
                ("review_state", "needs_review"),
            ]
            for field, value in variants:
                with self.subTest(field=field):
                    changed = deepcopy(base)
                    changed["cases"][0]["expected"][field] = value
                    self.write_manifest(manifest_path, changed)
                    self.assertNotEqual(
                        first.corpus_identity,
                        prepare_corpus(manifest_path, 4096).corpus_identity,
                    )
            for field, value in (("labels", ["changed"]), ("excluded", True)):
                with self.subTest(field=field):
                    changed = deepcopy(base)
                    changed["cases"][0][field] = value
                    self.write_manifest(manifest_path, changed)
                    self.assertNotEqual(
                        first.corpus_identity,
                        prepare_corpus(manifest_path, 4096).corpus_identity,
                    )
            changed = deepcopy(base)
            changed["normalization"]["strip_punctuation"] = True
            self.write_manifest(manifest_path, changed)
            self.assertNotEqual(
                first.corpus_identity,
                prepare_corpus(manifest_path, 4096).corpus_identity,
            )

            changed = deepcopy(base)
            changed["cases"][0]["capture_quality"] = {"page": 2}
            self.write_manifest(manifest_path, changed)
            self.assertNotEqual(
                first.corpus_identity,
                prepare_corpus(manifest_path, 4096).corpus_identity,
            )

    def test_source_mutation_during_hashing_fails_closed(self) -> None:
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.txt"
            source.write_text("bounded fixture", encoding="utf-8")
            before = source.stat()
            changed = Mock(
                st_dev=before.st_dev,
                st_ino=before.st_ino,
                st_size=before.st_size,
                st_mtime_ns=before.st_mtime_ns + 1,
            )
            with patch.object(Path, "stat", side_effect=[before, changed]):
                with self.assertRaisesRegex(CorpusError, "changed while it was being hashed"):
                    _bounded_source_identity(source, 4096)

    def test_provider_failure_codes_are_reviewed_and_message_independent(self) -> None:
        mappings = {
            "unavailable": "provider_unavailable",
            "timeout": "provider_timeout",
            "invalid_output": "invalid_provider_output",
            "empty_text": "empty_recognition",
            "unsafe_input": "unsafe_input",
            "invalid_utf8": "transcription_invalid",
        }
        for raw, expected in mappings.items():
            with self.subTest(raw=raw):
                self.assertEqual(
                    _stable_recognition_reason(ProviderError("arbitrary", code=raw)),
                    expected,
                )
        self.assertEqual(_stable_recognition_reason(RuntimeError("private one")), "recognition_failed")
        self.assertEqual(_stable_recognition_reason(RuntimeError("private two")), "recognition_failed")

    def test_evaluation_and_benchmark_share_identity_and_pseudonyms(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_case_id = "private-owner-and-project"
            (root / "note.txt").write_text("#T Safe fixture", encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": raw_case_id,
                            "source": "note.txt",
                            "expected": {
                                "normalized_transcription": "#t safe fixture",
                                "object_counts": {"task": 1},
                            },
                        }
                    ]
                ),
            )
            router = self.router(root)
            acceptance = evaluate(router, manifest_path)
            benchmark = benchmark_corpus(router, manifest_path, ["plain-text"])
            self.assertEqual(acceptance["corpus_identity"], benchmark["corpus_identity"])
            self.assertEqual(acceptance["cases"][0]["id"], benchmark["cases"][0]["case_id"])
            self.assertEqual(
                router.store.latest_acceptance()["corpus_identity"],
                router.store.benchmark_runs()[0]["corpus_identity"],
            )
            public = json.dumps({"acceptance": acceptance, "benchmark": benchmark})
            self.assertNotIn(raw_case_id, public)
            self.assertNotIn("Safe fixture", public)

    def test_correction_per_kind_and_recognition_failure_evidence(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "all.txt").write_text(
                "#T Task\n#I Idea\n#P Prompt\nQuestion?\n#K Reference",
                encoding="utf-8",
            )
            (root / "mixed.txt").write_text(
                "#T One task\nUnexpected reference", encoding="utf-8"
            )
            (root / "invalid.txt").write_bytes(b"\xff\xfe\xfd")
            (root / "excluded.txt").write_text("#K Excluded", encoding="utf-8")
            manifest_path = root / "manifest.json"
            raw_ids = ["private-all", "private-mixed", "private-failed", "private-excluded"]
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": raw_ids[0],
                            "source": "all.txt",
                            "expected": {
                                "object_counts": {
                                    "task": 1,
                                    "idea": 1,
                                    "prompt": 1,
                                    "question": 1,
                                    "reference": 1,
                                }
                            },
                        },
                        {
                            "id": raw_ids[1],
                            "source": "mixed.txt",
                            "expected": {"object_counts": {"task": 2, "idea": 1}},
                        },
                        {
                            "id": raw_ids[2],
                            "source": "invalid.txt",
                            "expected": {"object_counts": {"prompt": 1}},
                        },
                        {
                            "id": raw_ids[3],
                            "source": "excluded.txt",
                            "expected": {"object_counts": {"reference": 99}},
                            "excluded": True,
                        },
                    ]
                ),
            )
            router = self.router(root)
            report = evaluate(router, manifest_path)
            metrics = report["metrics"]
            self.assertEqual(metrics["correction_measured_cases"], 3)
            self.assertEqual(metrics["correction_required_cases"], 2)
            self.assertEqual(metrics["correction_rate"], 2 / 3)
            self.assertIn("not an observed operator-edit rate", metrics["correction_rate_definition"])
            per_kind = metrics["per_kind_extraction_recall"]
            self.assertEqual(per_kind["task"], {"expected_count": 3, "matched_count": 2, "recall": 2 / 3})
            self.assertEqual(per_kind["idea"], {"expected_count": 2, "matched_count": 1, "recall": 0.5})
            self.assertEqual(per_kind["prompt"], {"expected_count": 2, "matched_count": 1, "recall": 0.5})
            self.assertEqual(per_kind["question"], {"expected_count": 1, "matched_count": 1, "recall": 1.0})
            self.assertEqual(per_kind["reference"], {"expected_count": 1, "matched_count": 1, "recall": 1.0})
            failed = next(case for case in report["cases"] if case.get("failure_code") == "transcription_invalid")
            self.assertTrue(failed["capture_preserved"])
            self.assertFalse(failed["recognition_succeeded"])
            self.assertFalse(failed["interpretation_succeeded"])
            self.assertFalse(failed["routing_completed"])
            self.assertEqual(failed["failure_stage"], "recognition")
            self.assertEqual(failed["object_metrics"]["expected_by_kind"]["prompt"], 1)
            self.assertEqual(failed["object_metrics"]["matched_by_kind"]["prompt"], 0)
            self.assertEqual(metrics["capture_preservation_rate"], 1.0)
            self.assertEqual(metrics["recognition_success_rate"], 2 / 3)
            self.assertEqual(metrics["processing_success_rate"], 2 / 3)
            self.assertEqual(metrics["object_kind_precision"], 6 / 7)
            self.assertEqual(metrics["failures_by_stage"], {"recognition": 1})
            self.assertEqual(metrics["failures_by_reason"], {"transcription_invalid": 1})
            for raw_id in raw_ids:
                self.assertNotIn(raw_id, json.dumps(report))

            direct = router.process_path(root / "invalid.txt")
            extraction = router.store.get_capture(direct.capture_id)["extractions"][-1]
            self.assertEqual(extraction["engine"], "recognition-failure")
            self.assertEqual(extraction["metadata"]["failure_stage"], "recognition")
            self.assertEqual(extraction["metadata"]["reason_code"], "transcription_invalid")
            benchmark = benchmark_corpus(router, manifest_path, ["plain-text"])
            self.assertEqual(benchmark["providers"][0]["failures"], {"transcription_invalid": 1})

    def test_unmeasured_correction_is_null_and_interpretation_failure_is_grouped(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "marker-only.txt").write_text("#T", encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [{"id": "private-unmeasured", "source": "marker-only.txt", "expected": {}}]
                ),
            )
            report = evaluate(self.router(root), manifest_path)
            case = report["cases"][0]
            self.assertTrue(case["capture_preserved"])
            self.assertTrue(case["recognition_succeeded"])
            self.assertFalse(case["interpretation_succeeded"])
            self.assertEqual(case["failure_stage"], "interpretation")
            self.assertEqual(case["failure_code"], "interpretation_empty")
            self.assertIsNone(report["metrics"]["correction_rate"])
            self.assertEqual(report["metrics"]["correction_measured_cases"], 0)
            self.assertEqual(report["metrics"]["correction_required_cases"], 0)
            self.assertEqual(report["metrics"]["failures_by_stage"], {"interpretation": 1})

    def test_routing_failure_does_not_erase_successful_extraction_metrics(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "task.txt").write_text("#T Durable task", encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": "private-object-only-routing-failure",
                            "source": "task.txt",
                            "expected": {"object_counts": {"task": 1}},
                        },
                        {
                            "id": "private-object-and-route-failure",
                            "source": "task.txt",
                            "expected": {
                                "object_counts": {"task": 1},
                                "destination": "planner_buckets",
                            },
                        },
                    ]
                ),
            )
            with patch.object(
                OperationalRouter,
                "deliver_route",
                side_effect=RuntimeError("arbitrary private delivery detail"),
            ):
                report = evaluate(self.router(root), manifest_path)
            case, routed_case = report["cases"]
            self.assertTrue(case["capture_preserved"])
            self.assertTrue(case["recognition_succeeded"])
            self.assertTrue(case["interpretation_succeeded"])
            self.assertFalse(case["routing_completed"])
            self.assertFalse(case["processing_succeeded"])
            self.assertEqual(case["failure_stage"], "routing")
            self.assertEqual(case["failure_code"], "routing_incomplete")
            self.assertEqual(case["object_metrics"]["expected_total"], 1)
            self.assertEqual(case["object_metrics"]["actual_total"], 1)
            self.assertEqual(case["object_metrics"]["matched"], 1)
            self.assertEqual(case["object_metrics"]["actual_by_kind"]["task"], 1)
            self.assertEqual(case["object_metrics"]["matched_by_kind"]["task"], 1)
            self.assertTrue(case["object_metrics"]["object_count_match"])
            self.assertFalse(case["correction_required"])
            self.assertEqual(routed_case["object_metrics"]["matched"], 1)
            self.assertTrue(routed_case["routing_metrics"]["destination_accuracy"])
            self.assertTrue(routed_case["correction_required"])
            self.assertEqual(report["metrics"]["correction_rate"], 0.5)
            self.assertEqual(report["metrics"]["object_kind_precision"], 1.0)
            self.assertEqual(
                report["metrics"]["per_kind_extraction_recall"]["task"],
                {"expected_count": 2, "matched_count": 2, "recall": 1.0},
            )
            self.assertEqual(report["metrics"]["failures_by_stage"], {"routing": 2})

    def test_extraction_and_destination_failures_are_independent_when_routing_succeeds(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "task.txt").write_text("#T Durable task", encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": "private-wrong-extraction",
                            "source": "task.txt",
                            "expected": {"object_counts": {"idea": 1}},
                        },
                        {
                            "id": "private-wrong-destination",
                            "source": "task.txt",
                            "expected": {
                                "object_counts": {"task": 1},
                                "destination": "prompt_vault",
                            },
                        },
                    ]
                ),
            )

            report = evaluate(self.router(root), manifest_path)
            extraction_case, destination_case = report["cases"]
            self.assertTrue(extraction_case["routing_completed"])
            self.assertFalse(extraction_case["object_metrics"]["object_count_match"])
            self.assertTrue(extraction_case["correction_required"])
            self.assertTrue(destination_case["object_metrics"]["object_count_match"])
            self.assertTrue(destination_case["routing_completed"])
            self.assertFalse(destination_case["routing_metrics"]["destination_accuracy"])
            self.assertTrue(destination_case["correction_required"])

    def test_post_preservation_oserror_is_a_processing_failure(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "task.txt").write_text("#T Preserved task", encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": "private-post-preservation-failure",
                            "source": "task.txt",
                            "expected": {"object_counts": {"task": 1}},
                        }
                    ]
                ),
            )
            private_detail = "private post-preservation operating-system detail"
            with patch.object(
                OperationalRouter,
                "_recognize_and_persist",
                side_effect=OSError(private_detail),
            ):
                report = evaluate(self.router(root), manifest_path)

            case = report["cases"][0]
            self.assertTrue(case["capture_preserved"])
            self.assertFalse(case["recognition_succeeded"])
            self.assertFalse(case["processing_succeeded"])
            self.assertEqual(case["failure_stage"], "processing")
            self.assertEqual(case["failure_code"], "processing_failed")
            self.assertEqual(report["metrics"]["failures_by_stage"], {"processing": 1})
            self.assertEqual(
                report["metrics"]["failures_by_reason"], {"processing_failed": 1}
            )
            self.assertNotIn(private_detail, json.dumps(report))

    def test_correction_is_scoped_to_supplied_expectations(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "transcription.txt").write_text("#T Exact text", encoding="utf-8")
            (root / "routing.txt").write_text("#T Routed text", encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": "private-transcription-only",
                            "source": "transcription.txt",
                            "expected": {"normalized_transcription": "#t exact text"},
                        },
                        {
                            "id": "private-routing",
                            "source": "routing.txt",
                            "expected": {"destination": "planner_buckets"},
                        },
                    ]
                ),
            )
            with patch.object(
                OperationalRouter,
                "deliver_route",
                side_effect=RuntimeError("downstream routing unavailable"),
            ):
                report = evaluate(self.router(root), manifest_path)
            transcription_case, routing_case = report["cases"]
            self.assertFalse(transcription_case["processing_succeeded"])
            self.assertEqual(transcription_case["ocr"]["character_error_rate"], 0.0)
            self.assertFalse(transcription_case["correction_required"])
            self.assertFalse(routing_case["routing_completed"])
            # A proposed route is not a completed routing comparison.
            self.assertTrue(routing_case["routing_metrics"]["destination_accuracy"])
            self.assertTrue(routing_case["correction_required"])
            self.assertEqual(report["metrics"]["correction_measured_cases"], 2)
            self.assertEqual(report["metrics"]["correction_required_cases"], 1)
            self.assertEqual(report["metrics"]["correction_rate"], 0.5)

    def test_evaluation_executes_all_cases_from_preflighted_snapshots(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_original = root / "first.txt"
            second_original = root / "second.txt"
            first_original.write_text("#T First identity bytes", encoding="utf-8")
            second_bytes = "#I Second identity bytes"
            second_original.write_text(second_bytes, encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": "private-first",
                            "source": "first.txt",
                            "expected": {
                                "normalized_transcription": "#t first identity bytes"
                            },
                        },
                        {
                            "id": "private-second",
                            "source": "second.txt",
                            "expected": {
                                "normalized_transcription": "#i second identity bytes"
                            },
                        },
                    ]
                ),
            )
            original_process = OperationalRouter.process_path
            executed: list[Path] = []

            def process_snapshot(instance: OperationalRouter, source: Path):
                snapshot = Path(source)
                executed.append(snapshot)
                self.assertNotIn(snapshot, {first_original, second_original})
                self.assertEqual(snapshot.suffix, ".txt")
                if len(executed) == 1:
                    # Mutate a later original after all snapshots must already exist.
                    second_original.write_text("#I bytes outside identity", encoding="utf-8")
                else:
                    self.assertEqual(snapshot.read_text(encoding="utf-8"), second_bytes)
                    # ABA restore makes the final original recheck pass; executed bytes still came
                    # exclusively from the content-addressed snapshot.
                    second_original.write_text(second_bytes, encoding="utf-8")
                return original_process(instance, snapshot)

            router = self.router(root)
            with patch.object(
                OperationalRouter,
                "process_path",
                autospec=True,
                side_effect=process_snapshot,
            ):
                report = evaluate(router, manifest_path)
            self.assertEqual(len(executed), 2)
            self.assertTrue(all("note-router-acceptance-" in str(path) for path in executed))
            self.assertEqual(
                [case["ocr"]["character_error_rate"] for case in report["cases"]],
                [0.0, 0.0],
            )
            self.assertIsNotNone(router.store.latest_acceptance())

    def test_benchmark_executes_all_cases_from_preflighted_snapshots(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_original = root / "first.txt"
            second_original = root / "second.txt"
            first_original.write_text("first identity bytes", encoding="utf-8")
            second_bytes = "second identity bytes"
            second_original.write_text(second_bytes, encoding="utf-8")
            manifest_path = root / "manifest.json"
            self.write_manifest(
                manifest_path,
                self.manifest(
                    [
                        {
                            "id": "private-first",
                            "source": "first.txt",
                            "expected": {"normalized_transcription": "first identity bytes"},
                        },
                        {
                            "id": "private-second",
                            "source": "second.txt",
                            "expected": {"normalized_transcription": "second identity bytes"},
                        },
                    ]
                ),
            )
            router = self.router(root)
            provider = router.providers.get("plain-text")
            original_recognize = provider.recognize
            executed: list[Path] = []

            def recognize_snapshot(source: Path, maximum: int):
                snapshot = Path(source)
                executed.append(snapshot)
                self.assertNotIn(snapshot, {first_original, second_original})
                self.assertEqual(snapshot.suffix, ".txt")
                if len(executed) == 1:
                    second_original.write_text("bytes outside identity", encoding="utf-8")
                else:
                    self.assertEqual(snapshot.read_text(encoding="utf-8"), second_bytes)
                    second_original.write_text(second_bytes, encoding="utf-8")
                return original_recognize(snapshot, maximum)

            with patch.object(provider, "recognize", side_effect=recognize_snapshot):
                report = benchmark_corpus(router, manifest_path, ["plain-text"])
            self.assertEqual(len(executed), 2)
            self.assertTrue(all("note-router-benchmark-" in str(path) for path in executed))
            self.assertEqual(
                [case["metrics"]["character_error_rate"] for case in report["cases"]],
                [0.0, 0.0],
            )
            self.assertEqual(len(router.store.benchmark_runs()), 1)


if __name__ == "__main__":
    unittest.main()
