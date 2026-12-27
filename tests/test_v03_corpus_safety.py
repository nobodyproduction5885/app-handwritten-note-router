from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest

from note_router.operational.benchmarking import benchmark_corpus
from note_router.operational.config import OperationalConfig
from note_router.operational.corpus import (
    CorpusError,
    _object_metrics,
    _isolated_router_like,
    character_error_rate,
    evaluate,
    load_manifest,
    migrate_manifest_v1,
    migrate_v1_to_v2,
)
from note_router.operational.pipeline import OperationalRouter
from note_router.operational.providers import write_provider_profiles
from note_router.operational.store import StoreError


class CorpusEvidenceSafetyTests(unittest.TestCase):
    def router(self, root: Path, **overrides: object) -> OperationalRouter:
        return OperationalRouter(
            OperationalConfig.from_paths(
                root / "data", root / "inbox", stable_seconds=0, **overrides
            )
        )

    @staticmethod
    def write_v2(path: Path, cases: list[dict[str, object]]) -> None:
        path.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "normalization": {
                        "casefold": True,
                        "collapse_whitespace": True,
                        "strip_punctuation": False,
                    },
                    "cases": cases,
                }
            ),
            encoding="utf-8",
        )

    def test_v1_migration_is_lossless_distinct_new_and_atomic(self) -> None:
        ambiguous = {
            "schema_version": 1,
            "cases": [
                {
                    "id": "ambiguous",
                    "source": "note.txt",
                    "expect": {"destinations": ["knowledge", "prompt_vault"]},
                }
            ],
        }
        with self.assertRaisesRegex(CorpusError, "cannot be migrated losslessly"):
            migrate_v1_to_v2(ambiguous)
        ambiguous["cases"][0]["expect"] = {"route_keys": ["One", "Two"]}
        with self.assertRaisesRegex(CorpusError, "cannot be migrated losslessly"):
            migrate_v1_to_v2(ambiguous)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "manifest-v1.json"
            source.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "cases": [
                            {
                                "id": "legacy-private-id",
                                "source": "note.txt",
                                "expect": {
                                    "object_kinds": ["task"],
                                    "destinations": ["planner_buckets"],
                                    "route_keys": ["Inbox"],
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            original = source.read_bytes()
            with self.assertRaisesRegex(CorpusError, "distinct"):
                migrate_manifest_v1(source, source)

            existing = root / "existing.json"
            existing.write_text("sentinel", encoding="utf-8")
            with self.assertRaisesRegex(CorpusError, "must not already exist"):
                migrate_manifest_v1(source, existing)
            self.assertEqual(existing.read_text(encoding="utf-8"), "sentinel")

            destination = root / "manifest-v2.json"
            self.assertEqual(migrate_manifest_v1(source, destination), destination)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(load_manifest(destination)["schema_version"], 2)
            self.assertFalse(list(root.glob(".manifest-v2.json.*.tmp")))

    def test_diagnostic_preflight_pseudonyms_and_atomic_publication(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            router = self.router(root)
            router.rules["tag_routes"]["#T"]["route_key"] = "Configured Route"
            source = root / "task.txt"
            source.write_text("#T Buy nails", encoding="utf-8")
            manifest = root / "manifest.json"
            raw_id = "alice-private-project-17"
            self.write_v2(
                manifest,
                [
                    {
                        "id": raw_id,
                        "source": "task.txt",
                        "expected": {
                            "object_counts": {"task": 1},
                            "route_key": "Configured Route",
                        },
                    }
                ],
            )

            with self.assertRaisesRegex(CorpusError, "private-corpus"):
                evaluate(router, manifest, private_diagnostic_path=root / "unsafe-report.json")
            self.assertIsNone(router.store.latest_acceptance())
            self.assertFalse(router.store.status()["captures"])

            private_report = root / "private-corpus" / "report.json"
            report = evaluate(router, manifest, private_diagnostic_path=private_report)
            public_json = json.dumps(report, sort_keys=True)
            self.assertNotIn(raw_id, public_json)
            self.assertRegex(report["cases"][0]["id"], r"^case_[0-9a-f]{24}$")
            self.assertEqual(report["metrics"]["route_key_accuracy"], 1.0)
            persisted = router.store.latest_acceptance()
            assert persisted is not None
            self.assertEqual(persisted["report"], report)
            self.assertNotIn(raw_id, json.dumps(persisted, sort_keys=True))
            sensitive = json.loads(private_report.read_text(encoding="utf-8"))
            self.assertEqual(sensitive["rows"][0]["id"], raw_id)
            self.assertFalse(list(private_report.parent.glob(".report.json.*.tmp")))

    def test_object_aggregates_ignore_cases_without_object_expectations(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            router = self.router(root)
            (root / "one.txt").write_text("#T One", encoding="utf-8")
            (root / "two.txt").write_text("#T Two", encoding="utf-8")
            manifest = root / "manifest.json"
            self.write_v2(
                manifest,
                [
                    {"id": "not-measured", "source": "one.txt", "expected": {}},
                    {
                        "id": "measured",
                        "source": "two.txt",
                        "expected": {"object_counts": {"task": 1}},
                    },
                ],
            )
            report = evaluate(router, manifest)
            self.assertEqual(report["metrics"]["object_measured_cases"], 1)
            self.assertEqual(report["metrics"]["object_kind_precision"], 1.0)
            self.assertEqual(report["metrics"]["object_kind_recall"], 1.0)
            unmeasured = next(case for case in report["cases"] if not case["object_metrics"])
            self.assertEqual(unmeasured["object_metrics"], {})

    def test_work_and_case_bounds_fail_explicitly_without_persistence(self) -> None:
        with self.assertRaisesRegex(CorpusError, "cell work limit"):
            character_error_rate("a" * 2001, "b" * 2001)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "too-many.json"
            self.write_v2(
                manifest,
                [{"id": f"case-{index}", "source": "note.txt"} for index in range(65)],
            )
            with self.assertRaisesRegex(CorpusError, "64-case limit"):
                load_manifest(manifest)

            router = self.router(root / "runtime")
            with self.assertRaisesRegex(StoreError, "explicit limit"):
                router.store.record_acceptance_run(
                    "acceptance_too_many",
                    "0" * 64,
                    65,
                    {"cases": [{"id": f"case_{index}"} for index in range(65)]},
                    "2026-01-01T00:00:00Z",
                )
            self.assertIsNone(router.store.latest_acceptance())

    def test_shipped_schemas_match_runtime_corpus_bounds(self) -> None:
        schema_root = Path(__file__).resolve().parents[1] / "schemas"
        v1 = json.loads(
            (schema_root / "private-corpus-manifest-v1.schema.json").read_text(
                encoding="utf-8"
            )
        )
        v2 = json.loads(
            (schema_root / "private-corpus-manifest-v2.schema.json").read_text(
                encoding="utf-8"
            )
        )

        for schema in (v1, v2):
            cases = schema["properties"]["cases"]
            self.assertEqual(cases["minItems"], 1)
            self.assertEqual(cases["maxItems"], 64)

        v1_expect = v1["$defs"]["expect"]
        self.assertFalse(v1_expect["additionalProperties"])
        self.assertEqual(
            set(v1_expect["properties"]),
            {"ocr_substrings", "object_kinds", "destinations", "route_keys", "review"},
        )
        self.assertEqual(v1_expect["properties"]["object_kinds"]["maxItems"], 10_000)
        self.assertEqual(v1_expect["properties"]["destinations"]["items"]["maxLength"], 120)
        self.assertEqual(v1_expect["properties"]["route_keys"]["items"]["maxLength"], 120)

        transcription = v2["$defs"]["expect"]["properties"][
            "normalized_transcription"
        ]
        self.assertIn("identical per-kind counts", v2["$defs"]["expect"]["$comment"])
        self.assertEqual(transcription["maxLength"], 512 * 1024)
        self.assertEqual(transcription["x-maxUtf8Bytes"], 512 * 1024)
        mappings = v2["$defs"]["expect"]["properties"]["source_line_mapping"][
            "oneOf"
        ]
        array_mapping, object_mapping = mappings
        self.assertEqual(array_mapping["maxItems"], 10_000)
        self.assertEqual(object_mapping["maxProperties"], 5)
        self.assertEqual(object_mapping["additionalProperties"]["maxItems"], 2_000)
        self.assertLessEqual(
            object_mapping["maxProperties"]
            * object_mapping["additionalProperties"]["maxItems"],
            array_mapping["maxItems"],
        )

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            v1_path = root / "v1-invalid-expectation.json"
            v1_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "cases": [
                            {
                                "id": "case",
                                "source": "note.txt",
                                "expect": {"review": "false"},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(CorpusError, "review must be boolean"):
                load_manifest(v1_path)

            codepoint_path = root / "too-many-codepoints.json"
            self.write_v2(
                codepoint_path,
                [
                    {
                        "id": "codepoints",
                        "source": "note.txt",
                        "expected": {
                            "normalized_transcription": "a" * (512 * 1024 + 1)
                        },
                    }
                ],
            )
            with self.assertRaisesRegex(CorpusError, "normalized_transcription is invalid"):
                load_manifest(codepoint_path)

            utf8_path = root / "too-many-utf8-bytes.json"
            self.write_v2(
                utf8_path,
                [
                    {
                        "id": "utf8-bytes",
                        "source": "note.txt",
                        "expected": {
                            "normalized_transcription": "\u00e9" * (256 * 1024 + 1)
                        },
                    }
                ],
            )
            with self.assertRaisesRegex(CorpusError, "normalized_transcription is invalid"):
                load_manifest(utf8_path)

            oversized_mapping = root / "oversized-object-mapping.json"
            self.write_v2(
                oversized_mapping,
                [
                    {
                        "id": "mapping",
                        "source": "note.txt",
                        "expected": {
                            "source_line_mapping": {"task": list(range(2_001))}
                        },
                    }
                ],
            )
            with self.assertRaisesRegex(CorpusError, "map object kinds"):
                load_manifest(oversized_mapping)

            bounded_mapping = root / "bounded-object-mapping.json"
            self.write_v2(
                bounded_mapping,
                [
                    {
                        "id": "mapping",
                        "source": "note.txt",
                        "expected": {
                            "source_line_mapping": {
                                kind: list(range(2_000))
                                for kind in ("task", "idea", "prompt", "question", "reference")
                            }
                        },
                    }
                ],
            )
            loaded = load_manifest(bounded_mapping)
            self.assertEqual(
                len(loaded["cases"][0]["expected"]["source_line_mapping"]), 10_000
            )

    def test_object_ground_truth_forms_must_have_consistent_kind_counts(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            inconsistent_expectations = (
                {
                    "object_kinds": ["task"],
                    "object_counts": {"idea": 1},
                },
                {
                    "object_counts": {"task": 1},
                    "source_line_mapping": [{"kind": "idea", "line": 0}],
                },
                {
                    "object_kinds": ["task", "idea"],
                    "object_counts": {"task": 1, "idea": 1},
                    "source_line_mapping": [
                        {"kind": "task", "line": 0},
                        {"kind": "task", "line": 1},
                    ],
                },
            )
            for index, expected in enumerate(inconsistent_expectations):
                with self.subTest(index=index):
                    manifest = root / f"inconsistent-{index}.json"
                    self.write_v2(
                        manifest,
                        [{"id": f"case-{index}", "source": "note.txt", "expected": expected}],
                    )
                    with self.assertRaisesRegex(CorpusError, "inconsistent"):
                        load_manifest(manifest)

            consistent = root / "consistent.json"
            self.write_v2(
                consistent,
                [
                    {
                        "id": "consistent",
                        "source": "note.txt",
                        "expected": {
                            "object_kinds": ["idea", "task"],
                            "object_counts": {"task": 1, "idea": 1},
                            "source_line_mapping": [
                                {"kind": "task", "line": 0},
                                {"kind": "idea", "line": 1},
                            ],
                        },
                    }
                ],
            )
            loaded = load_manifest(consistent)
            self.assertEqual(
                loaded["cases"][0]["expected"]["object_counts"],
                {"idea": 1, "task": 1},
            )

        metrics = _object_metrics(
            {"object_counts": {"task": 1, "idea": 1}},
            [
                {"kind": "task", "payload": {"line_index": 0}},
                {"kind": "task", "payload": {"line_index": 1}},
            ],
        )
        self.assertEqual(metrics["expected_total"], metrics["actual_total"])
        self.assertFalse(metrics["object_count_match"])

    def test_benchmark_preflights_all_paths_and_pseudonymizes_cases(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            router = self.router(root)
            (root / "note.txt").write_text("#T Safe", encoding="utf-8")
            unsafe_manifest = root / "unsafe.json"
            self.write_v2(
                unsafe_manifest,
                [
                    {"id": "first", "source": "note.txt", "expected": {}},
                    {"id": "private-second", "source": "../escape.txt", "expected": {}},
                ],
            )
            with self.assertRaises(CorpusError):
                benchmark_corpus(router, unsafe_manifest, ["plain-text"])
            self.assertEqual(router.store.benchmark_runs(), [])

            manifest = root / "safe.json"
            raw_id = "private-benchmark-case"
            self.write_v2(
                manifest,
                [
                    {
                        "id": raw_id,
                        "source": "note.txt",
                        "expected": {"normalized_transcription": "#t safe"},
                    }
                ],
            )
            before = router.store.status()
            report = benchmark_corpus(router, manifest, ["plain-text"])
            after = router.store.status()
            self.assertEqual(before["captures"], after["captures"])
            self.assertEqual(before["objects"], after["objects"])
            self.assertEqual(before["routes"], after["routes"])
            self.assertNotIn(raw_id, json.dumps(report, sort_keys=True))
            self.assertRegex(report["cases"][0]["case_id"], r"^case_[0-9a-f]{24}$")

    def test_isolated_router_copies_rules_providers_and_limits(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            router = self.router(root, max_file_bytes=4096, max_request_bytes=8192)
            router.rules["thresholds"]["auto_route"] = 0.97
            profiles = {
                "schema_version": 1,
                "providers": [
                    {
                        "kind": "external_command",
                        "id": "disabled-local",
                        "enabled": False,
                        "executable": sys.executable,
                        "arguments": ["-c", "print('ok')", "{input}"],
                        "timeout_seconds": 1.0,
                        "max_stdout_bytes": 1024,
                        "max_stderr_bytes": 1024,
                        "response_format": "json",
                    }
                ],
            }
            write_provider_profiles(router.config.provider_profiles_path, profiles)
            router.reload_providers()
            isolated = _isolated_router_like(router, root / "isolated")
            self.assertEqual(isolated.rules, router.rules)
            self.assertEqual(isolated.provider_profiles, router.provider_profiles)
            self.assertEqual(isolated.config.max_file_bytes, 4096)
            self.assertEqual(isolated.config.max_request_bytes, 8192)
            self.assertEqual(router.store.status()["captures"], {})

            large = root / "large.txt"
            large.write_text("#T " + ("x" * 5000), encoding="utf-8")
            manifest = root / "limit-manifest.json"
            self.write_v2(
                manifest,
                [{"id": "limit-case", "source": "large.txt", "expected": {}}],
            )
            with self.assertRaisesRegex(CorpusError, "4096-byte limit"):
                evaluate(router, manifest)
            self.assertIsNone(router.store.latest_acceptance())
            self.assertEqual(router.store.status()["captures"], {})


if __name__ == "__main__":
    unittest.main()
