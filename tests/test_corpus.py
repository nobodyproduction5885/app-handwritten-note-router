from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from note_router.operational.config import OperationalConfig
from note_router.operational.corpus import CorpusError, evaluate
from note_router.operational.pipeline import OperationalRouter


class CorpusTests(unittest.TestCase):
    def test_synthetic_evaluation_is_redacted_and_rejects_traversal(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary); fixture = root / "task.txt"
            fixture.write_text("#T Buy fence posts", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"schema_version":1,"cases":[{"id":"task","source":"task.txt","expect":{"ocr_substrings":["Buy"],"object_kinds":["task"],"destinations":["planner_buckets"],"route_keys":["Inbox"],"review":False}}]}), encoding="utf-8")
            router = OperationalRouter(OperationalConfig.from_paths(root/"data", root/"inbox", stable_seconds=0))
            report = evaluate(router, manifest)
            self.assertEqual(report["metrics"]["route_match_rate"], 1.0)
            self.assertNotIn("fence posts", json.dumps(report).lower())
            manifest.write_text(json.dumps({"schema_version":1,"cases":[{"id":"bad","source":"../secret.txt"}]}), encoding="utf-8")
            with self.assertRaises(CorpusError):
                evaluate(router, manifest)

    def test_actual_metrics_are_independent_of_expectation_matches_and_repeatable(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/"auto.txt").write_text("#T Automatic",encoding="utf-8")
            (root/"review.txt").write_text("General observation",encoding="utf-8")
            (root/"failure.bin").write_bytes(b"unsupported")
            cases=[
              {"id":"auto","source":"auto.txt","expect":{"review":False}},
              {"id":"expected-review","source":"review.txt","expect":{"review":True}},
              {"id":"unexpected-review","source":"review.txt","expect":{"review":False}},
              {"id":"failure","source":"failure.bin","expect":{"review":False}}]
            manifest=root/"manifest.json"; manifest.write_text(json.dumps({"schema_version":1,"cases":cases}),encoding="utf-8")
            router=OperationalRouter(OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0))
            first=evaluate(router,manifest); second=evaluate(router,manifest)
        self.assertEqual(first["metrics"],second["metrics"])
        self.assertTrue(first["cases"][0]["stage_timing_ms"])
        self.assertEqual(first["metrics"]["no_touch_routing_rate"],0.25)
        self.assertEqual(first["metrics"]["review_rate"],0.5)
        self.assertEqual(first["metrics"]["failure_rate"],0.25)
        self.assertNotEqual(first["cases"][2]["id"], "unexpected-review")
        self.assertFalse(first["cases"][2]["review_expectation_matched"])

    def test_manifest_validation_rejects_empty_duplicate_and_unknown_expectations(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary); manifest=root/"manifest.json"
            router=OperationalRouter(OperationalConfig.from_paths(root/"data",root/"inbox",stable_seconds=0))
            for cases in ([],[{"id":"x","source":"a"},{"id":"x","source":"b"}],
                          [{"id":"x","source":"a","expect":{"unknown":True}}]):
                manifest.write_text(json.dumps({"schema_version":1,"cases":cases}),encoding="utf-8")
                with self.assertRaises(CorpusError): evaluate(router,manifest)
