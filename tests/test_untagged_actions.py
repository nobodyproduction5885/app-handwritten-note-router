from __future__ import annotations

import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from note_router.operational.config import OperationalConfig
from note_router.operational.pipeline import OperationalRouter, interpret


class UntaggedActionInterpreterTests(unittest.TestCase):
    def object(self, line: str, confidence: float = 1.0):
        objects = interpret("capture_synthetic", line, confidence)
        self.assertEqual(len(objects), 1)
        return objects[0]

    def test_short_personal_imperatives(self) -> None:
        for line in ("Buy groceries", "Please wash the towels.", "Go to the library",
                     "Pick up the parcel", "Take out the recycling"):
            with self.subTest(line=line):
                obj = self.object(line)
                self.assertEqual(obj.kind, "task")
                self.assertTrue(obj.payload["inferred_action"])
                self.assertLessEqual(obj.confidence, 0.85)

    def test_action_directed_toward_another_person(self) -> None:
        for line in ("Ask Morgan to bring the ladder", "Tell Sam to lock the shed",
                     "Remind Lee to return the book", "Call Morgan",
                     "Email Rowan about the appointment"):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "task")

    def test_project_action_notes(self) -> None:
        for line in ("Update the garden plan", "Work on the storage project",
                     "Fix the leaking tap", "Add a diagram to the proposal"):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "task")

    def test_intransitive_action_with_explicit_time_cue(self) -> None:
        for line in ("Stretch tomorrow!", "Please exercise now.", "Walk tonight"):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "task")
        for line in ("Exercise", "Exercise frequency", "Rest interval", "Walking today"):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "reference")

    def test_telling_someone_a_fact_is_an_action_not_the_fact_alone(self) -> None:
        for line in ("Tell Jordan that the parcel is ready",
                     "Tell the coordinator that the room is available",
                     "Remind Avery they are welcome"):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "task")
        self.assertEqual(self.object("The parcel is ready").kind, "reference")
        self.assertEqual(self.object("Tell: communicate a fact").kind, "reference")

    def test_action_inference_does_not_join_source_lines(self) -> None:
        lines = ["Update the garden plan", "with a new planting schedule"]
        objects = interpret("capture_synthetic", "\n".join(lines), 1.0)
        self.assertEqual([obj.kind for obj in objects], ["task", "reference"])
        self.assertEqual([obj.payload["source_line"] for obj in objects], lines)
        self.assertEqual([obj.payload["line_index"] for obj in objects], [0, 1])

    def test_factual_reference_sentences(self) -> None:
        for line in ("The office closes at six.", "Water freezes at zero degrees.",
                     "Buy orders are recorded in the ledger.",
                     "Fix the cache means invalidate its entries.",
                     "Review the plan is the name of a workflow."):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "reference")

    def test_glossaries_and_definitions(self) -> None:
        for line in ("Buy: acquire goods", "Fix - a solution", "Call — a function invocation",
                     "Update = a state change", "Read buffer: temporary storage"):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "reference")

    def test_noun_phrases_and_technical_prose_are_not_commands(self) -> None:
        for line in ("Shopping list", "Garden project", "Call Stack", "Email Address",
                     "Read buffer", "Write amplification", "Clean architecture",
                     "Build systems compile source files.", "Update frequency",
                     "Buy order", "Call graph", "Reference material"):
            with self.subTest(line=line):
                self.assertEqual(self.object(line).kind, "reference")

    def test_bullets_do_not_supply_action_semantics(self) -> None:
        for prefix in ("- ", "* ", "• ", "1. ", "2) "):
            with self.subTest(prefix=prefix):
                self.assertEqual(self.object(prefix + "Garden supplies").kind, "reference")
                self.assertEqual(self.object(prefix + "Buy a notebook").kind, "task")

    def test_explicit_task_markers_override_question_and_reference_wording(self) -> None:
        for marker in ("#T ", "task: ", "todo: ", "to-do: ", "[ ] ", "☐ "):
            with self.subTest(marker=marker):
                obj = self.object(marker + "Call stack?", 0.4)
                self.assertEqual(obj.kind, "task")
                self.assertNotIn("inferred_action", obj.payload)
                self.assertEqual(obj.confidence, 0.98 if marker == "#T " else 0.4)

    def test_explicit_other_kinds_override_imperatives_and_questions(self) -> None:
        markers = {"#I ": "idea", "#P ": "prompt", "#K ": "reference",
                   "idea: ": "idea", "prompt: ": "prompt", "note: ": "reference",
                   "reference: ": "reference", "ref: ": "reference"}
        for marker, kind in markers.items():
            with self.subTest(marker=marker):
                obj = self.object(marker + "Buy a notebook?")
                self.assertEqual(obj.kind, kind)
                self.assertNotIn("inferred_action", obj.payload)

    def test_list_decorations_preserve_explicit_prefix_authority(self) -> None:
        for line, kind in (("- task: Call stack?", "task"),
                           ("• reference: Buy groceries", "reference"),
                           ("1. idea: Fix the tap?", "idea"),
                           ("2) prompt: Call Morgan", "prompt"),
                           ("- [ ] Call stack?", "task")):
            with self.subTest(line=line):
                obj = self.object(line)
                self.assertEqual(obj.kind, kind)
                self.assertNotIn("inferred_action", obj.payload)

    def test_unmarked_trailing_question_remains_question(self) -> None:
        for line in ("Buy groceries?", "Ask Morgan to bring the ladder?", "- Fix the tap?"):
            with self.subTest(line=line):
                obj = self.object(line)
                self.assertEqual(obj.kind, "question")
                self.assertNotIn("inferred_action", obj.payload)

    def test_deterministic_identity_and_original_line_provenance(self) -> None:
        text = "\n- Buy a notebook\n\nReference material\n"
        first = interpret("capture_synthetic", text, 1.0)
        second = interpret("capture_synthetic", text, 0.4)
        self.assertEqual([o.id for o in first], [o.id for o in second])
        for index, obj in enumerate(first):
            expected = "obj_" + hashlib.sha256(
                f"capture_synthetic\0{index}\0{obj.kind}\0{obj.content}".encode("utf-8")
            ).hexdigest()[:24]
            self.assertEqual(obj.id, expected)
            self.assertEqual(obj.payload["line_index"], index)
        self.assertEqual(first[0].payload["source_line"], "- Buy a notebook")
        self.assertEqual(first[0].content, "Buy a notebook")
        self.assertEqual(first[1].payload["source_line"], "Reference material")
        self.assertNotIn("inferred_action", first[1].payload)

    def test_inferred_action_confidence_never_increases_ocr_confidence(self) -> None:
        for confidence, expected in ((0.1, 0.1), (1.0, 0.85), (-1.0, 0.0), (2.0, 0.85)):
            with self.subTest(confidence=confidence):
                self.assertEqual(self.object("Buy a notebook", confidence).confidence, expected)


class UntaggedActionRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = OperationalConfig.from_paths(self.root / "data", self.root / "inbox")
        self.router = OperationalRouter(self.config)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def source(self, name: str, text: str) -> Path:
        source = self.config.inbox_dir / name
        source.write_text(text, encoding="utf-8")
        return source

    def test_inferred_tasks_require_review_even_with_zero_auto_threshold(self) -> None:
        obj = interpret("capture_synthetic", "Buy a notebook", 1.0)[0]
        for threshold in (0.9, 0.0):
            with self.subTest(threshold=threshold):
                self.router.rules["thresholds"]["auto_route"] = threshold
                decision = self.router.decide(obj)
                self.assertEqual(decision.destination, "planner_buckets")
                self.assertFalse(decision.auto_route)
                self.assertLessEqual(decision.confidence, 0.85)
                self.assertIn("requires review", decision.reason)

    def test_explicit_tag_and_prefix_routing_confidence_is_unchanged(self) -> None:
        for line in ("#T Buy a notebook", "task: Buy a notebook", "todo: Buy a notebook",
                     "[ ] Buy a notebook", "☐ Buy a notebook"):
            with self.subTest(line=line):
                obj = interpret("capture_synthetic", line, 1.0)[0]
                self.assertTrue(self.router.decide(obj).auto_route)

    def test_learned_route_keeps_destination_but_cannot_bypass_action_review(self) -> None:
        first = self.router.process_path(self.source("explicit.txt", "#T Buy a blue binder"))
        self.router.reroute_object(first.object_ids[0], "planner_buckets", "Supplies", "approved")
        before = list(self.config.outbox_dir.rglob("*.json"))
        second = self.router.process_path(self.source("inferred.txt", "Buy a blue binder"))
        obj = self.router.store.get_object(second.object_ids[0])
        route = obj["routes"][-1]
        self.assertEqual(second.status, "needs_review")
        self.assertEqual(route["route_key"], "Supplies")
        self.assertIn("correction memory example=", route["reason"])
        self.assertIn("requires review", route["reason"])
        self.assertLessEqual(route["confidence"], 0.85)
        self.assertIsNone(route["external_ref"])
        self.assertEqual(before, list(self.config.outbox_dir.rglob("*.json")))
        self.assertEqual(len(self.router.store.correction_examples()), 1)

    def test_review_approval_duplicate_processing_and_reroute_remain_durable(self) -> None:
        source = self.source("action.txt", "Buy a notebook")
        result = self.router.process_path(source)
        object_id = result.object_ids[0]
        self.assertEqual(result.status, "needs_review")
        self.assertFalse(list(self.config.outbox_dir.rglob("*.json")))
        restarted = OperationalRouter(self.config)
        duplicate = restarted.process_path(source)
        self.assertEqual(duplicate.object_ids, [object_id])
        self.assertTrue(duplicate.duplicate)
        approved = restarted.approve_object(object_id)
        route = approved["routes"][-1]
        artifact = Path(route["external_ref"])
        preserved = artifact.read_bytes()
        restarted.approve_object(object_id)
        self.assertEqual(artifact.read_bytes(), preserved)
        restarted.reroute_object(object_id, "planner_buckets", "Errands", "owner correction")
        final = OperationalRouter(self.config).store.get_object(object_id)
        self.assertEqual(final["payload"]["source_line"], "Buy a notebook")
        self.assertEqual(final["routes"][-1]["route_key"], "Errands")
        self.assertEqual(final["status"], "routed")
        self.assertEqual(len(restarted.store.correction_examples()), 1)
        self.assertTrue(restarted.store.integrity()["ok"])


if __name__ == "__main__":
    unittest.main()
