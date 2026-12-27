from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import sys
import threading
import time
import unittest
import uuid

from note_router.operational.adapters.base import DestinationDeliveryError
from note_router.operational.config import ConfigurationError, OperationalConfig
from note_router.operational.destinations import write_destination_profiles
from note_router.operational.pipeline import OperationalRouter
from note_router.operational.planner import PlannerContractError
from note_router.operational.providers import (
    ExternalCommandConfig,
    ExternalCommandProvider,
    ProviderError,
    write_provider_profiles,
)
from note_router.operational.providers.tesseract import TesseractProvider
from note_router.operational.server import OperationalHTTPServer
from note_router.operational.store import StoreError


_PROMPT_FIXTURE_NAMESPACE = uuid.UUID("c7561199-1274-4875-9dc8-52605e18a812")


def _pinned_prompt_response(payload: dict[str, object]) -> dict[str, object]:
    tags = payload.get("tags", [])
    assert isinstance(tags, list)
    prompt_id = str(payload["id"])
    timestamp = "2026-08-12T00:00:00.000Z"
    return {
        "data": {
            "prompt": {
                "id": prompt_id,
                "slug": payload["slug"],
                "title": payload["title"],
                "description": payload["description"],
                "category": payload["category"],
                "isFavorite": payload["isFavorite"],
                "rating": payload["rating"],
                "body": payload["body"],
                "tags": [
                    {
                        "id": str(uuid.uuid5(_PROMPT_FIXTURE_NAMESPACE, f"{prompt_id}:{label}")),
                        "label": label,
                    }
                    for label in reversed(tags)
                ],
                "latestVersion": {
                    "id": str(uuid.uuid5(_PROMPT_FIXTURE_NAMESPACE, f"{prompt_id}:version")),
                    "semanticVersion": payload["semanticVersion"],
                    "body": payload["body"],
                    "format": payload["format"],
                    "changelog": payload["changelog"],
                    "createdAt": timestamp,
                    "updatedAt": timestamp,
                },
                "createdAt": timestamp,
                "updatedAt": timestamp,
            }
        }
    }


class _PromptHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        try:
            super().handle()
        except ConnectionAbortedError:
            return

    @property
    def mode(self) -> str:
        return self.server.mode  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.mode == "slow-drip":
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "4")
            self.end_headers()
            for byte in b"{}  ":
                try:
                    self.wfile.write(bytes([byte])); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    break
                time.sleep(0.06)
            return
        if self.mode == "nested-json":
            data = b'{"nested":' + (b"[" * 10_000) + b"0" + (b"]" * 10_000) + b"}"
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.mode == "missing-id":
            status, response = 201, _pinned_prompt_response(payload)
            del response["data"]["prompt"]["id"]  # type: ignore[index]
        elif self.mode == "malicious-error":
            status, response = 503, {"error": {
                "code": "INTERNAL_ERROR",
                "message": "private-note-body-must-not-persist",
                "details": {"requestId": "private-note-body-must-not-persist"},
            }}
        else:
            status, response = 201, _pinned_prompt_response(payload)
        data = json.dumps(response).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        data = json.dumps({
            "error": {"code": "NOT_FOUND", "message": "Prompt not found", "details": {}},
        }).encode("utf-8")
        self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _PromptServer:
    def __init__(self, mode: str) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _PromptHandler)
        self.server.mode = mode  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/api"

    def __enter__(self) -> "_PromptServer":
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.server.shutdown(); self.server.server_close(); self.thread.join()


class DeliverySafetyTests(unittest.TestCase):
    @staticmethod
    def router(root: Path) -> OperationalRouter:
        return OperationalRouter(OperationalConfig.from_paths(root / "data", root / "inbox", stable_seconds=0))

    @staticmethod
    def update_profile(router: OperationalRouter, identifier: str, **updates: object) -> None:
        value = json.loads(router.config.destination_profiles_path.read_text(encoding="utf-8"))
        profile = next(item for item in value["profiles"] if item["id"] == identifier)
        profile.update(updates)
        write_destination_profiles(router.config.destination_profiles_path, value)
        router.reload_destinations()

    @staticmethod
    def process_prompt(router: OperationalRouter, name: str = "prompt.txt") -> dict:
        source = router.config.inbox_dir / name
        source.write_text(f"#P Safe contract test {name}", encoding="utf-8")
        result = router.process_path(source)
        route = router.store.latest_route_for_object(result.object_ids[0])
        assert route is not None
        return {"result": result, "route": route}

    def directory_symlink_or_skip(self, target: Path, link: Path) -> None:
        try:
            os.symlink(target, link, target_is_directory=True)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"Directory link/reparse creation is unavailable: {exc}")

    def test_prompt_success_requires_explicit_matching_identity(self) -> None:
        with TemporaryDirectory() as temporary, _PromptServer("missing-id") as fake, patch.dict(
            os.environ, {"PROMPT_VAULT_API_KEY": "synthetic-test-key"}, clear=False
        ):
            router = self.router(Path(temporary))
            self.update_profile(
                router, "prompt-vault-direct", enabled=True, endpoint=fake.url,
                failure_policy="strict",
                retry={"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            )
            processed = self.process_prompt(router)
            self.assertEqual(processed["result"].status, "partial")
            attempt = router.store.delivery_attempts(int(processed["route"]["id"]))[0]
            self.assertEqual(attempt["response_metadata"]["reason_code"], "incompatible_response")

    def test_invalid_credential_and_malicious_response_use_fallback_without_leak(self) -> None:
        with TemporaryDirectory() as temporary, _PromptServer("created") as fake:
            router = self.router(Path(temporary))
            self.update_profile(
                router, "prompt-vault-direct", enabled=True, endpoint=fake.url,
                failure_policy="outbox_fallback",
                retry={"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            )
            credential = "synthetic-header\r\nprivate-marker"
            captured_logs = StringIO()
            with (
                patch.dict(os.environ, {"PROMPT_VAULT_API_KEY": credential}, clear=False),
                redirect_stdout(captured_logs),
                redirect_stderr(captured_logs),
            ):
                processed = self.process_prompt(router, "invalid-credential.txt")
            self.assertEqual(processed["result"].status, "routed")
            attempts = router.store.delivery_attempts(int(processed["route"]["id"]))
            self.assertEqual(attempts[1]["response_metadata"]["reason_code"], "credential_invalid")
            self.assertEqual(attempts[0]["actual_delivery_mode"], "outbox")
            durable_surfaces = [
                router.config.database_path.read_text(encoding="latin1"),
                json.dumps(attempts, sort_keys=True),
                captured_logs.getvalue(),
            ]
            durable_surfaces.extend(
                path.read_text(encoding="utf-8")
                for path in router.config.outbox_dir.rglob("*.json")
            )
            self.assertNotIn("private-marker", "\n".join(durable_surfaces))
            self.assertNotIn("synthetic-header", "\n".join(durable_surfaces))

            fake.server.mode = "malicious-error"  # type: ignore[attr-defined]
            with patch.dict(os.environ, {"PROMPT_VAULT_API_KEY": "synthetic-test-key"}, clear=False):
                malicious = self.process_prompt(router, "malicious-response.txt")
            self.assertEqual(malicious["result"].status, "routed")
            self.assertNotIn(
                "private-note-body-must-not-persist",
                router.config.database_path.read_text(encoding="latin1"),
            )

            fake.server.mode = "nested-json"  # type: ignore[attr-defined]
            with patch.dict(os.environ, {"PROMPT_VAULT_API_KEY": "synthetic-test-key"}, clear=False):
                nested = self.process_prompt(router, "nested-response.txt")
            self.assertEqual(nested["result"].status, "routed")
            nested_attempts = router.store.delivery_attempts(int(nested["route"]["id"]))
            self.assertEqual(
                nested_attempts[1]["response_metadata"]["reason_code"],
                "incompatible_response",
                nested_attempts,
            )

    def test_prompt_total_timeout_is_absolute_for_slow_drip_body(self) -> None:
        with TemporaryDirectory() as temporary, _PromptServer("slow-drip") as fake, patch.dict(
            os.environ, {"PROMPT_VAULT_API_KEY": "synthetic-test-key"}, clear=False
        ):
            router = self.router(Path(temporary))
            self.update_profile(
                router, "prompt-vault-direct", enabled=True, endpoint=fake.url,
                failure_policy="strict", connect_timeout_seconds=0.1, total_timeout_seconds=0.1,
                retry={"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            )
            started = time.perf_counter()
            processed = self.process_prompt(router, "slow-drip.txt")
            elapsed = time.perf_counter() - started
            self.assertEqual(processed["result"].status, "partial")
            self.assertLess(elapsed, 0.5)
            attempt = router.store.delivery_attempts(int(processed["route"]["id"]))[0]
            self.assertEqual(attempt["response_metadata"]["reason_code"], "timeout")

    def test_planner_conflict_falls_back_and_disabled_explicit_profile_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary); router = self.router(root)
            handoff = root / "external-handoff"
            handoff.mkdir(); (handoff / "unrelated.txt").write_text("owned elsewhere", encoding="utf-8")
            self.update_profile(
                router, "planner-buckets-handoff", enabled=True, handoff_dir=str(handoff),
                failure_policy="outbox_fallback",
            )
            task = router.config.inbox_dir / "task.txt"; task.write_text("#T Visible fallback", encoding="utf-8")
            result = router.process_path(task)
            route = router.store.latest_route_for_object(result.object_ids[0]); assert route is not None
            attempts = router.store.delivery_attempts(int(route["id"]))
            self.assertEqual(result.status, "routed")
            self.assertEqual(attempts[0]["actual_delivery_mode"], "outbox")
            self.assertEqual(attempts[1]["response_metadata"]["reason_code"], "handoff_conflict")
            self.assertEqual((handoff / "unrelated.txt").read_text(encoding="utf-8"), "owned elsewhere")

            self.update_profile(router, "planner-buckets-handoff", enabled=False, handoff_dir=None)
            with self.assertRaisesRegex(StoreError, "disabled"):
                router.planner_handoff("planner-buckets-handoff")

    def test_outbox_conflict_has_durable_failed_attempt(self) -> None:
        with TemporaryDirectory() as temporary:
            router = self.router(Path(temporary))
            processed = self.process_prompt(router)
            route = router.store.get_route(int(processed["route"]["id"])); assert route is not None
            artifact = Path(str(route["external_ref"])); artifact.write_text("conflicting bytes", encoding="utf-8")
            with self.assertRaises(StoreError):
                router.retry_route(int(route["id"]))
            latest = router.store.delivery_attempts(int(route["id"]))[0]
            self.assertEqual(latest["status"], "failed")
            self.assertEqual(latest["response_metadata"]["reason_code"], "outbox_conflict")
            self.assertEqual(artifact.read_text(encoding="utf-8"), "conflicting bytes")

    def test_outbox_rejects_link_or_reparse_directories_before_publication(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "initial-data"
            data.mkdir()
            outside_initial = root / "outside-initial"
            outside_initial.mkdir()
            self.directory_symlink_or_skip(outside_initial, data / "outbox")
            unsafe_config = OperationalConfig.from_paths(
                data, root / "initial-inbox", stable_seconds=0
            )
            with self.assertRaisesRegex(ConfigurationError, "link or reparse-point"):
                unsafe_config.ensure()
            self.assertEqual(list(outside_initial.iterdir()), [])

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            router = self.router(root)
            destination = router.config.outbox_dir / "prompt_vault"
            destination.rmdir()
            outside_publish = root / "outside-publish"
            outside_publish.mkdir()
            self.directory_symlink_or_skip(outside_publish, destination)

            processed = self.process_prompt(router, "linked-outbox.txt")
            route = router.store.get_route(int(processed["route"]["id"])); assert route is not None
            attempt = router.store.delivery_attempts(int(route["id"]))[0]
            self.assertEqual(processed["result"].status, "partial")
            self.assertEqual(route["status"], "failed")
            self.assertEqual(attempt["status"], "failed")
            self.assertEqual(list(outside_publish.iterdir()), [])

    def test_default_unrouted_outbox_supports_operator_reroute(self) -> None:
        with TemporaryDirectory() as temporary:
            router = self.router(Path(temporary))
            processed = self.process_prompt(router, "reroute-unrouted.txt")
            corrected = router.reroute_object(processed["route"]["object_id"], "unrouted")
            route = router.store.latest_route_for_object(corrected["id"]); assert route is not None
            artifact = Path(str(route["external_ref"]))
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            attempt = router.store.delivery_attempts(int(route["id"]))[0]

            self.assertEqual(corrected["status"], "routed")
            self.assertEqual(route["destination"], "unrouted")
            self.assertEqual(route["status"], "delivered")
            self.assertEqual(payload["destination"], "unrouted")
            self.assertEqual(attempt["profile_id"], "unrouted-outbox")
            self.assertEqual(attempt["actual_delivery_mode"], "outbox")

    def test_outbox_publish_race_accepts_only_identical_winner(self) -> None:
        with TemporaryDirectory() as temporary:
            router = self.router(Path(temporary))
            real_link = os.link
            raced: list[Path] = []

            def publish_identical_then_lose(source, target, *args, **kwargs):
                target_path = Path(target)
                if target_path.parent.parent.name == "outbox":
                    target_path.write_bytes(Path(source).read_bytes())
                    raced.append(target_path)
                    raise FileExistsError(17, "simulated concurrent publication", str(target_path))
                return real_link(source, target, *args, **kwargs)

            with patch("note_router.operational.pipeline.os.link", side_effect=publish_identical_then_lose):
                processed = self.process_prompt(router, "identical-race.txt")

            route = router.store.get_route(int(processed["route"]["id"])); assert route is not None
            expected_path, expected_bytes = router._artifact_for(route)
            self.assertEqual(processed["result"].status, "routed")
            self.assertEqual(route["status"], "delivered")
            self.assertEqual(raced, [expected_path])
            self.assertEqual(expected_path.read_bytes(), expected_bytes)

    def test_outbox_publish_race_preserves_conflicting_winner(self) -> None:
        with TemporaryDirectory() as temporary:
            router = self.router(Path(temporary))
            real_link = os.link
            conflict = b"concurrent conflicting evidence"

            def publish_conflict_then_lose(source, target, *args, **kwargs):
                target_path = Path(target)
                if target_path.parent.parent.name == "outbox":
                    target_path.write_bytes(conflict)
                    raise FileExistsError(17, "simulated concurrent publication", str(target_path))
                return real_link(source, target, *args, **kwargs)

            with patch("note_router.operational.pipeline.os.link", side_effect=publish_conflict_then_lose):
                processed = self.process_prompt(router, "conflict-race.txt")

            route = router.store.get_route(int(processed["route"]["id"])); assert route is not None
            artifact, _ = router._artifact_for(route)
            attempt = router.store.delivery_attempts(int(route["id"]))[0]
            self.assertEqual(processed["result"].status, "partial")
            self.assertEqual(route["status"], "failed")
            self.assertEqual(attempt["response_metadata"]["reason_code"], "outbox_conflict")
            self.assertEqual(artifact.read_bytes(), conflict)

    def test_fallback_conflict_records_failed_outbox_attempt(self) -> None:
        with TemporaryDirectory() as temporary:
            router = self.router(Path(temporary))
            self.update_profile(
                router, "prompt-vault-direct", enabled=True, failure_policy="outbox_fallback",
                retry={"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            )
            original_write = router._write_outbox_artifact
            artifacts: list[Path] = []
            conflict = b"conflicting fallback evidence"

            def conflicting_fallback(route):
                path, _ = router._artifact_for(route)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(conflict)
                artifacts.append(path)
                return original_write(route)

            with patch.dict(
                os.environ, {"PROMPT_VAULT_API_KEY": "invalid\r\ncredential"}, clear=False
            ), patch.object(router, "_write_outbox_artifact", side_effect=conflicting_fallback):
                processed = self.process_prompt(router, "fallback-conflict.txt")

            route = processed["route"]
            attempts = router.store.delivery_attempts(int(route["id"]))
            self.assertEqual(processed["result"].status, "partial")
            self.assertEqual(route["status"], "failed")
            self.assertEqual(attempts[0]["adapter"], "outbox")
            self.assertEqual(attempts[0]["status"], "failed")
            self.assertEqual(attempts[0]["fallback_reason"], "credential_invalid")
            self.assertEqual(attempts[0]["response_metadata"]["reason_code"], "outbox_conflict")
            self.assertEqual(attempts[1]["response_metadata"]["reason_code"], "credential_invalid")
            self.assertEqual(artifacts[0].read_bytes(), conflict)

    def test_configured_external_provider_is_used_for_operational_image(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary); router = self.router(root)
            program = root / "provider.py"
            program.write_text(
                "import json\nprint(json.dumps({'text':'#T External operational OCR','confidence':0.99,'metadata':{}}))\n",
                encoding="utf-8",
            )
            write_provider_profiles(router.config.provider_profiles_path, {
                "schema_version": 1,
                "providers": [{
                    "kind": "external_command", "id": "external-operational", "enabled": True,
                    "executable": sys.executable, "arguments": [str(program), "{input}"],
                    "timeout_seconds": 5.0, "max_stdout_bytes": 4096,
                    "max_stderr_bytes": 4096, "response_format": "json",
                }],
            })
            router.reload_providers()
            image = router.config.inbox_dir / "capture.png"
            image.write_bytes((Path(__file__).parents[1] / "samples" / "ocr_sample.png").read_bytes())
            result = router.process_path(image)
            capture = router.store.get_capture(result.capture_id); assert capture is not None
            self.assertEqual(result.status, "routed")
            self.assertEqual(capture["extractions"][-1]["engine"], "external-operational")

    def test_external_provider_deep_json_is_safe_invalid_output(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            program = root / "deep-output.py"
            program.write_text(
                "import sys\n"
                "payload = '{\"text\":\"private-deep-marker\",\"confidence\":0.9,\"metadata\":' "
                "+ '[' * 2000 + '0' + ']' * 2000 + '}'\n"
                "sys.stdout.write(payload)\n",
                encoding="utf-8",
            )
            source = root / "input.png"
            source.write_bytes(b"synthetic input")
            provider = ExternalCommandProvider(ExternalCommandConfig.from_dict({
                "id": "deep-output", "enabled": True, "executable": sys.executable,
                "arguments": [str(program), "{input}"], "timeout_seconds": 5.0,
                "max_stdout_bytes": 32 * 1024, "max_stderr_bytes": 4096,
                "response_format": "json",
            }))

            with self.assertRaises(ProviderError) as caught:
                provider.recognize(source, 1024)
            self.assertEqual(caught.exception.code, "invalid_output")
            self.assertNotIn("private-deep-marker", str(caught.exception))

    def test_external_provider_huge_number_is_safe_invalid_output(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            program = root / "huge-number-output.py"
            program.write_text(
                "import sys\n"
                "payload = '{\"text\":\"private-number-marker\",\"confidence\":' "
                "+ '9' * 5000 + ',\"metadata\":{}}'\n"
                "sys.stdout.write(payload)\n",
                encoding="utf-8",
            )
            source = root / "input.png"
            source.write_bytes(b"synthetic input")
            provider = ExternalCommandProvider(ExternalCommandConfig.from_dict({
                "id": "huge-number-output", "enabled": True, "executable": sys.executable,
                "arguments": [str(program), "{input}"], "timeout_seconds": 5.0,
                "max_stdout_bytes": 32 * 1024, "max_stderr_bytes": 4096,
                "response_format": "json",
            }))

            with self.assertRaises(ProviderError) as caught:
                provider.recognize(source, 1024)
            self.assertEqual(caught.exception.code, "invalid_output")
            self.assertNotIn("private-number-marker", str(caught.exception))

    def test_tesseract_runner_sanitizes_environment_and_bounds_output(self) -> None:
        with TemporaryDirectory() as temporary, patch.dict(
            os.environ, {"PROMPT_VAULT_API_KEY": "must-not-reach-provider"}, clear=False
        ):
            root = Path(temporary)
            inspect = root / "inspect.py"
            inspect.write_text(
                "import os\nprint(os.environ.get('PROMPT_VAULT_API_KEY','missing'))\n",
                encoding="utf-8",
            )
            provider = TesseractProvider()
            return_code, stdout, _stderr = provider._run_bounded(
                [sys.executable, str(inspect)], timeout=5.0,
                max_stdout=4096, max_stderr=4096,
            )
            self.assertEqual(return_code, 0)
            self.assertEqual(stdout.decode("utf-8").strip(), "missing")
            noisy = root / "noisy.py"; noisy.write_text("print('x' * 2048)\n", encoding="utf-8")
            with self.assertRaisesRegex(Exception, "stdout exceeded"):
                provider._run_bounded(
                    [sys.executable, str(noisy)], timeout=5.0,
                    max_stdout=128, max_stderr=4096,
                )

    def test_http_server_constructor_rejects_non_loopback_bind(self) -> None:
        with TemporaryDirectory() as temporary:
            router = self.router(Path(temporary))
            with self.assertRaises(ConfigurationError):
                OperationalHTTPServer(("0.0.0.0", 0), router)


if __name__ == "__main__":
    unittest.main()
