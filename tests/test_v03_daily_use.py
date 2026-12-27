from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import http.client
import json
import os
import sqlite3
import sys
import threading
import time
import unittest
import uuid
import zipfile

from note_router.operational.adapters.base import DestinationDeliveryError
from note_router.operational.backup import create_backup, restore_backup
from note_router.operational.benchmarking import benchmark_corpus
from note_router.operational.config import OperationalConfig
from note_router.operational.corpus import (
    CorpusError,
    character_error_rate,
    evaluate,
    load_manifest,
    migrate_v1_to_v2,
    word_error_rate,
)
from note_router.operational.destinations import (
    DestinationProfileError,
    validate_destination_profiles,
    validate_loopback_url,
    write_destination_profiles,
)
from note_router.operational.pipeline import OperationalRouter
from note_router.operational.planner import PlannerContractError, validate_planner_data
from note_router.operational.providers import ExternalCommandConfig, ExternalCommandProvider, ProviderError
from note_router.operational.server import OperationalHTTPServer
from note_router.operational.store import OperationalStore, SCHEMA_STATEMENTS, StoreError


_PROMPT_FIXTURE_NAMESPACE = uuid.UUID("a28fda37-10f5-4b52-83df-f20896f397dc")


def _prompt_vault_response(payload: dict[str, object]) -> dict[str, object]:
    tags = payload.get("tags", [])
    assert isinstance(tags, list)
    timestamp = "2026-08-12T00:00:00.000Z"
    prompt_id = str(payload["id"])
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


def _prompt_vault_error(code: str, message: str) -> dict[str, object]:
    return {"error": {"code": code, "message": message, "details": {"requestId": "fake-error-1"}}}


class _PromptVaultHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        # Windows can abort the test client's socket after an intentional timeout.
        # It is an expected client-side cancellation, not a fake-service failure.
        try:
            super().handle()
        except (ConnectionAbortedError, ConnectionResetError):
            return

    @property
    def state(self):
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:
        return

    def _send(self, status: int, payload: object | bytes = b"", headers: dict[str, str] | None = None) -> None:
        if isinstance(payload, bytes):
            data = payload
        else:
            data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", "application/json")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_POST(self) -> None:
        if self.path != "/api/prompts":
            self._send(404, {"error": "missing"}); return
        length = int(self.headers.get("Content-Length", "0"))
        self.state["post_count"] = self.state.get("post_count", 0) + 1
        self.state["last_headers"] = dict(self.headers.items())
        self.state["last_payload"] = json.loads(self.rfile.read(length).decode("utf-8"))
        mode = self.state.get("mode", "created")
        if mode == "timeout":
            time.sleep(0.25)
            self._send(201, _prompt_vault_response(self.state["last_payload"])); return
        if mode == "oversized":
            self._send(201, b"x" * (256 * 1024 + 1)); return
        if mode == "redirect":
            self._send(302, {}, {"Location": "http://example.test/"}); return
        if mode == "validation":
            self._send(400, _prompt_vault_error("VALIDATION_ERROR", "Request validation failed")); return
        if mode == "auth":
            self._send(401, _prompt_vault_error("UNAUTHORIZED", "Authentication failed")); return
        if mode == "rate":
            self._send(429, _prompt_vault_error("RATE_LIMITED", "Rate limit exceeded")); return
        if mode == "unavailable":
            self._send(503, _prompt_vault_error("INTERNAL_ERROR", "Service unavailable")); return
        if mode in {"duplicate", "conflict"}:
            self._send(409, _prompt_vault_error("CONFLICT", "Prompt already exists")); return
        self._send(201, _prompt_vault_response(self.state["last_payload"]), {"X-Request-Id": "fake-request-1"})

    def do_GET(self) -> None:
        if not self.path.startswith("/api/prompts/"):
            self._send(404, {"error": "missing"}); return
        payload = self.state.get("last_payload")
        if payload is None:
            self._send(404, _prompt_vault_error("NOT_FOUND", "Prompt not found")); return
        response = _prompt_vault_response(payload)
        if self.state.get("mode") == "conflict":
            response["data"]["prompt"]["title"] = "conflicting prompt"  # type: ignore[index]
        self._send(200, response, {"X-Request-Id": "fake-get-1"})


class PromptVaultFake:
    def __init__(self, mode: str = "created") -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _PromptVaultHandler)
        self.server.state = {"mode": mode, "post_count": 0}  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/api"

    @property
    def state(self):
        return self.server.state  # type: ignore[attr-defined]

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.server.shutdown(); self.server.server_close(); self.thread.join()


class DailyUsePilotTests(unittest.TestCase):
    def new_router(self, root: Path) -> OperationalRouter:
        return OperationalRouter(OperationalConfig.from_paths(root / "data", root / "inbox", stable_seconds=0))

    def profile(self, router: OperationalRouter, identifier: str, **updates: object) -> None:
        raw = json.loads(router.config.destination_profiles_path.read_text(encoding="utf-8"))
        for value in raw["profiles"]:
            if value["id"] == identifier:
                value.update(updates)
                break
        else:
            raise AssertionError(identifier)
        write_destination_profiles(router.config.destination_profiles_path, raw)
        router.reload_destinations()

    def process_prompt(self, router: OperationalRouter, name: str = "prompt.txt", content: str = "#P Draft a private test"):
        source = router.config.inbox_dir / name
        source.write_text(content, encoding="utf-8")
        result = router.process_path(source)
        capture = router.store.get_capture(result.capture_id)
        assert capture is not None
        route = router.store.latest_route_for_object(capture["objects"][0]["id"])
        assert route is not None
        return result, route

    def test_profiles_are_secret_free_atomic_and_loopback_checked(self) -> None:
        with TemporaryDirectory() as temporary:
            router = self.new_router(Path(temporary))
            original = json.loads(router.config.destination_profiles_path.read_text(encoding="utf-8"))
            bad = json.loads(json.dumps(original)); bad["profiles"][0]["api_key"] = "real-secret"
            with self.assertRaises(DestinationProfileError):
                validate_destination_profiles(bad)
            bad = json.loads(json.dumps(original)); bad["profiles"][0]["credential_env"] = "not-valid"
            with self.assertRaises(DestinationProfileError):
                validate_destination_profiles(bad)
            self.assertEqual(validate_loopback_url("http://localhost:3001/api", resolver=lambda *args, **kwargs: [(None, None, None, None, ("127.0.0.1", 3001))], resolve=True), "http://localhost:3001/api")
            self.assertEqual(validate_loopback_url("http://[::1]:3001/api", resolver=lambda *args, **kwargs: [(None, None, None, None, ("::1", 3001, 0, 0))], resolve=True), "http://[::1]:3001/api")
            with self.assertRaises(DestinationProfileError):
                validate_loopback_url("http://example.test/api")
            with self.assertRaises(DestinationProfileError):
                validate_loopback_url("http://localhost/api", resolve=True, resolver=lambda *args, **kwargs: [(None, None, None, None, ("203.0.113.7", 80))])
            before = router.config.destination_profiles_path.read_text(encoding="utf-8")
            with self.assertRaises(DestinationProfileError):
                write_destination_profiles(router.config.destination_profiles_path, {"schema_version": 1, "profiles": []})
            self.assertEqual(before, router.config.destination_profiles_path.read_text(encoding="utf-8"))

    def test_prompt_vault_direct_headers_duplicate_and_redaction(self) -> None:
        with TemporaryDirectory() as temporary, PromptVaultFake() as fake, patch.dict(os.environ, {"PROMPT_VAULT_API_KEY": "secret-value-never-persisted"}, clear=False):
            router = self.new_router(Path(temporary))
            self.profile(router, "prompt-vault-direct", enabled=True, endpoint=fake.base_url)
            result, route = self.process_prompt(router)
            self.assertEqual(result.status, "routed")
            delivered = router.store.get_route(int(route["id"]))
            assert delivered is not None
            self.assertTrue(delivered["external_ref"].startswith("prompt-vault:"), delivered)
            self.assertEqual(fake.state["last_headers"].get("X-API-Key"), "secret-value-never-persisted")
            self.assertEqual(fake.state["post_count"], 1)
            router.retry_route(int(route["id"]))
            self.assertEqual(fake.state["post_count"], 1, "delivered direct retries must remain idempotent")
            attempts = router.store.delivery_attempts(int(route["id"]))
            self.assertEqual(attempts[0]["actual_delivery_mode"], "direct")
            self.assertNotIn("secret-value-never-persisted", router.config.destination_profiles_path.read_text(encoding="utf-8"))
            self.assertNotIn("secret-value-never-persisted", router.config.database_path.read_text(encoding="latin1"))

            fake.state["mode"] = "duplicate"
            _second, duplicate_route = self.process_prompt(router, "duplicate.txt", "#P Duplicate direct prompt")
            duplicate_attempt = router.store.delivery_attempts(int(duplicate_route["id"]))[0]
            self.assertTrue(duplicate_attempt["response_metadata"].get("duplicate_verified"))

    def test_prompt_vault_failure_fallback_and_direct_failure_classes(self) -> None:
        with TemporaryDirectory() as temporary, PromptVaultFake("unavailable") as fake, patch.dict(os.environ, {"PROMPT_VAULT_API_KEY": "not-recorded"}, clear=False):
            router = self.new_router(Path(temporary))
            self.profile(router, "prompt-vault-direct", enabled=True, endpoint=fake.base_url, failure_policy="outbox_fallback")
            result, route = self.process_prompt(router)
            self.assertEqual(result.status, "routed")
            attempts = router.store.delivery_attempts(int(route["id"]))
            self.assertEqual([item["actual_delivery_mode"] for item in attempts], ["outbox", "direct"])
            self.assertEqual(attempts[0]["fallback_reason"], "unavailable")
            delivered = router.store.get_route(int(route["id"]))
            assert delivered is not None
            self.assertIn("outbox", delivered["external_ref"])

            self.profile(router, "prompt-vault-direct", failure_policy="strict")
            strict_result, strict_route = self.process_prompt(router, "strict.txt", "#P Strict direct prompt")
            self.assertEqual(strict_result.status, "partial")
            strict_attempts = router.store.delivery_attempts(int(strict_route["id"]))
            self.assertEqual(len(strict_attempts), 1)
            self.assertEqual(strict_attempts[0]["status"], "failed")

    def test_prompt_vault_bearer_missing_credentials_and_failure_classification(self) -> None:
        with TemporaryDirectory() as temporary, PromptVaultFake() as fake, patch.dict(os.environ, {"PROMPT_VAULT_BEARER": "bearer-secret"}, clear=False):
            router = self.new_router(Path(temporary))
            self.profile(
                router, "prompt-vault-direct", enabled=True, endpoint=fake.base_url,
                credential_type="bearer", credential_env="PROMPT_VAULT_BEARER", failure_policy="strict",
                retry={"max_attempts": 1, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0},
            )
            created, _route = self.process_prompt(router, "bearer.txt", "#P Bearer header")
            self.assertEqual(created.status, "routed")
            self.assertEqual(fake.state["last_headers"].get("Authorization"), "Bearer bearer-secret")
            self.assertNotIn("bearer-secret", router.config.database_path.read_text(encoding="latin1"))

            scenarios = {
                "validation": "destination_validation",
                "auth": "authentication_failed",
                "rate": "rate_limited",
                "redirect": "redirect_rejected",
                "oversized": "response_too_large",
                "unavailable": "unavailable",
                "conflict": "duplicate_conflict",
            }
            for index, (mode, expected_code) in enumerate(scenarios.items()):
                with self.subTest(mode=mode):
                    fake.state["mode"] = mode
                    result, route = self.process_prompt(router, f"{mode}.txt", f"#P Failure {index}")
                    self.assertEqual(result.status, "partial")
                    attempt = router.store.delivery_attempts(int(route["id"]))[0]
                    self.assertEqual(attempt["response_metadata"].get("reason_code"), expected_code)

            fake.state["mode"] = "timeout"
            self.profile(router, "prompt-vault-direct", connect_timeout_seconds=0.1, total_timeout_seconds=0.1)
            timeout_result, timeout_route = self.process_prompt(router, "timeout.txt", "#P Timeout")
            self.assertEqual(timeout_result.status, "partial")
            self.assertEqual(router.store.delivery_attempts(int(timeout_route["id"]))[0]["response_metadata"].get("reason_code"), "timeout")

            self.profile(router, "prompt-vault-direct", endpoint="http://127.0.0.1:39999/api", connect_timeout_seconds=1.0, total_timeout_seconds=1.0)
            with patch.object(http.client.HTTPConnection, "request", side_effect=ConnectionRefusedError("refused")):
                unavailable_result, unavailable_route = self.process_prompt(router, "refused.txt", "#P Refused")
            self.assertEqual(unavailable_result.status, "partial")
            self.assertEqual(router.store.delivery_attempts(int(unavailable_route["id"]))[0]["response_metadata"].get("reason_code"), "unavailable")

            self.profile(router, "prompt-vault-direct", endpoint=fake.base_url, credential_type="bearer", credential_env="MISSING_TEST_CREDENTIAL", failure_policy="outbox_fallback")
            with patch.dict(os.environ, {}, clear=True):
                missing_result, missing_route = self.process_prompt(router, "missing.txt", "#P Missing credential")
            self.assertEqual(missing_result.status, "routed")
            self.assertEqual(router.store.delivery_attempts(int(missing_route["id"]))[1]["response_metadata"].get("reason_code"), "credential_unavailable")

    def test_planner_handoff_is_atomic_and_direct_is_honestly_blocked(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary); router = self.new_router(root)
            handoff = root / "external-handoff"
            self.profile(router, "planner-buckets-handoff", enabled=True, handoff_dir=str(handoff))
            source = router.config.inbox_dir / "task.txt"; source.write_text("#T Buy a safe bucket", encoding="utf-8")
            result = router.process_path(source)
            self.assertEqual(result.status, "routed")
            aggregate = handoff / "PlannerDataV2.json"
            self.assertTrue(aggregate.is_file())
            validate_planner_data(json.loads(aggregate.read_text(encoding="utf-8")))
            self.assertEqual(len(list((handoff / "deliveries").glob("*.json"))), 1)
            route = router.store.latest_route_for_object(result.object_ids[0]); assert route is not None
            self.assertTrue(str(route["external_ref"]).startswith("planner-handoff:"))
            status = router.planner_show_handoff()
            self.assertEqual(status["contract"], "PlannerDataV2")

            delivery = next((handoff / "deliveries").glob("*.json"))
            aggregate_bytes = aggregate.read_bytes()
            delivery.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(PlannerContractError, "conflicts"):
                router.planner_handoff()
            self.assertEqual(delivery.read_text(encoding="utf-8"), "{}")
            self.assertEqual(aggregate.read_bytes(), aggregate_bytes)

            self.profile(router, "planner-buckets-handoff", delivery_mode="direct", enabled=True, handoff_dir=None, failure_policy="outbox_fallback")
            direct = router.config.inbox_dir / "direct.txt"; direct.write_text("#T Blocked direct", encoding="utf-8")
            direct_result = router.process_path(direct)
            direct_route = router.store.latest_route_for_object(direct_result.object_ids[0]); assert direct_route is not None
            attempts = router.store.delivery_attempts(int(direct_route["id"]))
            self.assertEqual(attempts[0]["actual_delivery_mode"], "outbox")
            self.assertEqual(attempts[0]["fallback_reason"], "blocked_direct")

    def test_schema_v3_migration_rolls_back_and_backup_covers_profiles(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / "v3.db"
            with sqlite3.connect(path) as db:
                for statement in SCHEMA_STATEMENTS:
                    db.execute(statement)
                db.execute("INSERT INTO metadata(key,value) VALUES('schema_version','3')")
            db.close()
            with self.assertRaisesRegex(StoreError, "injected"):
                OperationalStore(path, migration_failure_hook=lambda _db: (_ for _ in ()).throw(StoreError("injected")))
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0], "3")
                self.assertNotIn("destination_delivery_attempts", {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})
            db.close()
            migrated = OperationalStore(path)
            self.assertEqual(migrated.integrity()["schema_version"], 4)
            with sqlite3.connect(path) as db:
                self.assertIn("benchmark_runs", {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})
            db.close()

            router = self.new_router(root / "runtime")
            target = root / "v03.hnr.zip"
            create_backup(router.config, target)
            with zipfile.ZipFile(target) as archive:
                self.assertIn("runtime/destination_profiles.json", archive.namelist())
                self.assertIn("runtime/provider_profiles.json", archive.namelist())
            restored = root / "restored-runtime"
            self.assertTrue(restore_backup(target, restored)["verified"])
            self.assertTrue((restored / "destination_profiles.json").is_file())
            self.assertTrue((restored / "provider_profiles.json").is_file())

    def test_corpus_v2_metrics_migration_and_benchmark_isolation(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary); router = self.new_router(root)
            (root / "task.txt").write_text("#T Buy nails", encoding="utf-8")
            manifest = root / "manifest-v2.json"
            manifest.write_text(json.dumps({
                "schema_version": 2,
                "normalization": {"casefold": True, "collapse_whitespace": True, "strip_punctuation": False},
                "cases": [{
                    "id": "task", "source": "task.txt",
                    "expected": {
                        "normalized_transcription": "#t buy nails", "object_counts": {"task": 1},
                        "source_line_mapping": [{"kind": "task", "line": 0}],
                        "destination": "planner_buckets", "route_key": "Inbox", "review_state": "routed",
                    }, "capture_quality": {"label": "synthetic"}, "excluded": False, "labels": ["synthetic"],
                }],
            }), encoding="utf-8")
            report = evaluate(router, manifest)
            self.assertEqual(report["metrics"]["character_error_rate"], 0.0)
            self.assertEqual(report["metrics"]["word_error_rate"], 0.0)
            self.assertEqual(report["metrics"]["object_kind_f1"], 1.0)
            self.assertNotIn("buy nails", json.dumps(report).lower())
            self.assertEqual(character_error_rate("", ""), 0.0)
            self.assertEqual(character_error_rate("", "actual"), 1.0)
            self.assertEqual(word_error_rate("one", ""), 1.0)
            v2 = migrate_v1_to_v2({"schema_version": 1, "cases": [{"id": "legacy", "source": "task.txt", "expect": {"object_kinds": ["task"], "review": False}}]})
            self.assertEqual(v2["schema_version"], 2)
            malformed = root / "malformed-manifest.json"
            malformed.write_text(json.dumps({"schema_version": 2, "normalization": {}, "cases": [{"id": "bad", "source": "../task.txt", "unexpected": True}]}), encoding="utf-8")
            with self.assertRaises(CorpusError):
                load_manifest(malformed)
            before = router.store.status()
            benchmark = benchmark_corpus(router, manifest, ["plain-text"])
            after = router.store.status()
            self.assertEqual(before["captures"], after["captures"])
            self.assertEqual(before["routes"], after["routes"])
            self.assertEqual(benchmark["providers"][0]["metrics"]["character_error_rate"], 0.0)
            archive = root / "quality-evidence.hnr.zip"
            create_backup(router.config, archive)
            restored = root / "quality-restored"
            restore_backup(archive, restored)
            restored_router = OperationalRouter(OperationalConfig.from_paths(restored, root / "restored-inbox", stable_seconds=0))
            self.assertIsNotNone(restored_router.store.latest_acceptance())
            self.assertTrue(restored_router.store.benchmark_runs())

    def test_external_command_bounds_and_new_http_surfaces(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.txt"; source.write_text("input", encoding="utf-8")
            program = root / "provider.py"
            program.write_text("import json\nprint(json.dumps({'text':'external text','confidence':0.75,'metadata':{'kind':'test'}}))\n", encoding="utf-8")
            config = ExternalCommandConfig.from_dict({
                "id": "external-local", "enabled": True, "executable": sys.executable,
                "arguments": [str(program), "{input}"], "timeout_seconds": 5.0,
                "max_stdout_bytes": 4096, "max_stderr_bytes": 4096, "response_format": "json",
            })
            output = ExternalCommandProvider(config).recognize(source, 1024)
            self.assertEqual(output.text, "external text")

            slow = root / "slow_provider.py"
            slow.write_text("import time\ntime.sleep(1)\n", encoding="utf-8")
            timeout_config = ExternalCommandConfig.from_dict({
                "id": "external-timeout", "enabled": True, "executable": sys.executable,
                "arguments": [str(slow), "{input}"], "timeout_seconds": 0.1,
                "max_stdout_bytes": 4096, "max_stderr_bytes": 4096, "response_format": "json",
            })
            with self.assertRaises(ProviderError) as timeout_error:
                ExternalCommandProvider(timeout_config).recognize(source, 1024)
            self.assertEqual(timeout_error.exception.code, "timeout")

            large = root / "large_provider.py"
            large.write_text("import sys\nsys.stdout.write('x' * 1024)\n", encoding="utf-8")
            large_config = ExternalCommandConfig.from_dict({
                "id": "external-large", "enabled": True, "executable": sys.executable,
                "arguments": [str(large), "{input}"], "timeout_seconds": 5.0,
                "max_stdout_bytes": 128, "max_stderr_bytes": 4096, "response_format": "json",
            })
            with self.assertRaises(ProviderError) as large_error:
                ExternalCommandProvider(large_config).recognize(source, 1024)
            self.assertEqual(large_error.exception.code, "stdout_too_large")

            noisy = root / "noisy_provider.py"
            noisy.write_text("import sys\nsys.stderr.write('x' * 1024)\n", encoding="utf-8")
            noisy_config = ExternalCommandConfig.from_dict({
                "id": "external-noisy", "enabled": True, "executable": sys.executable,
                "arguments": [str(noisy), "{input}"], "timeout_seconds": 5.0,
                "max_stdout_bytes": 4096, "max_stderr_bytes": 128, "response_format": "json",
            })
            with self.assertRaises(ProviderError) as noisy_error:
                ExternalCommandProvider(noisy_config).recognize(source, 1024)
            self.assertEqual(noisy_error.exception.code, "stderr_too_large")

            router = self.new_router(root / "runtime")
            self.assertTrue({"plain-text", "preserved-transcription", "tesseract"}.issubset({item["id"] for item in router.list_providers()}))
            server = OperationalHTTPServer(("127.0.0.1", 0), router)
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            try:
                connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                for path in ("/api/destinations", "/api/providers", "/api/acceptance", "/api/benchmarks"):
                    connection.request("GET", path, headers={"Host": "127.0.0.1"})
                    response = connection.getresponse(); self.assertEqual(response.status, 200); response.read()
                body = json.dumps({"fixture": {"title": "Dry", "content": "No record"}}).encode("utf-8")
                connection.request("POST", "/api/destinations/prompt-vault-direct/dry-run", body=body, headers={"Host": "127.0.0.1", "Content-Type": "application/json"})
                response = connection.getresponse(); self.assertEqual(response.status, 200); response.read()
                connection.request("POST", "/api/destinations/reload", body=b"{}", headers={"Host": "127.0.0.1", "Content-Type": "application/json"})
                response = connection.getresponse(); self.assertEqual(response.status, 200); response.read()
                connection.request("POST", "/api/destinations/planner-buckets-handoff/health", body=b"{}", headers={"Host": "127.0.0.1", "Content-Type": "application/json"})
                response = connection.getresponse(); self.assertEqual(response.status, 200); response.read()
                connection.close()
            finally:
                server.shutdown(); server.server_close(); thread.join()
