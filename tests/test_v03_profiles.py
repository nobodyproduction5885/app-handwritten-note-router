from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest

from note_router.operational.destinations import (
    DEFAULT_DESTINATION_PROFILES,
    DestinationProfileError,
    validate_destination_profiles,
)
from note_router.operational.providers import (
    DEFAULT_PROVIDER_PROFILES,
    ProviderError,
    ProviderRegistry,
    validate_provider_profiles,
    write_provider_profiles,
)


class StrictDestinationProfileTests(unittest.TestCase):
    def profile(self, identifier: str) -> dict[str, object]:
        return deepcopy(next(
            item for item in DEFAULT_DESTINATION_PROFILES["profiles"]
            if item["id"] == identifier
        ))

    def validate_one(self, profile: dict[str, object]) -> dict[str, object]:
        return validate_destination_profiles({"schema_version": 1, "profiles": [profile]})

    def test_defaults_and_exact_reviewed_facts_validate(self) -> None:
        normalized = validate_destination_profiles(deepcopy(DEFAULT_DESTINATION_PROFILES))
        self.assertEqual(len(normalized["profiles"]), 6)
        unrouted = self.profile("unrouted-outbox")
        self.assertTrue(unrouted["enabled"])
        self.assertEqual(unrouted["failure_policy"], "strict")
        self.assertEqual(unrouted["contract_version"], "local-outbox-v1")

        planner = self.profile("planner-buckets-outbox")
        for field, replacement in (
            ("contract_version", "PlannerDataV3"),
            ("compatibility", {"repository": "Nobodyworld/app-planner-buckets", "sha": "0" * 40}),
        ):
            with self.subTest(field=field):
                invalid = deepcopy(planner); invalid[field] = replacement
                with self.assertRaises(DestinationProfileError):
                    self.validate_one(invalid)

        prompt = self.profile("prompt-vault-direct")
        prompt["compatibility"] = {"repository": "Nobodyworld/app-prompt-vault", "sha": "f" * 40}
        with self.assertRaises(DestinationProfileError):
            self.validate_one(prompt)

    def test_exact_adapter_mode_and_field_matrix(self) -> None:
        prompt = self.profile("prompt-vault-direct")
        mutations = (
            {"credential_type": "none", "credential_env": None},
            {"handoff_dir": "C:/ignored"},
            {"delivery_mode": "handoff"},
        )
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                invalid = deepcopy(prompt); invalid.update(mutation)
                with self.assertRaises(DestinationProfileError):
                    self.validate_one(invalid)

        outbox = self.profile("planner-buckets-outbox")
        for mutation in (
            {"failure_policy": "outbox_fallback"},
            {"credential_type": "bearer", "credential_env": "PLANNER_TOKEN"},
            {"connect_timeout_seconds": 3.0},
            {"retry": {"max_attempts": 2, "initial_backoff_seconds": 0.0, "max_backoff_seconds": 0.0}},
        ):
            with self.subTest(mutation=mutation):
                invalid = deepcopy(outbox); invalid.update(mutation)
                with self.assertRaises(DestinationProfileError):
                    self.validate_one(invalid)

        handoff = self.profile("planner-buckets-handoff")
        handoff.update(enabled=True, handoff_dir="C:/safe-handoff")
        self.validate_one(handoff)
        handoff["endpoint"] = "http://127.0.0.1:3001/api"
        with self.assertRaises(DestinationProfileError):
            self.validate_one(handoff)

        blocked = self.profile("planner-buckets-handoff")
        blocked.update(delivery_mode="direct", enabled=True, handoff_dir=None)
        self.validate_one(blocked)

    def test_runtime_types_bounds_and_required_fields_are_strict(self) -> None:
        base = self.profile("prompt-vault-direct")
        for field, value in (
            ("id", "Prompt-Direct"),
            ("connect_timeout_seconds", "2.0"),
            ("total_timeout_seconds", float("inf")),
            ("credential_type", "Bearer"),
            ("display_name", " padded "),
            ("handoff_dir", "x" * 1025),
            ("endpoint", "http://127.0.0.1:3001/a b"),
        ):
            with self.subTest(field=field):
                invalid = deepcopy(base); invalid[field] = value
                with self.assertRaises(DestinationProfileError):
                    self.validate_one(invalid)

        missing = deepcopy(base); missing.pop("retry")
        with self.assertRaises(DestinationProfileError):
            self.validate_one(missing)
        incomplete_retry = deepcopy(base); incomplete_retry["retry"].pop("max_backoff_seconds")
        with self.assertRaises(DestinationProfileError):
            self.validate_one(incomplete_retry)


class StrictProviderProfileTests(unittest.TestCase):
    def profile(self, executable_path: str, **updates: object) -> dict[str, object]:
        value: dict[str, object] = {
            "kind": "external_command",
            "id": "local-provider",
            "enabled": False,
            "executable": executable_path,
            "arguments": ["--input", "{input}"],
            "timeout_seconds": 5.0,
            "max_stdout_bytes": 4096,
            "max_stderr_bytes": 4096,
            "response_format": "json",
        }
        value.update(updates)
        return value

    def test_empty_defaults_validate(self) -> None:
        self.assertEqual(validate_provider_profiles(deepcopy(DEFAULT_PROVIDER_PROFILES)), DEFAULT_PROVIDER_PROFILES)

    def test_ids_are_addressable_and_do_not_collide(self) -> None:
        executable = str(Path(os.__file__).resolve())
        for identifier in ("plain-text", "preserved-transcription", "tesseract", "two,providers", "UPPER", "ab"):
            with self.subTest(identifier=identifier):
                with self.assertRaises(ProviderError):
                    validate_provider_profiles({"schema_version": 1, "providers": [self.profile(executable, id=identifier)]})

    def test_absent_executable_is_portable_but_unavailable(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ProviderError):
                validate_provider_profiles({
                    "schema_version": 1,
                    "providers": [self.profile(str(root), enabled=False)],
                })
            missing = (root / "not-installed" / "provider.exe").resolve()
            value = {"schema_version": 1, "providers": [self.profile(str(missing), enabled=False)]}
            normalized = validate_provider_profiles(value)
            path = root / "provider_profiles.json"
            write_provider_profiles(path, value)
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, normalized)
            registry = ProviderRegistry.from_profiles(normalized)
            status = registry.status("local-provider")
            self.assertFalse(status.available)
            self.assertFalse(status.enabled)

            enabled = deepcopy(value); enabled["providers"][0]["enabled"] = True
            enabled_status = ProviderRegistry.from_profiles(validate_provider_profiles(enabled)).status("local-provider")
            self.assertFalse(enabled_status.available)
            self.assertTrue(enabled_status.enabled)

    def test_provider_types_paths_and_placeholder_are_strict(self) -> None:
        executable = str(Path(os.__file__).resolve())
        invalid_values = (
            self.profile(executable, timeout_seconds="5"),
            self.profile(executable, timeout_seconds=float("nan")),
            self.profile("relative/provider.exe"),
            self.profile(executable, arguments=["{input}{input}"]),
            self.profile(executable, arguments=["{other}"]),
            self.profile(executable, arguments=["--label\nprivate", "{input}"]),
            self.profile(executable, executable=f" {executable}"),
            self.profile(r"\\server\share\provider.exe"),
            self.profile(r"\\?\C:\provider.exe"),
            self.profile("//server/share/provider.exe"),
        )
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(ProviderError):
                    validate_provider_profiles({"schema_version": 1, "providers": [value]})

    def test_fingerprint_covers_external_configuration_and_binary_identity(self) -> None:
        with TemporaryDirectory() as temporary:
            executable = Path(temporary) / "provider.exe"
            executable.write_bytes(b"provider-v1")
            first = {"schema_version": 1, "providers": [self.profile(str(executable))]}
            registry = ProviderRegistry.from_profiles(validate_provider_profiles(first))
            initial = registry.fingerprint()

            changed_arguments = deepcopy(first)
            changed_arguments["providers"][0]["arguments"] = ["--mode", "strict", "{input}"]
            self.assertNotEqual(
                initial,
                ProviderRegistry.from_profiles(
                    validate_provider_profiles(changed_arguments)
                ).fingerprint(),
            )

            executable.write_bytes(b"provider-v2")
            self.assertNotEqual(initial, registry.fingerprint())


if __name__ == "__main__":
    unittest.main()
