from __future__ import annotations

import subprocess
import sys
import unittest

import note_router
from note_router.__main__ import main as module_main
from note_router.operational.cli import main as operational_main


class CanonicalCliTests(unittest.TestCase):
    def test_module_uses_operational_cli(self) -> None:
        self.assertIs(module_main, operational_main)

    def test_runtime_version_is_030(self) -> None:
        self.assertEqual(note_router.__version__, "0.3.0")

    def test_module_version_output(self) -> None:
        completed = subprocess.run(
            [sys.executable, "-m", "note_router", "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.stdout.strip(), "note-router 0.3.0")
