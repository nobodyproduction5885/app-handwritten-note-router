from __future__ import annotations

from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
import io
import json
import os
import stat
import subprocess
import sys
import unittest

from note_router.operational.providers import ProviderError, TesseractProvider


_REPO = Path(__file__).resolve().parents[1]
_SAMPLE = _REPO / "samples" / "ocr_sample.png"
_TSV = (
    b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    b"5\t1\t1\t1\t1\t1\t10\t20\t30\t40\t92.5\tsynthetic\n"
)
_MODULE = "note_router.operational.providers.tesseract"


class TesseractInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = TesseractProvider(timeout_seconds=7.0)
        self.executable = Path(sys.executable).resolve()
        for name, value in (
            ("_executable", str(self.executable)),
            ("_version", "synthetic-version"),
            ("_run_bounded", (0, _TSV, b"")),
        ):
            patcher = patch.object(self.provider, name, return_value=value)
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            if name == "_run_bounded":
                self.run_bounded = mocked

    def assert_sample_command(self) -> None:
        self.run_bounded.assert_called_once_with(
            [str(self.executable), str(_SAMPLE), "stdout", "--psm", "6", "tsv"],
            timeout=7.0, max_stdout=16 * 1024 * 1024, max_stderr=64 * 1024,
        )

    def assert_rejected(self, source: Path, code: str, maximum: int = 25 * 1024 * 1024) -> None:
        with self.assertRaises(ProviderError) as caught:
            self.provider.recognize(source, maximum)
        self.assertEqual(caught.exception.code, code)
        self.run_bounded.assert_not_called()

    def test_relative_committed_input_is_absolute_at_subprocess_boundary(self) -> None:
        with chdir(_REPO):
            result = self.provider.recognize(Path("samples/ocr_sample.png"), 25 * 1024 * 1024)
        self.assert_sample_command()
        self.assertEqual(result.text, "synthetic")
        self.assertEqual(result.engine, "tesseract")
        self.assertEqual(result.confidence, 0.925)

    def test_absolute_committed_input_works_from_other_directory_at_size_limit(self) -> None:
        with TemporaryDirectory() as temporary, chdir(temporary):
            result = self.provider.recognize(_SAMPLE, _SAMPLE.stat().st_size)
        self.assert_sample_command()
        self.assertEqual(result.text, "synthetic")

    def test_symlink_input_is_rejected_before_path_conversion(self) -> None:
        source = Path("samples/ocr_sample.png")
        with chdir(_REPO), patch.object(
            Path, "is_symlink", autospec=True, side_effect=lambda path: path == source,
        ):
            self.assert_rejected(source, "unsafe_input")

    def test_reparse_input_is_rejected_before_path_conversion(self) -> None:
        source = Path("samples/ocr_sample.png")
        original_lstat = Path.lstat

        def lstat(path: Path):
            if path == source:
                return SimpleNamespace(
                    st_mode=stat.S_IFREG | 0o600,
                    st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                )
            return original_lstat(path)

        with chdir(_REPO), patch.object(Path, "lstat", autospec=True, side_effect=lstat):
            self.assert_rejected(source, "unsafe_input")

    def test_missing_input_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary, chdir(temporary):
            self.assert_rejected(Path("missing.png"), "unsafe_input")

    def test_directory_input_is_rejected(self) -> None:
        with TemporaryDirectory() as temporary:
            self.assert_rejected(Path(temporary), "unsafe_input")

    def test_oversized_input_is_rejected(self) -> None:
        with chdir(_REPO):
            self.assert_rejected(
                Path("samples/ocr_sample.png"), "input_too_large", _SAMPLE.stat().st_size - 1,
            )

    def test_nonzero_exit_keeps_provider_error_semantics(self) -> None:
        self.run_bounded.return_value = (1, b"", b"synthetic child diagnostic")
        with self.assertRaises(ProviderError) as caught:
            self.provider.recognize(_SAMPLE, 25 * 1024 * 1024)
        self.assertEqual(caught.exception.code, "nonzero_exit")
        self.assertEqual(str(caught.exception), "Tesseract failed with exit code 1")


class TesseractProcessTests(unittest.TestCase):
    def command(self, program: str) -> list[str]:
        return [str(Path(sys.executable).resolve()), "-c", program]

    def test_no_shell_restricted_environment_and_executable_directory(self) -> None:
        command = self.command(
            "import json, os, sys; "
            "print(json.dumps({'cwd': os.getcwd(), 'stdin': sys.stdin.read(), "
            "'leaked': [key for key in ('PROMPT_VAULT_API_KEY', 'HTTP_PROXY') if key in os.environ]}))"
        )
        with patch.dict(os.environ, {
            "PROMPT_VAULT_API_KEY": "synthetic-secret",
            "HTTP_PROXY": "http://synthetic.invalid",
        }), patch(f"{_MODULE}.subprocess.Popen", wraps=subprocess.Popen) as launch:
            code, stdout, stderr = TesseractProvider()._run_bounded(
                command, timeout=5.0, max_stdout=4096, max_stderr=4096,
            )
        self.assertEqual(code, 0)
        self.assertEqual(stderr, b"")
        observed = json.loads(stdout)
        self.assertEqual(Path(observed["cwd"]), Path(command[0]).parent)
        self.assertEqual(observed["stdin"], "")
        self.assertEqual(observed["leaked"], [])
        options = launch.call_args.kwargs
        self.assertIs(options["shell"], False)
        self.assertEqual(options["stdin"], subprocess.DEVNULL)
        self.assertEqual(options["cwd"], str(Path(command[0]).parent))
        self.assertLessEqual(
            set(options["env"]),
            {"LANG", "LC_ALL", "SYSTEMROOT", "WINDIR", "COMSPEC", "TESSDATA_PREFIX"},
        )

    def assert_child_failure(self, program: str, code: str, timeout: float = 5.0) -> None:
        processes = []
        popen = subprocess.Popen

        def launch(*args, **kwargs):
            process = popen(*args, **kwargs)
            processes.append(process)
            return process

        with patch(f"{_MODULE}.subprocess.Popen", side_effect=launch):
            with self.assertRaises(ProviderError) as caught:
                TesseractProvider()._run_bounded(
                    self.command(program), timeout=timeout, max_stdout=128, max_stderr=128,
                )
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(len(processes), 1)
        self.assertIsNotNone(processes[0].poll())
        self.assertTrue(processes[0].stdout.closed)
        self.assertTrue(processes[0].stderr.closed)

    def test_stdout_overflow_terminates_child(self) -> None:
        self.assert_child_failure(
            "import sys, time; sys.stdout.write('x' * 8192); sys.stdout.flush(); time.sleep(10)",
            "stdout_too_large",
        )

    def test_stderr_overflow_terminates_child(self) -> None:
        self.assert_child_failure(
            "import sys, time; sys.stderr.write('x' * 8192); sys.stderr.flush(); time.sleep(10)",
            "stderr_too_large",
        )

    def test_timeout_terminates_child(self) -> None:
        self.assert_child_failure("import time; time.sleep(10)", "timeout", timeout=0.1)

    def test_termination_failure_keeps_provider_error_semantics(self) -> None:
        command = self.command("pass")
        process = Mock(stdout=io.BytesIO(), stderr=io.BytesIO())
        process.poll.return_value = 0
        process.wait.side_effect = [subprocess.TimeoutExpired(command, 2.0), -1]
        with patch(f"{_MODULE}.subprocess.Popen", return_value=process):
            with self.assertRaises(ProviderError) as caught:
                TesseractProvider()._run_bounded(
                    command, timeout=5.0, max_stdout=128, max_stderr=128,
                )
        self.assertEqual(caught.exception.code, "termination_failed")
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()
