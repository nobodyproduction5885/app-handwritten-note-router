from __future__ import annotations

from pathlib import Path
from typing import Any
import os
import shutil
import subprocess
import time

from ..models import OCRResult
from .base import ProviderError, ProviderStatus, safe_metadata, unsafe_path
from .external_command import _BoundedReader


_MAX_TSV_BYTES = 16 * 1024 * 1024
_MAX_STDERR_BYTES = 64 * 1024


class TesseractProvider:
    id = "tesseract"

    def __init__(self, *, timeout_seconds: float = 90.0) -> None:
        self.timeout_seconds = max(1.0, min(float(timeout_seconds), 120.0))

    def _executable(self) -> str | None:
        return shutil.which("tesseract")

    @staticmethod
    def _environment() -> dict[str, str]:
        environment = {"LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
        for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TESSDATA_PREFIX"):
            value = os.environ.get(key)
            if value:
                environment[key] = value
        return environment

    def _run_bounded(
        self,
        command: list[str],
        *,
        timeout: float,
        max_stdout: int,
        max_stderr: int,
    ) -> tuple[int, bytes, bytes]:
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, shell=False, env=self._environment(),
                cwd=str(Path(command[0]).parent),
            )
        except OSError as exc:
            raise ProviderError("Tesseract could not be started", code="start_failed") from exc
        assert process.stdout is not None and process.stderr is not None
        stdout = _BoundedReader(process.stdout, max_stdout)
        stderr = _BoundedReader(process.stderr, max_stderr)
        stdout.start(); stderr.start()
        started = time.perf_counter()
        timed_out = False
        try:
            while process.poll() is None:
                if stdout.overflow or stderr.overflow:
                    process.kill()
                    break
                if time.perf_counter() - started > timeout:
                    timed_out = True
                    process.kill()
                    break
                time.sleep(0.01)
            return_code = process.wait(timeout=2.0)
        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait(timeout=2.0)
            raise ProviderError("Tesseract could not be terminated safely", code="termination_failed") from exc
        finally:
            stdout.join(timeout=2.0); stderr.join(timeout=2.0)
        if stdout.is_alive() or stderr.is_alive():
            raise ProviderError("Tesseract output readers did not terminate", code="termination_failed")
        if timed_out:
            raise ProviderError("Tesseract recognition timed out", code="timeout")
        if stdout.overflow:
            raise ProviderError("Tesseract stdout exceeded its limit", code="stdout_too_large")
        if stderr.overflow:
            raise ProviderError("Tesseract stderr exceeded its limit", code="stderr_too_large")
        return return_code, bytes(stdout.data), bytes(stderr.data)

    def _version(self, executable: str) -> str | None:
        try:
            return_code, stdout, stderr = self._run_bounded(
                [executable, "--version"], timeout=5.0,
                max_stdout=64 * 1024, max_stderr=64 * 1024,
            )
        except ProviderError:
            return None
        if return_code != 0:
            return None
        try:
            first = (stdout or stderr).decode("utf-8", errors="strict").splitlines()
        except UnicodeDecodeError:
            return None
        return first[0].strip()[:160] if first else None

    def status(self) -> ProviderStatus:
        executable = self._executable()
        if not executable:
            return ProviderStatus(self.id, False, None, (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"), diagnostics={"reason": "not_on_path"})
        executable_path = Path(executable).resolve()
        if not executable_path.is_file() or unsafe_path(executable_path):
            return ProviderStatus(self.id, False, None, (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"), diagnostics={"reason": "unsafe_executable"})
        return ProviderStatus(
            self.id, True, self._version(str(executable_path)),
            (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"),
            diagnostics={"executable": Path(executable).name, "command_mode": "tsv"},
        )

    def supports(self, source: Path) -> bool:
        return source.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

    def recognize(self, source: Path, maximum_bytes: int) -> OCRResult:
        executable = self._executable()
        if not executable:
            raise ProviderError("Tesseract is not installed or is not on PATH", code="unavailable")
        executable_path = Path(executable).resolve()
        if not executable_path.is_file() or unsafe_path(executable_path):
            raise ProviderError("Tesseract executable is unsafe", code="unavailable")
        if unsafe_path(source) or not source.is_file():
            raise ProviderError("Tesseract input is not a safe regular file", code="unsafe_input")
        if source.stat().st_size > maximum_bytes:
            raise ProviderError(f"Image capture exceeds the {maximum_bytes}-byte limit", code="input_too_large")
        started = time.perf_counter()
        command = [str(executable_path), str(source.absolute()), "stdout", "--psm", "6", "tsv"]
        return_code, stdout, stderr = self._run_bounded(
            command, timeout=self.timeout_seconds,
            max_stdout=_MAX_TSV_BYTES, max_stderr=_MAX_STDERR_BYTES,
        )
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
        if return_code != 0:
            raise ProviderError(f"Tesseract failed with exit code {return_code}", code="nonzero_exit")
        try:
            lines = stdout.decode("utf-8", errors="strict").splitlines()
        except UnicodeDecodeError as exc:
            raise ProviderError("Tesseract output was not strict UTF-8", code="invalid_output") from exc
        if not lines:
            raise ProviderError("Tesseract produced no TSV output", code="empty_output")
        words: list[dict[str, Any]] = []
        text_by_line: dict[tuple[int, int, int, int], list[str]] = {}
        confidences: list[float] = []
        skipped_rows = 0
        for row in lines[1:]:
            columns = row.split("\t", 11)
            if len(columns) != 12:
                skipped_rows += 1
                continue
            level, page, block, paragraph, line, word, left, top, width, height, confidence, text = columns
            text = text.strip()
            if not text:
                continue
            try:
                numeric_confidence = float(confidence)
                normalized_confidence = max(0.0, min(numeric_confidence / 100.0, 1.0))
                key = (int(page), int(block), int(paragraph), int(line))
                record = {
                    "text": text,
                    "confidence": normalized_confidence,
                    "bbox": [int(left), int(top), int(width), int(height)],
                    "line": list(key),
                    "word": int(word),
                    "level": int(level),
                }
            except ValueError:
                skipped_rows += 1
                continue
            text_by_line.setdefault(key, []).append(text)
            words.append(record)
            if numeric_confidence >= 0:
                confidences.append(normalized_confidence)
        rendered = "\n".join(" ".join(text_by_line[key]) for key in sorted(text_by_line)).strip()
        if not rendered:
            raise ProviderError("Tesseract did not recognize routable text", code="empty_text")
        average = sum(confidences) / len(confidences) if confidences else 0.60
        return OCRResult(
            rendered,
            self.id,
            average,
            safe_metadata({
                "provider_id": self.id,
                "executable": executable_path.name,
                "version": self._version(str(executable_path)),
                "command_mode": "tsv",
                "duration_ms": duration_ms,
                "exit_status": return_code,
                "stderr_present": bool(stderr),
                "skipped_tsv_rows": skipped_rows,
                "words": words,
            }, maximum_bytes=128 * 1024, maximum_string=512),
        )
