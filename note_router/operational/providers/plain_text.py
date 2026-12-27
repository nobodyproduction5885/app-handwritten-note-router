from __future__ import annotations

from pathlib import Path

from ..models import OCRResult
from .base import ProviderError, ProviderStatus, read_utf8_verified


class PlainTextProvider:
    id = "plain-text"

    def status(self) -> ProviderStatus:
        return ProviderStatus(self.id, True, "stdlib", (".txt", ".md"))

    def supports(self, source: Path) -> bool:
        return source.suffix.lower() in {".txt", ".md"}

    def recognize(self, source: Path, maximum_bytes: int) -> OCRResult:
        text, digest = read_utf8_verified(source, maximum_bytes)
        text = text.strip()
        if not text:
            raise ProviderError("Text capture contains no routable text", code="empty_text")
        return OCRResult(text, self.id, 1.0, {"provider_id": self.id, "content_sha256": digest})


class PreservedTranscriptionProvider(PlainTextProvider):
    id = "preserved-transcription"

    def status(self) -> ProviderStatus:
        return ProviderStatus(self.id, True, "stdlib", (".txt",))

    def supports(self, source: Path) -> bool:
        return source.suffix.lower() == ".txt"

    def recognize(self, source: Path, maximum_bytes: int) -> OCRResult:
        result = super().recognize(source, maximum_bytes)
        result.engine = self.id
        result.confidence = 0.99
        result.metadata["provider_id"] = self.id
        return result
