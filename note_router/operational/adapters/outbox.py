from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import hashlib

from .base import DeliveryResult, DestinationDeliveryError


class OutboxAdapter:
    """Adapter wrapper around the existing atomic, conflict-aware local artifact writer."""

    def __init__(
        self,
        *,
        artifact_for: Callable[[dict[str, Any]], tuple[Path, bytes]],
        write_artifact: Callable[[dict[str, Any]], tuple[Path, str]],
    ) -> None:
        self._artifact_for = artifact_for
        self._write_artifact = write_artifact

    def health(self) -> dict[str, Any]:
        return {"status": "ready", "detail": "Atomic local outbox is available"}

    def dry_run(self, route: dict[str, Any]) -> dict[str, Any]:
        path, data = self._artifact_for(route)
        return {
            "ok": True,
            "actual_delivery_mode": "outbox",
            "artifact": path.name,
            "artifact_sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }

    def deliver(self, route: dict[str, Any], *, aggregate_routes: list[dict[str, Any]] | None = None) -> DeliveryResult:
        try:
            path, digest = self._write_artifact(route)
        except OSError as exc:
            raise DestinationDeliveryError(
                "Local outbox delivery failed without overwriting existing evidence",
                code="outbox_conflict",
            ) from exc
        return DeliveryResult("delivered", "outbox", external_ref=str(path), response_metadata={"artifact": path.name, "artifact_sha256": digest})
