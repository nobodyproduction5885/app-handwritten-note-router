"""Destination-adapter protocol with bounded, redacted delivery evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class DestinationDeliveryError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "delivery_failed",
        http_status: int | None = None,
        request_id: str | None = None,
        response_metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.request_id = request_id
        self.response_metadata = response_metadata or {}


@dataclass(frozen=True, slots=True)
class DeliveryResult:
    status: str
    actual_delivery_mode: str
    external_ref: str | None = None
    destination_object_id: str | None = None
    request_id: str | None = None
    http_status: int | None = None
    response_metadata: dict[str, Any] = field(default_factory=dict)
    fallback_reason: str | None = None


class DestinationAdapter(Protocol):
    def health(self) -> dict[str, Any]: ...

    def dry_run(self, route: dict[str, Any]) -> dict[str, Any]: ...

    def deliver(self, route: dict[str, Any], *, aggregate_routes: list[dict[str, Any]] | None = None) -> DeliveryResult: ...
