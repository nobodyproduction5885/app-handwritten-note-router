"""Explicit destination-adapter registry used by the operational router."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .base import DeliveryResult, DestinationAdapter, DestinationDeliveryError
from .outbox import OutboxAdapter
from .prompt_vault import PromptVaultAdapter
from ..destinations import DestinationProfile


class AdapterRegistry:
    def __init__(
        self,
        *,
        data_dir: Path,
        artifact_for: Callable[[dict[str, Any]], tuple[Path, bytes]],
        write_artifact: Callable[[dict[str, Any]], tuple[Path, str]],
    ) -> None:
        self.data_dir = Path(data_dir)
        self._outbox = OutboxAdapter(artifact_for=artifact_for, write_artifact=write_artifact)

    def for_profile(self, profile: DestinationProfile) -> DestinationAdapter:
        if profile.delivery_mode == "outbox":
            return self._outbox
        if profile.adapter == "planner":
            # Import lazily because planner validation depends on the base adapter contract.
            from ..planner import PlannerHandoffAdapter
            return PlannerHandoffAdapter(profile, self.data_dir)
        if profile.adapter == "prompt_vault":
            return PromptVaultAdapter(profile)
        raise DestinationDeliveryError(f"Unsupported direct destination adapter: {profile.adapter}", code="unsupported_adapter")


__all__ = ["AdapterRegistry", "DeliveryResult", "DestinationAdapter", "DestinationDeliveryError", "OutboxAdapter", "PromptVaultAdapter"]
