from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class OCRResult:
    text: str
    engine: str
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class NoteObject:
    id: str
    capture_id: str
    kind: str
    title: str
    content: str
    confidence: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RouteDecision:
    destination: str
    route_key: str
    confidence: float
    reason: str
    auto_route: bool


@dataclass(slots=True)
class ProcessingResult:
    capture_id: str
    status: str
    duplicate: bool = False
    object_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
