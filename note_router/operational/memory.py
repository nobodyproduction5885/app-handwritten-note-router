from __future__ import annotations

import re
from .models import NoteObject, RouteDecision

_STOP = {"a","an","and","are","as","at","be","by","for","from","in","is","it","of","on","or","the","this","to","with"}


def _tokens(value: str) -> set[str]:
    return {item for item in re.findall(r"[a-z0-9][a-z0-9_-]+", value.lower())
            if len(item) > 1 and item not in _STOP}


def suggest(obj: NoteObject, examples: list[dict], auto_threshold: float) -> RouteDecision | None:
    source = _tokens(f"{obj.title} {obj.content}")
    ranked = []
    for example in examples:
        other = _tokens(f"{example['title']} {example['content']}")
        semantic = len(source & other) / len(source | other) if source and other else 0.0
        same_kind = example["kind"] == obj.kind
        score = min(1.0, semantic + (0.12 if same_kind else 0.0))
        ranked.append((semantic, same_kind, int(example["correction_id"]), score, example))
    if not ranked:
        return None
    _, _, _, similarity, example = max(
        ranked,
        key=lambda item: (
            item[0], item[1], item[2],
            str(item[4]["corrected_destination"]), str(item[4]["corrected_route_key"]),
        ),
    )
    if similarity < 0.40:
        return None
    confidence = min(0.98, 0.76 + max(0.0, similarity - 0.40) * 0.63)
    return RouteDecision(example["corrected_destination"], example["corrected_route_key"],
                         confidence,
                         f"correction memory example={example['correction_id']} similarity={similarity:.2f}",
                         confidence >= auto_threshold)
