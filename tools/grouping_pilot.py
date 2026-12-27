"""Create-only private, evaluation-only report for one saved Folio evidence request.

No original capture is opened, no Folio/HNR runtime state is modified, and
there is no OCR, network, route approval, delivery or automatic truth generation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
# This is a repository-owned script, runnable from any working directory.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from note_router.evidence import ContractError, load_request  # noqa: E402
from note_router.evidence.contract import MAX_JSON_BYTES  # noqa: E402
from note_router.evidence.pilot import (  # noqa: E402
    GroupingPilotError, evaluate_grouping_pilot,
)

MAX_TRUTH_BYTES = 64 * 1024
_PRIVATE_IN_REPO = frozenset({".private-corpus", "private-corpus"})


class PrivatePilotPathError(ValueError):
    """Does not include file path or private content."""


def _no_links(path: Path) -> None:
    # Path.is_junction is supported on current Windows Python, but optional
    # for Python 3.11. Not a malicious-concurrent-process security boundary.
    current = path
    while True:
        if current.is_symlink() or getattr(current, "is_junction", lambda: False)():
            raise PrivatePilotPathError("private path contains a link or junction")
        if current == current.parent:
            break
        current = current.parent


def _input_bytes(path: Path, *, maximum: int) -> bytes:
    if not path.is_absolute():
        raise PrivatePilotPathError("input path must be absolute")
    _no_links(path)
    if not path.is_file() or path.stat().st_size > maximum:
        raise PrivatePilotPathError("private input missing or exceeds bound")
    payload = path.read_bytes()
    if len(payload) > maximum:
        raise PrivatePilotPathError("private input exceeds bound")
    return payload


def _report_path(path: Path) -> Path:
    if not path.is_absolute():
        raise PrivatePilotPathError("report path must be absolute")
    _no_links(path)
    if not path.parent.is_dir() or path.exists():
        raise PrivatePilotPathError("report parent missing or report already exists")
    parent = path.parent.resolve(strict=True)
    repo = REPO_ROOT.resolve(strict=True)
    if parent.is_relative_to(repo):
        parts = parent.relative_to(repo).parts
        if not parts or parts[0] not in _PRIVATE_IN_REPO:
            raise PrivatePilotPathError("report cannot be created in tracked repository content")
    return path


def _truth_json(raw: bytes) -> dict:
    def no_duplicates(pairs: list[tuple[str, object]]) -> dict:
        record: dict = {}
        for key, value in pairs:
            if key in record:
                raise PrivatePilotPathError("duplicate key in private truth JSON")
            record[key] = value
        return record

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates)
    except (UnicodeError, RecursionError, ValueError) as exc:
        raise PrivatePilotPathError("invalid private truth JSON") from exc


def _create_report(path: Path, value: dict) -> None:
    # Proposal IDs and source region IDs are sensitive even without OCR text.
    payload = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                          allow_nan=False) + "\n").encode("utf-8")
    if len(payload) > MAX_JSON_BYTES:
        raise PrivatePilotPathError("report exceeds size bound")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    handle = os.open(path, flags, 0o600)
    try:
        with os.fdopen(handle, "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        # We owned this new file; never unlink/overwrite an existing report.
        try:
            path.unlink()
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Private review-only Folio grouping pilot")
    parser.add_argument("--request", type=Path, required=True, help="Absolute saved Folio processing-request JSON path")
    parser.add_argument("--report", type=Path, required=True, help="Absolute NEW private report JSON path")
    parser.add_argument("--truth", type=Path, help="Optional absolute, independently approved private grouping-truth JSON path")
    args = parser.parse_args(argv)

    try:
        report_path = _report_path(args.report)
        original = _input_bytes(args.request, maximum=MAX_JSON_BYTES)
        request = load_request(original)
        truth = _truth_json(_input_bytes(args.truth, maximum=MAX_TRUTH_BYTES)) if args.truth else None
        result = evaluate_grouping_pilot(request, truth=truth)
        _create_report(report_path, result)
    except (PrivatePilotPathError, GroupingPilotError, ContractError) as error:
        # Every message from these types is a fixed field/rule description,
        # never an input value, filesystem path, note, or source identifier.
        print(f"GROUPING_PILOT=BLOCKED {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, RecursionError):
        # OS and parser errors may carry private paths/content; do not echo.
        print("GROUPING_PILOT=BLOCKED invalid private input or output", file=sys.stderr)
        return 2

    summary = {
        "grouping_pilot": "REPORT_CREATED",
        "measurement": result["scoring"]["status"],
        "proposal_count": result["summary"]["proposal_count"],
        "scored_proposal_count": result["scoring"]["scored_proposal_count"],
        "execution_authorized": False,
        "delivery_authorized": False,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
