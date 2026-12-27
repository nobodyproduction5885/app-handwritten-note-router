#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=. python -m unittest discover -s tests -p 'test_*.py' -v
python -m compileall -q note_router tests
