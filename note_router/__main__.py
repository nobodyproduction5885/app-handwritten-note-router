"""Canonical command-line entry point."""

from .operational.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
