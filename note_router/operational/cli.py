from __future__ import annotations

from argparse import ArgumentParser, Namespace
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import sys
import threading
import webbrowser

from . import __version__
from .config import ConfigurationError, OperationalConfig
from .lock import ProcessLock, RuntimeAlreadyActive
from .pipeline import OperationalRouter
from .server import create_server
from .backup import create_backup, verify_backup, restore_backup
from .benchmarking import benchmark_corpus, benchmark_report
from .corpus import (
    evaluate as evaluate_corpus,
    manifest_template,
    migrate_manifest_v1,
)


def _parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="note-router",
        description="Local-first handwritten note ingestion, interpretation, and routing",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--data-dir", default=".data", help="Private runtime-data directory")
    parser.add_argument("--inbox", default="inbox", help="Watched capture directory")
    parser.add_argument("--host", default="127.0.0.1", help="Loopback HTTP host")
    parser.add_argument("--port", type=int, default=8787, help="Loopback HTTP port")
    parser.add_argument("--max-file-bytes", type=int, default=25 * 1024 * 1024)
    parser.add_argument("--max-request-bytes", type=int, default=256 * 1024)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--stable-seconds", type=float, default=2.0)

    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Create private runtime directories and validate rules")

    process = commands.add_parser("process", help="Process one capture immediately")
    process.add_argument("path")
    retry_capture = commands.add_parser("retry-capture", help="Retry recognition from a preserved source")
    retry_capture.add_argument("capture_id")
    retry_capture.add_argument("--transcription", help="UTF-8 transcription to hash-verify and preserve")

    scan = commands.add_parser("scan", help="Process stable files currently in the inbox")
    scan.add_argument("--force", action="store_true", help="Ignore the stable-age delay")

    commands.add_parser("watch", help="Watch the inbox until interrupted")

    serve = commands.add_parser("serve", help="Run only the local review server")
    serve.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")

    run = commands.add_parser("run", help="Run the watcher and local review server")
    run.add_argument("--open", action="store_true", help="Open the dashboard in the default browser")

    commands.add_parser("status", help="Print routing and review counts")
    commands.add_parser("integrity", help="Run SQLite integrity and foreign-key diagnostics")
    commands.add_parser("doctor", help="Inspect runtime and optional OCR availability")
    commands.add_parser("recover", help="Reconcile automatic, interrupted, and inconsistent deliveries")
    planner = commands.add_parser("export-planner", help="Write deterministic PlannerDataV2 export")
    planner.add_argument("path", nargs="?", default=None)
    backup = commands.add_parser("backup", help="Create an unencrypted verified runtime backup")
    backup.add_argument("path")
    verify = commands.add_parser("verify-backup", help="Verify a backup without restoring it")
    verify.add_argument("path")
    restore = commands.add_parser("restore-backup", help="Restore into a new nonexistent directory")
    restore.add_argument("path")
    restore.add_argument("destination")
    corpus_template = commands.add_parser("corpus-template", help="Create a private-corpus manifest template")
    corpus_template.add_argument("path")
    corpus_template.add_argument("--version", type=int, choices=(1, 2), default=2)
    corpus = commands.add_parser("evaluate-corpus", help="Run a private handwriting corpus")
    corpus.add_argument("manifest")
    corpus.add_argument("--private-report", default=None, help="Sensitive report beneath an ignored private-corpus path")
    corpus_migrate = commands.add_parser("corpus-migrate-v1", help="Migrate a strict corpus v1 manifest to v2")
    corpus_migrate.add_argument("source")
    corpus_migrate.add_argument("destination")

    destinations = commands.add_parser("destinations", help="Inspect and safely exercise destination profiles")
    destination_commands = destinations.add_subparsers(dest="destination_command", required=True)
    destination_commands.add_parser("list", help="List sanitized destination profiles")
    destination_commands.add_parser("validate", help="Validate strict destination profile configuration")
    destination_commands.add_parser("reload", help="Reload profile configuration after complete validation")
    destination_health = destination_commands.add_parser("health", help="Record a safe profile health observation")
    destination_health.add_argument("profile", nargs="?", default=None)
    destination_dry_run = destination_commands.add_parser("dry-run", help="Validate mapping and endpoint safety without creating a destination record")
    destination_dry_run.add_argument("profile")
    destination_dry_run.add_argument("object_or_fixture", nargs="?", default=None)

    planner_commands = commands.add_parser("planner", help="Planner Buckets handoff operations")
    planner_subcommands = planner_commands.add_subparsers(dest="planner_command", required=True)
    planner_handoff = planner_subcommands.add_parser("handoff", help="Write validated PlannerDataV2 handoff bundles")
    planner_handoff.add_argument("--profile", default=None)
    planner_show = planner_subcommands.add_parser("show-handoff", help="Show safe Planner handoff status")
    planner_show.add_argument("--profile", default=None)
    planner_open = planner_subcommands.add_parser("open-handoff", help="Open a validated Planner handoff directory")
    planner_open.add_argument("--profile", default=None)

    providers = commands.add_parser("providers", help="Inspect local OCR providers")
    provider_commands = providers.add_subparsers(dest="provider_command", required=True)
    provider_commands.add_parser("list", help="List provider availability and safe diagnostics")
    provider_commands.add_parser("doctor", help="Run provider availability diagnostics")
    benchmark = commands.add_parser("benchmark-corpus", help="Benchmark providers without mutating operational captures or routes")
    benchmark.add_argument("manifest")
    benchmark.add_argument("--providers", required=True, help="Comma-separated provider IDs")
    benchmark_result = commands.add_parser("benchmark-report", help="Print a redacted persisted benchmark report")
    benchmark_result.add_argument("run_id")
    return parser


def _config(args: Namespace) -> OperationalConfig:
    return OperationalConfig.from_paths(
        args.data_dir,
        args.inbox,
        host=args.host,
        port=args.port,
        max_file_bytes=args.max_file_bytes,
        max_request_bytes=args.max_request_bytes,
        poll_seconds=args.poll_seconds,
        stable_seconds=args.stable_seconds,
    )


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def _serve(router: OperationalRouter, *, open_browser: bool) -> None:
    server = create_server(router)
    url = f"http://{router.config.host}:{server.server_port}"
    print(f"Review workspace: {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        server.server_close()


def _run(router: OperationalRouter, *, open_browser: bool) -> None:
    stop = threading.Event()
    watcher = threading.Thread(
        target=router.watch_forever,
        args=(stop,),
        name="note-router-watcher",
        daemon=True,
    )
    watcher.start()
    try:
        _serve(router, open_browser=open_browser)
    finally:
        stop.set()
        watcher.join(timeout=max(2.0, router.config.poll_seconds * 2))


def _doctor(router: OperationalRouter) -> dict[str, object]:
    return {
        "version": __version__,
        "python": sys.version,
        "executable": sys.executable,
        "platform": sys.platform,
        "data_dir": "configured",
        "inbox_dir": "configured",
        "tesseract": Path(shutil.which("tesseract")).name if shutil.which("tesseract") else None,
        "integrity": router.store.integrity(),
        "delivery_inconsistencies": router.delivery_inconsistencies(),
        "rules_valid": True,
        "destinations": router.list_destinations(),
        "providers": router.list_providers(),
    }


def _destination_dry_run(router: OperationalRouter, profile_id: str, object_or_fixture: str | None) -> dict[str, object]:
    if object_or_fixture is None:
        return router.destination_dry_run_fixture(profile_id)
    path = Path(object_or_fixture)
    if path.is_file():
        try:
            fixture = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ConfigurationError("dry-run fixture must be valid UTF-8 JSON") from exc
        if not isinstance(fixture, dict):
            raise ConfigurationError("dry-run fixture must be a JSON object")
        return router.destination_dry_run_fixture(profile_id, fixture)
    obj = router.store.get_object(object_or_fixture)
    if obj is None:
        raise KeyError(object_or_fixture)
    route = router.store.latest_route_for_object(obj["id"])
    if route is None:
        raise ConfigurationError("Object has no active route")
    detailed = router.store.get_route(int(route["id"]))
    assert detailed is not None
    return router.destination_dry_run(profile_id, detailed)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "verify-backup":
            _print(verify_backup(Path(args.path)))
            return 0
        if args.command == "restore-backup":
            _print(restore_backup(Path(args.path), Path(args.destination)))
            return 0
        if args.command == "corpus-template":
            _print({"path": str(manifest_template(Path(args.path), version=args.version)), "schema_version": args.version})
            return 0
        if args.command == "corpus-migrate-v1":
            _print({"path": str(migrate_manifest_v1(Path(args.source), Path(args.destination))), "schema_version": 2})
            return 0
        config = _config(args)
        if args.command == "backup":
            if not config.data_dir.exists() or not config.database_path.exists():
                raise ConfigurationError("Active runtime does not exist")
            config.ensure()
            with ProcessLock(config.lock_path):
                _print(create_backup(config, Path(args.path), lock_acquired=True))
            return 0
        config.ensure()
        router = OperationalRouter(config)

        if args.command == "init":
            _print(
                {
                    "initialized": True,
                    "data_dir": str(config.data_dir),
                    "inbox_dir": str(config.inbox_dir),
                    "schema_version": router.store.integrity()["schema_version"],
                }
            )
            return 0
        if args.command == "status":
            _print(router.status())
            return 0
        if args.command == "integrity":
            integrity = router.store.integrity()
            _print(integrity)
            return 0 if integrity["ok"] else 2
        if args.command == "doctor":
            _print(_doctor(router))
            return 0
        if args.command == "destinations":
            if args.destination_command == "list":
                _print(router.list_destinations())
                return 0
            if args.destination_command == "validate":
                # Loading has already performed exact JSON validation; expose only safe facts.
                _print({"valid": True, "schema_version": 1, "profile_count": len(router.destination_profiles.profiles)})
                return 0
            with ProcessLock(config.lock_path):
                if args.destination_command == "reload":
                    _print({"profiles": router.reload_destinations()})
                elif args.destination_command == "health":
                    profiles = [args.profile] if args.profile else [item.id for item in router.destination_profiles.profiles]
                    _print([router.destination_health(profile) for profile in profiles])
                elif args.destination_command == "dry-run":
                    _print(_destination_dry_run(router, args.profile, args.object_or_fixture))
                else:
                    raise AssertionError(f"Unhandled destination command: {args.destination_command}")
            return 0
        if args.command == "planner":
            with ProcessLock(config.lock_path):
                if args.planner_command == "handoff":
                    _print(router.planner_handoff(args.profile))
                elif args.planner_command == "show-handoff":
                    _print(router.planner_show_handoff(args.profile))
                elif args.planner_command == "open-handoff":
                    _print(router.planner_open_handoff(args.profile))
                else:
                    raise AssertionError(f"Unhandled Planner command: {args.planner_command}")
            return 0
        if args.command == "providers":
            if args.provider_command == "list":
                _print(router.list_providers())
            elif args.provider_command == "doctor":
                _print({"providers": router.list_providers(), "configuration_fingerprint": router.providers.fingerprint()})
            else:
                raise AssertionError(f"Unhandled provider command: {args.provider_command}")
            return 0
        if args.command == "benchmark-report":
            _print(benchmark_report(router, args.run_id))
            return 0
        if args.command == "benchmark-corpus":
            providers = [item.strip() for item in args.providers.split(",") if item.strip()]
            with ProcessLock(config.lock_path):
                _print(benchmark_corpus(router, Path(args.manifest), providers))
            return 0
        if args.command == "export-planner":
            with ProcessLock(config.lock_path):
                path = router.export_planner(Path(args.path).resolve() if args.path else None)
            _print({"path": str(path)})
            return 0
        if args.command == "evaluate-corpus":
            with ProcessLock(config.lock_path):
                result = evaluate_corpus(
                    router, Path(args.manifest),
                    private_diagnostic_path=Path(args.private_report) if args.private_report else None,
                )
            _print(result)
            return 0

        with ProcessLock(config.lock_path):
            if args.command == "process":
                _print(asdict(router.process_path(Path(args.path))))
            elif args.command == "retry-capture":
                _print(asdict(router.retry_capture(args.capture_id, args.transcription)))
            elif args.command == "scan":
                _print([asdict(item) for item in router.scan_once(force=args.force)])
            elif args.command == "watch":
                print(f"Watching {config.inbox_dir}. Press Ctrl+C to stop.")
                router.watch_forever()
            elif args.command == "serve":
                _serve(router, open_browser=args.open)
            elif args.command == "run":
                _run(router, open_browser=args.open)
            elif args.command == "recover":
                _print(router.recover_routes())
            else:
                raise AssertionError(f"Unhandled command: {args.command}")
        return 0
    except KeyboardInterrupt:
        print("Stopped.")
        return 130
    except (ConfigurationError, RuntimeAlreadyActive, KeyError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
