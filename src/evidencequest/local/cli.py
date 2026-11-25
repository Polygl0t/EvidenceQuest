"""`evidencequest-local`: serve, download, verify and build local snapshots.

    evidencequest-local serve    --data PATH [--port 8765] [--host 127.0.0.1]
    evidencequest-local download [--repo-id ORG/DATASET] [--revision REV] [--dest PATH]
    evidencequest-local verify   --data PATH [--eval data/eval.jsonl] [--tasks]
    evidencequest-local build    --eval data/eval.jsonl --out PATH   (author-side, network)
    evidencequest-local inventory [--eval data/eval.jsonl]

`serve` resolves its data as: explicit `--data`, then `./local_snapshot/`, then a download
from the Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

from . import schema

log = logging.getLogger("evidencequest.local")


def _builder_script() -> Path | None:
    """`tools/build_local_snapshot.py` of a source checkout (not shipped in the wheel)."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "tools" / "build_local_snapshot.py"
        if candidate.exists():
            return candidate
    candidate = Path.cwd() / "tools" / "build_local_snapshot.py"
    return candidate if candidate.exists() else None


def cmd_serve(args) -> int:
    schema.require_local_extra("fastapi", "uvicorn", "pyarrow")
    import uvicorn

    from .runtime import resolve_data_dir
    from .server import create_app

    data_dir = resolve_data_dir(args.data)
    app = create_app(data_dir)
    summary = app.state.services.health()
    log.info(
        "Serving snapshot %s (date %s, sha256 %s) on http://%s:%d",
        data_dir,
        summary.get("snapshot_date"),
        str(summary.get("snapshot_sha256"))[:16],
        args.host,
        args.port,
    )
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("Binding to %s exposes the server beyond this machine.", args.host)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, access_log=False)
    return 0


def cmd_download(args) -> int:
    from .runtime import download_snapshot

    dest = download_snapshot(
        repo_id=args.repo_id, revision=args.revision, dest=args.dest, subfolder=args.subfolder
    )
    print(f"Snapshot downloaded to {dest} (checksums OK).")
    return 0


def cmd_verify(args) -> int:
    schema.require_local_extra("pyarrow")
    from .verify import report_markdown, verify_snapshot, verify_tasks

    files = verify_snapshot(args.data)
    for warning in files["warnings"]:
        print(f"warning: {warning}")
    if files["problems"]:
        for problem in files["problems"]:
            print(f"problem: {problem}")
        print("Snapshot files: FAILED")
        return 1
    print(f"Snapshot files: OK (date {files['snapshot_date']}, rows {files['rows_per_service']})")
    if not args.tasks:
        return 0
    schema.require_local_extra("fastapi", "uvicorn", "pyarrow")
    report = verify_tasks(args.data, args.eval, limit=args.limit)
    text = report_markdown(report)
    print(text)
    if args.report:
        Path(args.report).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        Path(args.report).with_suffix(".md").write_text(text, encoding="utf-8")
    return 0 if report["tasks_ok"] == report["tasks_total"] else 2


def cmd_build(args, extra: list[str]) -> int:
    script = _builder_script()
    if script is None:
        print(
            "The builder (tools/build_local_snapshot.py) is part of the source repository, "
            "not the installed package. Run it from a checkout of EvidenceQuest.",
            file=sys.stderr,
        )
        return 1
    command = [sys.executable, str(script), "build", "--eval", args.eval, "--out", args.out, *extra]
    return subprocess.call(command)


def cmd_inventory(args) -> int:
    from .inventory import inventory_report, load_tasks

    report = inventory_report(load_tasks(args.eval))
    if not args.full:
        report = {k: v for k, v in report.items() if k != "requests"}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evidencequest-local",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the mock API server over a snapshot.")
    serve.add_argument("--data", default=None, help="Snapshot directory.")
    serve.add_argument("--host", default=schema.DEFAULT_LOCAL_HOST)
    serve.add_argument("--port", type=int, default=schema.DEFAULT_LOCAL_PORT)
    serve.add_argument("--log-level", default="warning")

    download = sub.add_parser("download", help="Download the published snapshot.")
    download.add_argument("--repo-id", default=schema.HUB_REPO_ID)
    download.add_argument("--revision", default=schema.HUB_REVISION)
    download.add_argument("--subfolder", default=schema.HUB_SUBFOLDER)
    download.add_argument("--dest", default=schema.DEFAULT_DATA_DIR)

    verify = sub.add_parser("verify", help="Check checksums, schema and task derivation.")
    verify.add_argument("--data", required=True)
    verify.add_argument("--eval", default="data/eval.jsonl")
    verify.add_argument(
        "--tasks",
        action="store_true",
        help="Also replay every task source through the tools (no network).",
    )
    verify.add_argument("--limit", type=int, default=None)
    verify.add_argument("--report", default=None, help="Write the report as JSON (+ .md).")

    build = sub.add_parser(
        "build",
        help="Build a snapshot (author-side, needs network). "
        "Extra options are passed to the builder.",
    )
    build.add_argument("--eval", default="data/eval.jsonl")
    build.add_argument("--out", default=schema.DEFAULT_DATA_DIR)

    inventory = sub.add_parser("inventory", help="Requests the snapshot must serve.")
    inventory.add_argument("--eval", default="data/eval.jsonl")
    inventory.add_argument("--full", action="store_true", help="Include every request.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "build":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        if args.command == "serve":
            return cmd_serve(args)
        if args.command == "download":
            return cmd_download(args)
        if args.command == "verify":
            return cmd_verify(args)
        if args.command == "build":
            return cmd_build(args, extra)
        return cmd_inventory(args)
    except schema.LocalExtraMissingError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
