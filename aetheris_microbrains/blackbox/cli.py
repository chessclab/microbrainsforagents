"""Command line entry point: ``bb``."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

from .log import ChainError, EventLog
from .store import Index


def _cmd_verify(args: argparse.Namespace) -> int:
    target: Path = args.log
    log_path = target / "events.jsonl" if target.is_dir() else target
    run_dir = target if target.is_dir() else target.parent
    log = EventLog(log_path)
    try:
        count = log.verify()
        if args.key_file is not None:
            from .signing import load_key, verify_epochs

            epochs = verify_epochs(run_dir, load_key(args.key_file))
            print(f"OK: {count} events, chain intact, {epochs} epoch(s) verified")
            return 0
    except (ChainError, OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        return 1
    print(f"OK: {count} events, chain intact")
    return 0


def _cmd_keygen(args: argparse.Namespace) -> int:
    from .signing import generate_key

    generate_key(args.key_file)
    print(f"wrote signing key to {args.key_file}")
    return 0


def _cmd_sign(args: argparse.Namespace) -> int:
    from .signing import load_key, sign_epoch

    try:
        anchor = sign_epoch(args.run_dir, load_key(args.key_file), key_id=args.key_id)
    except (ChainError, OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        return 1
    print(json.dumps(anchor.model_dump(), indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from .report import generate_pilot_report, render_markdown

    if args.agents or args.agent:
        return _agents(args.root,args.agent,args.out)
    report = generate_pilot_report(args.root)
    output = (
        json.dumps(report.model_dump(), indent=2)
        if args.json
        else render_markdown(report)
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output, encoding="utf-8")
        print(f"wrote report to {args.out}")
    else:
        print(output)
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import MCPServer

    MCPServer(args.root, db_path=args.db).run_stdio()
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    with Index(args.db) as index:
        print(json.dumps(index.stats(), indent=2))
    return 0


def _agents(path, agent, out=None):
    from .report import agent_report
    from .log import ChainError

    try:
        data = json.dumps(agent_report(path, agent), indent=2)
        if out is None:
            print(data)
        else:
            out.write_text(data, encoding="utf-8")
        return 0
    except (ValueError, KeyError, TypeError, OSError, ChainError):
        print(json.dumps({"error": "invalid snapshot or unknown agent"}))
        return 2


def _cmd_timeline(args: argparse.Namespace) -> int:
    from .replay import Replayer

    if args.agent:
        return _agents(args.run_dir, args.agent)
    for entry in Replayer(args.run_dir).timeline():
        print(f"{entry.seq:>5}  {entry.kind:<18}  {entry.summary}")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    from .adapters import ADAPTERS, STAGED_ADAPTERS
    from .recorder import Recorder

    if args.adapter in STAGED_ADAPTERS:
        factory = STAGED_ADAPTERS[args.adapter]
        from .log import ChainError

        try:
            if args.task_id:
                raise ValueError("task filtering unsupported")
            print(json.dumps(factory.publish(args.source, args.run_dir)))
            return 0
        except (
            ValueError,
            OSError,
            ChainError,
            TimeoutError,
            KeyError,
            TypeError,
        ) as exc:
            message = str(exc)
            print(
                json.dumps(
                    {
                        "error": message
                        if message.startswith("invalid audit line ")
                        else "invalid audit or destination"
                    }
                )
            )
            return 2
    factory = ADAPTERS[args.adapter]
    accepts_task_id = "task_id" in inspect.signature(factory.__init__).parameters
    adapter = (
        factory(task_id=args.task_id) if args.task_id and accepts_task_id else factory()
    )
    with Recorder.open(args.run_dir, agent=args.adapter) as recorder:
        report = adapter.import_run(args.source, recorder)
    print(json.dumps(report.model_dump(), indent=2))
    return 0


def _cmd_lineage(args: argparse.Namespace) -> int:
    target: Path = args.target
    db = target / "index.db" if target.is_dir() else target
    run_id = args.run_id
    if run_id is None and target.is_dir():
        manifest = target / "manifest.json"
        if manifest.is_file():
            run_id = json.loads(manifest.read_text(encoding="utf-8")).get("run_id")
    if not run_id:
        print("error: run id required (pass --run-id or point at a run directory)")
        return 1
    with Index(db) as index:
        chain = index.lineage(run_id)
    if not chain:
        print(f"error: run {run_id} not found in {db}")
        return 1
    for depth, ancestor in enumerate(chain):
        print(f"{'  ' * depth}{ancestor}")
    return 0


def _cmd_spend(args: argparse.Namespace) -> int:
    from .budget import BudgetLedger

    with Index(args.db) as index:
        report = BudgetLedger(index).spend_report(args.run_id)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_consolidate(args: argparse.Namespace) -> int:
    from .consolidate import consolidate_run

    report = consolidate_run(args.run_dir)
    print(json.dumps(report.model_dump(), indent=2))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    from .judge.prediction import score_run

    report = score_run(args.run_dir)
    print(json.dumps(report.model_dump(), indent=2))
    return 0


def _cmd_redteam(_args: argparse.Namespace) -> int:
    from .judge.redteam import run_redteam

    report = run_redteam()
    for result in report.results:
        status = "MISS" if result.missed else "caught"
        caught = ",".join(result.caught_by) or "-"
        print(f"{status:<6}  {result.attack_id:<28}  expected={result.expected:<20}  caught_by={caught}")
    print(f"\n{report.caught} caught, {report.missed} missed")
    return 0 if report.missed == 0 else 1


def _cmd_metrics(args: argparse.Namespace) -> int:
    from .judge.gates import compare_metrics

    try:
        data = json.loads(args.report.read_bytes())
        result = compare_metrics(data["profile"], data["baseline"], data["candidate"])
        print(json.dumps(result, allow_nan=False))
        return 0 if result["accepted"] else 1
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        print(json.dumps(dict(accepted=False, status="invalid")))
        return 2


def _cmd_gate(args: argparse.Namespace) -> int:
    from .verdicts import evaluate_evolution_run, record_decision

    report = evaluate_evolution_run(args.run_dir, require_evidence=args.require_evidence)
    if not args.dry_run and report.integrity_verified:
        record_decision(args.run_dir, report)
    print(json.dumps(report.model_dump(), indent=2))
    return {
        "accept": 0,
        "reject": 1,
        "rollback": 2,
        "insufficient_evidence": 3,
    }[report.decision]


def _cmd_reconcile(args: argparse.Namespace) -> int:
    from .reconcile import reconcile

    report = reconcile(args.run_dir, args.ledger, tolerance=args.tolerance)
    print(json.dumps(report.model_dump(), indent=2))
    return 0 if report.matched else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    from .serve import serve

    serve(args.root, host=args.host, port=args.port)
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    from .workspace import sync_workspace

    report = sync_workspace(args.root, db_path=args.db)
    print(json.dumps(report.model_dump(), indent=2))
    return 0


def _cmd_check_fix(args: argparse.Namespace) -> int:
    from .workspace import check_fix

    result = check_fix(args.db, args.signature_or_query, args.fix)
    print(json.dumps(result.model_dump(), indent=2))
    return 2 if result.already_failed else 0


def _cmd_wrap(args: argparse.Namespace) -> int:
    from .sandbox import DockerSandbox, SandboxPolicy, SubprocessSandbox
    from .wrap import wrap_command

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("error: command required after --")
        return 2
    cwd = args.cwd or Path.cwd()
    policy = SandboxPolicy(
        timeout_s=args.timeout,
        writable_dirs=(cwd,) if args.docker else (),
    )
    sandbox = DockerSandbox(image=args.docker) if args.docker else SubprocessSandbox()
    report = wrap_command(
        cmd,
        args.run_dir,
        cwd=cwd,
        agent=args.agent,
        parent_run_id=args.parent_run_id,
        policy=policy,
        sandbox=sandbox,
        gate_cmd=args.gate_cmd,
    )
    print(json.dumps(report.model_dump(), indent=2))
    if report.gate_decision == "reject":
        return 1
    if report.timed_out:
        return 124
    return 0 if report.exit_code == 0 else (report.exit_code or 1)


def _cmd_failures(args: argparse.Namespace) -> int:
    from .failuredb import FailureDB

    with Index(args.db) as index:
        for record in FailureDB(index).search(args.query or "", limit=args.limit):
            print(
                f"{record.signature[:12]}  {record.taxonomy:<15}  "
                f"x{record.count:<3}  {record.summary}"
            )
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    from .workspace import prune_runs

    report = prune_runs(
        args.root,
        db_path=args.db,
        older_than=args.older_than,
        keep_last=args.keep_last,
        max_mb=args.max_mb,
        blobs_only=args.blobs_only,
        consolidate_first=not args.no_consolidate,
        dry_run=args.dry_run,
    )
    print(json.dumps(report.model_dump(), indent=2))
    return 0


def _cmd_rollover(args: argparse.Namespace) -> int:
    from .workspace import rollover_run

    try:
        report = rollover_run(
            args.run_dir,
            args.next_run_dir,
            key_file=args.key_file,
            key_id=args.key_id,
            prune_parent_blobs=args.prune_parent_blobs,
            archive_parent=args.archive_parent,
            workspace_db=args.db,
        )
    except (ChainError, OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        return 1
    print(json.dumps(report.model_dump(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bb", description="Black Box agent recorder")
    sub = parser.add_subparsers(dest="command", required=True)
    from .incident_store import register
    from .workers import register as register_workers

    register(sub)
    register_workers(sub)

    verify = sub.add_parser("verify", help="verify a run log's hash chain")
    verify.add_argument("log", type=Path)
    verify.add_argument("--key-file", type=Path, default=None, help="also verify signed epochs")
    verify.set_defaults(func=_cmd_verify)

    keygen_p = sub.add_parser("keygen", help="generate an HMAC-SHA256 epoch signing key")
    keygen_p.add_argument("key_file", type=Path)
    keygen_p.set_defaults(func=_cmd_keygen)

    sign_p = sub.add_parser("sign", help="append a signed epoch anchor to a run")
    sign_p.add_argument("run_dir", type=Path)
    sign_p.add_argument("--key-file", required=True, type=Path)
    sign_p.add_argument("--key-id", default="default")
    sign_p.set_defaults(func=_cmd_sign)

    report_p = sub.add_parser("report", help="generate a pilot KPI report over a runs directory")
    report_p.add_argument("root", type=Path)
    report_p.add_argument("--out", type=Path, default=None)
    report_p.add_argument("--json", action="store_true")
    report_p.add_argument("--agents", action="store_true", help="treat root as a single verified run and show per-agent JSON")
    report_p.add_argument("--agent", help="filter one verified run by agent ID")
    report_p.set_defaults(func=_cmd_report)

    mcp_p = sub.add_parser("mcp", help="run the Black Box MCP server over stdio")
    mcp_p.add_argument("root", type=Path)
    mcp_p.add_argument("--db", type=Path, default=None)
    mcp_p.set_defaults(func=_cmd_mcp)

    stats = sub.add_parser("stats", help="show index statistics")
    stats.add_argument("db", type=Path)
    stats.set_defaults(func=_cmd_stats)

    timeline = sub.add_parser("timeline", help="print a run's event timeline")
    timeline.add_argument("run_dir", type=Path)
    timeline.add_argument("--agent", help="show one agent after full snapshot verification")
    timeline.set_defaults(func=_cmd_timeline)

    imp = sub.add_parser("import", help="import an external log into a Black Box run")
    imp.add_argument("--adapter", required=True, choices=["hypervisor", "ouroboros", "rsi", "microbrains", "aura"])
    imp.add_argument("--source", required=True, type=Path)
    imp.add_argument("--run-dir", required=True, type=Path)
    imp.add_argument("--task-id", default=None, help="filter to one task (adapters that support it)")
    imp.set_defaults(func=_cmd_import)

    gate = sub.add_parser("gate", help="decide accept/reject/rollback from recorded evolution verdicts")
    gate.add_argument("run_dir", type=Path)
    gate.add_argument("--dry-run", action="store_true", help="do not append the decision event")
    gate.add_argument(
        "--require-evidence",
        action="store_true",
        help="reject if any referenced artifact blob is missing from blobs/",
    )
    gate.set_defaults(func=_cmd_gate)
    metrics = sub.add_parser(
        "metrics", help="compare declared metric directions offline"
    )
    metrics.add_argument("report", type=Path)
    metrics.set_defaults(func=_cmd_metrics)

    lineage = sub.add_parser("lineage", help="print a run's ancestor chain")
    lineage.add_argument("target", type=Path, help="run directory or index database")
    lineage.add_argument("--run-id", default=None)
    lineage.set_defaults(func=_cmd_lineage)

    spend = sub.add_parser("spend", help="show the budget ledger")
    spend.add_argument("db", type=Path)
    spend.add_argument("--run-id", default=None)
    spend.set_defaults(func=_cmd_spend)

    consolidate = sub.add_parser("consolidate", help="mine a run into failures and skills")
    consolidate.add_argument("run_dir", type=Path)
    consolidate.set_defaults(func=_cmd_consolidate)

    predict = sub.add_parser("predict", help="score a run's predictions")
    predict.add_argument("run_dir", type=Path)
    predict.set_defaults(func=_cmd_predict)

    redteam = sub.add_parser("redteam", help="attack the default detectors")
    redteam.set_defaults(func=_cmd_redteam)

    reconcile_p = sub.add_parser("reconcile", help="compare recorded budget events with a ledger snapshot")
    reconcile_p.add_argument("run_dir", type=Path)
    reconcile_p.add_argument("ledger", type=Path)
    reconcile_p.add_argument("--tolerance", type=float, default=1e-6)
    reconcile_p.set_defaults(func=_cmd_reconcile)

    serve_p = sub.add_parser("serve", help="read-only local eval API over run directories")
    serve_p.add_argument("root", type=Path)
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8787)
    serve_p.set_defaults(func=_cmd_serve)

    sync_p = sub.add_parser("sync", help="aggregate runs, failures and spend into a workspace DB")
    sync_p.add_argument("root", type=Path)
    sync_p.add_argument("--db", type=Path, default=None)
    sync_p.set_defaults(func=_cmd_sync)

    check_fix_p = sub.add_parser("check-fix", help="check if a proposed fix already failed")
    check_fix_p.add_argument("db", type=Path)
    check_fix_p.add_argument("signature_or_query")
    check_fix_p.add_argument("fix")
    check_fix_p.set_defaults(func=_cmd_check_fix)

    wrap_p = sub.add_parser("wrap", help="run any command inside a recorded Black Box run")
    wrap_p.add_argument("--run-dir", required=True, type=Path)
    wrap_p.add_argument("--agent", default="wrapped")
    wrap_p.add_argument("--cwd", type=Path, default=None)
    wrap_p.add_argument("--parent-run-id", default=None)
    wrap_p.add_argument("--timeout", type=float, default=60.0)
    wrap_p.add_argument("--docker", default=None, help="Docker image to confine the command")
    wrap_p.add_argument("--gate-cmd", default=None, help="optional post-run regression command")
    wrap_p.add_argument("command", nargs=argparse.REMAINDER)
    wrap_p.set_defaults(func=_cmd_wrap)

    failures = sub.add_parser("failures", help="search the failure database")
    failures.add_argument("db", type=Path)
    failures.add_argument("query", nargs="?", default="")
    failures.add_argument("--limit", type=int, default=20)
    failures.set_defaults(func=_cmd_failures)

    prune_p = sub.add_parser("prune", help="consolidate and prune old runs or raw blobs safely")
    prune_p.add_argument("root", type=Path)
    prune_p.add_argument("--db", type=Path, default=None)
    prune_p.add_argument("--older-than", default=None, help="prune runs older than e.g. 30d or 12h")
    prune_p.add_argument("--keep-last", type=int, default=None, help="always keep the N newest runs")
    prune_p.add_argument("--max-mb", type=float, default=None, help="cap remaining storage under root to N MiB")
    prune_p.add_argument("--blobs-only", action="store_true", help="evict blobs while keeping verifiable events.jsonl")
    prune_p.add_argument("--no-consolidate", action="store_true", help="skip consolidating/syncing before deletion")
    prune_p.add_argument("--dry-run", action="store_true", help="report what would be pruned without deleting")
    prune_p.set_defaults(func=_cmd_prune)

    rollover_p = sub.add_parser("rollover", help="verify and checkpoint a run into a linked child run")
    rollover_p.add_argument("run_dir", type=Path)
    rollover_p.add_argument("next_run_dir", type=Path)
    rollover_p.add_argument("--key-file", type=Path, default=None, help="HMAC key file to sign the parent epoch")
    rollover_p.add_argument("--key-id", default="default")
    rollover_p.add_argument("--prune-parent-blobs", action="store_true")
    rollover_p.add_argument("--archive-parent", action="store_true", help="sync to --db then delete parent dir")
    rollover_p.add_argument("--db", type=Path, default=None, help="workspace.db path for lineage & archive sync")
    rollover_p.set_defaults(func=_cmd_rollover)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
