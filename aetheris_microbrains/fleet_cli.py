"""Local model management, evaluation and diagnostics."""

import json
from pathlib import Path

from . import model_registry as registry
from . import sdk


ANALYSIS = ("economics", "outcomes", "workflow", "lab", "hosts")


def register(sub):
    register_analysis(sub)
    for command in ("capabilities", "studio", "models", "council"):
        parser = sub.add_parser(command, help=f"Microbrain fleet {command}")
        parser.add_argument("--workspace", type=Path, help="Scope performance history to this path")
        if command == "studio":
            parser.add_argument(
                "--overwrite", action="store_true", help="Replace an existing report"
            )
            parser.add_argument("--output", type=Path, default=Path("microbrains.html"))
        if command == "models":
            actions = parser.add_subparsers(dest="action", required=True)
            for name in (
                "list",
                "metrics",
                "inspect",
                "history",
                "rollback",
                "export",
                "import",
                "evaluate",
                "compare",
                "lineage",
                "retire",
                "restore",
                "validate",
                "candidates",
                "shadow",
                "promote",
            ):
                action = actions.add_parser(name)
                if name == "validate":
                    action.add_argument("--all", action="store_true")
                    action.add_argument("--bundled", action="store_true")
                if name not in ("list", "metrics", "validate", "candidates"):
                    action.add_argument("name")
                if name in ("rollback", "promote"):
                    action.add_argument("revision")
                if name == "compare":
                    action.add_argument("challenger")
                if name in ("evaluate", "compare", "export", "import", "shadow", "promote"):
                    action.add_argument("path", type=Path)
        if command == "council":
            parser.add_argument("text")
            parser.add_argument("names", nargs="+")
            parser.add_argument("--label-space")
            parser.add_argument("--task")
            parser.add_argument("--latency-ms", type=float)
            parser.add_argument("--shadow", action="store_true")
            parser.add_argument("--budget", type=int, default=3)
            parser.add_argument("--threshold", type=float, default=0.8)


def inventory():
    from .cli import SUPPORTED_HOSTS

    models = []
    for name, folder in registry.discover().items():
        try:
            meta, weights = registry.artifacts(folder, name)
            data = json.loads(meta.read_bytes())
            models.append(
                dict(
                    name=name,
                    retired=registry.retired(name),
                    source="user" if folder == registry.store() else "bundled",
                    revision=data.get("revision_id") or data.get("weights_sha256"),
                    bytes=weights.stat().st_size,
                )
            )
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            models.append(dict(name=name, error="Incomplete model"))
    return dict(hosts=sorted(set(SUPPORTED_HOSTS) - {"auto"}), models=models)


def studio(path, workspace, overwrite=False):
    from html import escape

    info = inventory()
    reports = sdk.runs(workspace)
    parts = [
        """<!doctype html><meta charset="utf-8"><title>Microbrains Studio</title>
    <style>body{font:16px system-ui;background:#101b28;color:#ebf4ff;margin:5%}
    h2{color:#65dfbd}table{border-collapse:collapse;width:100%}td,th{padding:10px;
    text-align:left;border-bottom:1px solid #345;max-width:28em;overflow-wrap:anywhere}
    th{color:#97b9d8}</style><h1>Microbrains Studio</h1>"""
    ]
    for title, rows in (("Evaluation history", reports), ("Models", info["models"])):
        parts.append(f"<h2>{title} ({len(rows)})</h2><table>")
        keys = list(dict.fromkeys(k for row in rows for k in row))
        parts.append("<tr>" + "".join(f"<th>{escape(k)}</th>" for k in keys) + "</tr>")
        for row in rows:
            parts.append(
                "<tr>" + "".join(f"<td>{escape(str(row.get(k, '')))}</td>" for k in keys) + "</tr>"
            )
        parts.append("</table>")
    parts.append("<h2>Supported hosts</h2>" + escape(", ".join(info["hosts"])))
    try:
        with path.open("w" if overwrite else "x", encoding="utf-8") as output:
            output.write("".join(parts))
    except FileExistsError as exc:
        raise ValueError(f"{path} already exists. Use --overwrite to replace it.") from exc
    return str(path.resolve())


def run(args):
    workspace = args.workspace
    if args.command in ANALYSIS:
        return analysis(args)
    if args.command == "studio":
        return studio(args.output, workspace, args.overwrite)
    if args.command == "capabilities":
        return inventory()
    if args.command == "council":
        brains = [sdk.Specialist(n, label_space=args.label_space or "") for n in args.names]
        return sdk.council(
            brains,
            args.text,
            args.budget,
            workspace,
            args.threshold,
            task=args.task,
            latency_ms=args.latency_ms,
            shadow=args.shadow,
        )
    if args.action == "metrics":
        return sdk.runs(workspace)
    if args.action == "list":
        return inventory()["models"]
    if args.action == "validate":
        return registry.validate(args.bundled)
    if args.action == "candidates":
        return registry.candidates()
    name = registry.check_name(args.name)
    if args.action == "lineage":
        return registry.lineage(name)
    if args.action in ("retire", "restore"):
        return registry.set_retired(name, args.action == "retire")
    if args.action == "history":
        return registry.history(name)
    if args.action == "rollback":
        return registry.activate(name, args.revision)
    if args.action == "import":
        return registry.transfer(name, args.path, registry.store())
    if args.action in ("inspect", "export"):
        folder = registry.discover().get(name)
        if folder is None:
            raise ValueError(f"Unknown model: {name}")
        if args.action == "inspect":
            return json.loads(registry.artifacts(folder, name)[0].read_bytes())
        return registry.transfer(name, folder, args.path)
    rows = [json.loads(line) for line in args.path.read_text("utf-8").splitlines() if line.strip()]
    if args.action == "shadow":
        return registry.shadow(name, rows, workspace)
    if args.action == "promote":
        return registry.promote(name, args.revision, rows, workspace)
    if args.action == "compare":
        return sdk.compare(sdk.Specialist(name), sdk.Specialist(args.challenger), rows, workspace)
    return sdk.evaluate(sdk.Specialist(name), rows, workspace)


def register_analysis(sub):
    for name in ("economics", "outcomes", "workflow", "lab", "hosts"):
        p = sub.add_parser(name)
        p.add_argument("--workspace", type=Path)
        if name == "economics":
            p.add_argument("--since", default="7d")
        if name == "workflow":
            p.add_argument("previous")
            p.add_argument("--confirmed-next")
        if name == "outcomes":
            actions = p.add_subparsers(dest="action", required=True)
            record = actions.add_parser("record")
            for key in ("model", "revision", "outcome"):
                record.add_argument(key)
            record.add_argument("--task", default="general")
            record.add_argument("--latency-ms", type=float, default=0.0)
            for key in ("avoided-retries", "estimated-tokens", "measured-tokens"):
                record.add_argument("--" + key, type=int, default=0)
            record.add_argument("--corrected", action="store_true")
            record.add_argument("--session", default="")
            actions.add_parser("summary")
            actions.add_parser("retirement-review")
            actions.add_parser("prune").add_argument("--older-than", required=True)
        if name == "lab":
            actions = p.add_subparsers(dest="action", required=True)
            for verb in ("run", "predict", "reproduce", "compare", "field", "challenge"):
                a = actions.add_parser(verb)
                if verb in ("run", "predict", "field", "challenge"):
                    a.add_argument("domain")
                else:
                    a.add_argument("run_id")
                if verb == "compare":
                    a.add_argument("other")
                else:
                    a.add_argument("--dataset", type=Path)
                if verb in ("field", "predict"):
                    a.add_argument("--mode", choices=["fitted", "text"], default="text")
                if verb in ("field", "challenge"):
                    a.add_argument("path", type=Path)
                if verb == "predict":
                    a.add_argument("text")
        if name == "hosts":
            p.add_argument(
                "action",
                choices=["matrix", "detect", "self-test", "validate", "install", "uninstall"],
            )
            p.add_argument("host", nargs="?")


def analysis(args):
    from . import experience as exp

    ws = args.workspace
    if args.command == "economics":
        return exp.economics(ws, args.since)
    if args.command == "workflow":
        return exp.workflow(args.previous, args.confirmed_next, ws)
    if args.command == "hosts":
        from .hosts.installers import host_action

        return host_action(args.action, args.host, ws)
    if args.command == "outcomes":
        if args.action == "summary":
            return exp.performance(ws)
        if args.action == "prune":
            return exp.prune(ws, args.older_than)
        if args.action == "retirement-review":
            return exp.retirement_reviews(ws)
        return exp.record(
            **{
                k: v
                for k, v in vars(args).items()
                if k
                in (
                    "model",
                    "revision",
                    "outcome",
                    "task",
                    "latency_ms",
                    "avoided_retries",
                    "estimated_tokens",
                    "measured_tokens",
                    "corrected",
                    "workspace",
                    "session",
                )
            }
        )
    from . import text_lab as lab

    if args.action in ("field", "challenge"):
        rows = [
            json.loads(line) for line in args.path.read_text("utf8").splitlines() if line.strip()
        ]
        if args.action == "challenge":
            return lab.challenge(args.domain, rows, args.dataset)
        return lab.field_check(args.domain, rows, ws, args.dataset, args.mode)
    if args.action == "run":
        return lab.experiment(args.domain, args.dataset, ws)
    if args.action == "predict":
        factory = lab.FeatureTransformer if args.mode == "fitted" else lab.TextBrain
        brain = factory(args.domain, lab.load_data(args.domain, args.dataset))
        if registry.retired(brain.name):
            raise ValueError("Model retired")
        return brain.explain(args.text)
    if args.action == "compare":
        return lab.compare(args.run_id, args.other, ws)
    expected = lab.lookup(args.run_id, ws).get("identity")
    if not expected:
        raise ValueError("Only offline experiments can be reproduced")
    return lab.experiment(expected["domain"], args.dataset, ws, expected)
