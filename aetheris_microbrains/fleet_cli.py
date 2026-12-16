"""Local model management, evaluation and diagnostics."""
import json
from pathlib import Path

from . import model_registry as registry
from . import sdk


def register(sub):
    for command in ("capabilities", "studio", "models", "council"):
        parser = sub.add_parser(command, help=f"Microbrain fleet {command}")
        parser.add_argument("--workspace", type=Path, help="Scope performance history to this path")
        if command == "studio":
            parser.add_argument("--overwrite", action="store_true", help="Replace an existing report")
            parser.add_argument("--output", type=Path, default=Path("microbrains.html"))
        if command == "models":
            actions = parser.add_subparsers(dest="action", required=True)
            for name in ("list", "metrics", "inspect", "history", "rollback", "export",
                         "import", "evaluate", "compare"):
                action = actions.add_parser(name)
                if name not in ("list", "metrics"):
                    action.add_argument("name")
                if name == "rollback":
                    action.add_argument("revision")
                if name == "compare":
                    action.add_argument("challenger")
                if name in ("evaluate", "compare", "export", "import"):
                    action.add_argument("path", type=Path)
        if command == "council":
            parser.add_argument("text")
            parser.add_argument("names", nargs="+")
            parser.add_argument("--budget", type=int, default=3)
            parser.add_argument("--threshold", type=float, default=.8)


def inventory():
    from .cli import SUPPORTED_HOSTS
    models = []
    for name, folder in registry.discover().items():
        try:
            meta, weights = registry.artifacts(folder, name)
            data = json.loads(meta.read_bytes())
            models.append(dict(name=name, source="user" if folder == registry.store() else "bundled",
                               revision=data.get("revision_id") or data.get("weights_sha256"),
                               bytes=weights.stat().st_size))
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            models.append(dict(name=name, error="Incomplete model"))
    return dict(hosts=sorted(set(SUPPORTED_HOSTS) - {"auto"}), models=models)


def studio(path, workspace, overwrite=False):
    from html import escape
    info = inventory()
    reports = sdk.runs(workspace)
    parts = ["""<!doctype html><meta charset="utf-8"><title>Microbrains Studio</title>
    <style>body{font:16px system-ui;background:#101b28;color:#ebf4ff;margin:5%}
    h2{color:#65dfbd}table{border-collapse:collapse;width:100%}td,th{padding:10px;
    text-align:left;border-bottom:1px solid #345;max-width:28em;overflow-wrap:anywhere}
    th{color:#97b9d8}</style><h1>Microbrains Studio</h1>"""]
    for title, rows in (("Evaluation history", reports), ("Models", info["models"])):
        parts.append(f"<h2>{title} ({len(rows)})</h2><table>")
        keys = list(dict.fromkeys(k for row in rows for k in row))
        parts.append("<tr>" + "".join(f"<th>{escape(k)}</th>" for k in keys) + "</tr>")
        for row in rows:
            parts.append("<tr>" + "".join(f"<td>{escape(str(row.get(k, '')))}</td>"
                                         for k in keys) + "</tr>")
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
    if args.command == "studio":
        return studio(args.output, workspace, args.overwrite)
    if args.command == "capabilities":
        return inventory()
    if args.command == "council":
        return sdk.council(map(sdk.Specialist, args.names), args.text, args.budget,
                           workspace, args.threshold)
    if args.action == "metrics":
        return sdk.runs(workspace)
    if args.action == "list":
        return inventory()["models"]
    name = registry.check_name(args.name)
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
    if args.action == "compare":
        return sdk.compare(sdk.Specialist(name), sdk.Specialist(args.challenger), rows, workspace)
    return sdk.evaluate(sdk.Specialist(name), rows, workspace)
