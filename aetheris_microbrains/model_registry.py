"""Discover immutable defaults and per-user trained models."""
import json
import re
from hashlib import sha256
from pathlib import Path

from .core.runtime_paths import file_lock, get_writable_store_dir

BUNDLED = Path(__file__).parent / "memory/store/neuro_brains"


def store():
    return get_writable_store_dir() / "neuro_brains"


def check_name(value):
    # A shipped legacy model is named neuro_error_cn].
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.\]-]*", value) or value.endswith("."):
        raise ValueError("Invalid model or revision name")
    return value


def artifacts(folder, name):
    check_name(name)
    manifest = folder / f"{name}.manifest.json"
    base = folder
    if manifest.exists():
        revision = check_name(json.loads(manifest.read_bytes())["revision_id"])
        base = folder / "_versions" / name / revision
    if not base.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Invalid model path")
    return base / f"{name}_meta.json", base / f"{name}_weights.npz"


def discover(folders=None):
    models = {}
    for folder in folders if folders is not None else (store(), BUNDLED):
        for suffix in (".manifest.json", "_meta.json"):
            for path in sorted(folder.glob("*" + suffix)):
                models.setdefault(path.name.removesuffix(suffix), folder)
    return models


def history(name):
    folder = store() / "_versions" / check_name(name)
    return sorted(p.name for p in folder.glob("rev_*") if p.is_dir())


def activate(name, revision):
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer as Model

    folder = store()
    if check_name(revision) not in history(name):
        raise ValueError("Unknown model revision")
    source = folder / "_versions" / name / revision
    meta = source / f"{name}_meta.json"
    weights = source / f"{name}_weights.npz"
    if any(not p.resolve().is_relative_to(folder.resolve()) for p in (weights, meta)):
        raise ValueError("Invalid model path")
    data = json.loads(meta.read_bytes())
    digest = sha256(weights.read_bytes()).hexdigest()
    if (data["name"], data["revision_id"], data["weights_sha256"]) != (name, revision, digest):
        raise ValueError("Inconsistent revision")
    if Model.load(name, directory=source, strict_directory=True) is None:
        raise ValueError("Unreadable revision")
    manifest = dict(name=name, revision_id=revision, weights_sha256=digest,
                    meta_sha256=sha256(meta.read_bytes()).hexdigest(),
                    weights_file=weights.relative_to(folder).as_posix(),
                    meta_file=meta.relative_to(folder).as_posix())
    target = folder / f"{name}.manifest.json"
    with file_lock(target):
        temp = target.with_suffix(".pending")
        temp.write_text(json.dumps(manifest), encoding="utf-8")
        temp.replace(target)
        for path in (meta, weights):
            Model._atomic_publish_compat(path, folder / path.name)
    return manifest


def transfer(name, source, destination):
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer as Model
    check_name(name)
    brain = Model.load(name, directory=source, strict_directory=True)
    if brain is None or brain.name != name:
        raise ValueError("Invalid model")
    brain.save(directory=destination)
    return brain.revision_id
