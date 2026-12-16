"""Discover immutable defaults and per-user trained models."""

import json
import re
from hashlib import sha256
from pathlib import Path

from .core.runtime_paths import file_lock, get_writable_store_dir

BUNDLED = Path(__file__).parent / "memory/store/neuro_brains"


def bundled_names():
    return {key.removesuffix("_meta.json") for key in _BUNDLED_FILES if key.endswith("_meta.json")}


_BUNDLED_FILES = json.loads(Path(__file__).with_name("bundled_models.json").read_bytes())


def store():
    return get_writable_store_dir() / "neuro_brains"


def check_name(value):
    # A legacy local model is named neuro_error_cn].
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.\]-]*", value) or value.endswith("."):
        raise ValueError("Invalid model or revision name")
    return value


def artifacts(folder, name):
    check_name(name)
    manifest = folder / f"{name}.manifest.json"
    base = folder
    if folder.resolve() != BUNDLED.resolve() and manifest.exists():
        revision = check_name(json.loads(manifest.read_bytes())["revision_id"])
        base = folder / "_versions" / name / revision
    if not base.resolve().is_relative_to(folder.resolve()):
        raise ValueError("Invalid model path")
    return base / f"{name}_meta.json", base / f"{name}_weights.npz"


def discover(folders=None):
    models = {}
    for folder in folders if folders is not None else (store(), BUNDLED):
        if folder.resolve() == BUNDLED.resolve():
            for name in sorted(bundled_names()):
                models.setdefault(name, folder)
            continue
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
    manifest = dict(
        name=name,
        revision_id=revision,
        weights_sha256=digest,
        meta_sha256=sha256(meta.read_bytes()).hexdigest(),
        weights_file=weights.relative_to(folder).as_posix(),
        meta_file=meta.relative_to(folder).as_posix(),
    )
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


def retired(name):
    return (store() / "_retired" / check_name(name)).is_file()


def set_retired(name, disabled):
    if name not in discover():
        raise ValueError("Unknown model")
    marker = store() / "_retired" / check_name(name)
    if disabled:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    else:
        marker.unlink(missing_ok=True)
    return dict(name=name, retired=retired(name))


def validate(bundled=False):
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer as Model

    errors = []
    sources = discover([BUNDLED] if bundled else None)
    for name, folder in sources.items():
        try:
            meta, weights = artifacts(folder, name)
            data = json.loads(meta.read_bytes())
            if folder == BUNDLED and (
                sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
                != _BUNDLED_FILES[meta.name]
                or data["weights_sha256"] != _BUNDLED_FILES[weights.name]
            ):
                errors.append(name)
                continue
            if (
                data["name"] != name
                or data["weights_sha256"] != sha256(weights.read_bytes()).hexdigest()
                or Model.load(name, folder, strict_directory=True) is None
            ):
                errors.append(name)
        except (ValueError, KeyError, TypeError, OSError):
            errors.append(name)
    return dict(count=len(sources), invalid=errors, ok=bool(sources) and not errors)


def candidates():
    result = []
    folder = store() / "_candidates"
    for name in discover([folder]):
        meta, weights = artifacts(folder, name)
        data = json.loads(meta.read_bytes())
        result.append(
            dict(
                name=name,
                revision=data.get("revision_id"),
                weights_sha256=sha256(weights.read_bytes()).hexdigest(),
            )
        )
    return result


def lineage(name):
    rows = []
    for revision in history(name):
        meta = store() / "_versions" / name / revision / f"{name}_meta.json"
        data = json.loads(meta.read_bytes())
        rows.append(
            {
                k: data.get(k)
                for k in (
                    "revision_id",
                    "parent_revision",
                    "weights_sha256",
                    "d_model",
                    "d_mlp",
                    "n_heads",
                    "calibration_data_origin",
                    "provenance",
                )
            }
        )
    return rows


def shadow(name, examples, workspace=None):
    """Compare a staged pipeline candidate to the current revision, offline."""
    from . import sdk
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer as Model
    from .tools.microbrain import _expand_query_tokens, _tokenize

    name = check_name(name)
    if retired(name) or name not in discover():
        raise ValueError("No active champion")

    distinct = set()

    def adapter(folder, *, candidate=False):
        model = Model.load(name, folder, strict_directory=True)
        if not model or model.name != name:
            raise ValueError("No valid model in requested store")

        def predict(text):
            tokens = _tokenize(text)
            seq = [t for t in _expand_query_tokens(tokens)[0] if t in model.vocab]
            if not seq:
                return None, 0.0
            seq = seq[: model.max_seq_len]
            if candidate:
                distinct.add(tuple(seq))
            result = model.infer_conformal(seq)
            return (
                None if result.get("abstained", True) else result["predicted_token"],
                float(result.get("confidence", 0)),
            )

        return sdk.Adapter(name, model.revision_id or model.weights_sha256, predict, name)

    a, b = adapter(discover()[name]), adapter(store() / "_candidates", candidate=True)
    if len({r["text"] for r in examples}) != len(examples):
        raise ValueError("Duplicate holdout input")
    result = sdk.compare(a, b, examples, workspace)
    old, new = result["champion"], result["challenger"]
    result["distinct_candidate_inputs"] = len(distinct)
    result["eligible"] = bool(
        result["eligible"]
        and len(distinct) == new["samples"]
        and new["samples"] >= 100
        and new["accuracy_95"][0] > old["accuracy_95"][1]
        and new["calibration_error"] <= 0.05
    )
    return result


def promote(name, revision, examples, workspace=None):
    """Re-evaluate and explicitly publish a copy, never write bundled artifacts."""
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer as Model

    name, revision = check_name(name), check_name(revision)
    target = store() / (name + ".manifest.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(target):
        candidate = Model.load(name, store() / "_candidates", strict_directory=True)
        if not candidate or candidate.revision_id != revision:
            raise ValueError("Stale candidate")
        if not getattr(candidate, "conformal_guarantee_valid", False):
            raise ValueError("Candidate lacks valid calibration")
        report = shadow(name, examples, workspace)
        if not report["eligible"] or report["challenger"]["revision"] != revision:
            raise ValueError("Insufficient independent evaluation evidence")
        source = discover()[name]
        previous = Model.load(name, source, strict_directory=True)
        if (previous.revision_id or previous.weights_sha256) != report["champion"]["revision"]:
            raise ValueError("Champion changed")
        if not history(name):
            previous.save(directory=store())
        candidate.provenance = dict(
            candidate=revision, evaluation=report, previous=previous.revision_id
        )
        candidate.revision_id = previous.revision_id
        candidate.save(directory=store())
        return dict(active=candidate.revision_id, previous=previous.revision_id)
