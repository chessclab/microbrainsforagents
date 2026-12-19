"""Discover immutable defaults and per-user trained models."""

import json
import hmac
import os
import sys
import time
import tempfile
import re
from hashlib import sha256
from pathlib import Path

from .core.runtime_paths import file_lock, get_writable_store_dir

BUNDLED = Path(__file__).parent / "memory/store/neuro_brains"


def bundled_names():
    return {
        key.removesuffix("_meta.json")
        for key in _BUNDLED_FILES
        if key.endswith("_meta.json")
    }


_BUNDLED_FILES = json.loads(
    Path(__file__).with_name("bundled_models.json").read_bytes()
)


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


def _revision(data, raw_meta):
    # Legacy weights carry no revision. Preserve both original files on rollback.
    return check_name(
        data.get("revision_id") or ("rev_legacy_" + sha256(raw_meta).hexdigest())
    )


def activate(name, revision, *, expected=None):
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer as Model

    folder = store()
    target = folder / f"{check_name(name)}.manifest.json"
    initial = target.read_bytes() if target.exists() else None
    if check_name(revision) not in history(name):
        raise ValueError("Unknown model revision")
    source = folder / "_versions" / name / revision
    meta = source / f"{name}_meta.json"
    weights = source / f"{name}_weights.npz"
    if any(not p.resolve().is_relative_to(folder.resolve()) for p in (weights, meta)):
        raise ValueError("Invalid model path")
    raw_meta = meta.read_bytes()
    data = json.loads(raw_meta)
    digest = sha256(weights.read_bytes()).hexdigest()
    if (data["name"], _revision(data, raw_meta), data["weights_sha256"]) != (
        name,
        revision,
        digest,
    ):
        raise ValueError("Inconsistent revision")
    if Model.load(name, directory=source, strict_directory=True) is None:
        raise ValueError("Unreadable revision")
    manifest = dict(
        name=name,
        revision_id=revision,
        weights_sha256=digest,
        meta_sha256=sha256(raw_meta).hexdigest(),
        weights_file=weights.relative_to(folder).as_posix(),
        meta_file=meta.relative_to(folder).as_posix(),
    )
    target = folder / f"{name}.manifest.json"
    with file_lock(target):
        incomplete = False
        completed = False
        for intent in (_approval_path(name).parent / name).glob("*/intent.json"):
            if json.loads(intent.read_bytes())["active"] == revision:
                if intent.with_name("completed.json").exists():
                    completed = True
                else:
                    incomplete = True
        if incomplete and not completed:
            raise ValueError("Incomplete publication")
        if initial != (target.read_bytes() if target.exists() else None) or (
            expected is not None
            and (not initial or json.loads(initial)["revision_id"] != expected)
        ):
            raise ValueError("Champion changed")
        if (
            sha256(weights.read_bytes()).hexdigest() != digest
            or sha256(meta.read_bytes()).hexdigest() != manifest["meta_sha256"]
        ):
            raise ValueError("Rollback revision changed")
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


def shadow(
    name, examples, workspace=None, *, record=True, folders=None, predictions=None
):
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

        def capture(text):
            pair = predict(text)
            if predictions is not None:
                predictions[int(candidate)].append(pair[0])
            return pair

        return sdk.Adapter(
            name, model.revision_id or model.weights_sha256, capture, name
        )

    old_dir, new_dir = folders or (discover()[name], store() / "_candidates")
    a, b = adapter(old_dir), adapter(new_dir, candidate=True)
    if len({r["text"] for r in examples}) != len(examples):
        raise ValueError("Duplicate holdout input")
    result = sdk.compare(a, b, examples, workspace, record=record)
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


def _encode(value):
    return json.dumps(
        value, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def _digest(value):
    return sha256(_encode(value)).hexdigest()


def _snapshot(folder, name):
    meta, weights = (p.read_bytes() for p in artifacts(folder, name))
    data = json.loads(meta)
    digest = sha256(weights).hexdigest()
    if data["name"] != name or data["weights_sha256"] != digest:
        raise ValueError("Inconsistent model")
    manifest = folder / (name + ".manifest.json")
    pointer = (
        json.loads(manifest.read_bytes())
        if manifest.exists() and folder != BUNDLED
        else None
    )
    revision = _revision(data, meta)
    if pointer is not None and (
        pointer["meta_sha256"] != sha256(meta).hexdigest()
        or pointer["weights_sha256"] != digest
        or pointer["revision_id"] != revision
        or any(
            pointer.get(key) != path.relative_to(folder).as_posix()
            for key, path in zip(("meta_file", "weights_file"), artifacts(folder, name))
        )
    ):
        raise ValueError("Invalid manifest")
    return dict(
        revision=revision,
        meta=sha256(meta).hexdigest(),
        weights=digest,
        pointer=_digest(pointer),
    ), (meta, weights)


def _pair(name):
    if retired(name) or name not in discover():
        raise ValueError("No active champion")
    return [
        _snapshot(folder, name)
        for folder in (discover()[name], store() / "_candidates")
    ]


def _copy(folder, name, blobs):
    folder.mkdir(parents=True, exist_ok=True)
    for path, blob in zip(artifacts(folder, name), blobs, strict=True):
        path.write_bytes(blob)


def review(name, examples, workspace=None, *, trial=None, reviewers=()):
    """Evaluation only. No journal, report file or active model is updated."""
    from .core.analytical_micro_transformer import AnalyticalMicroTransformer as Model
    from .blackbox.judge.gates import paired_profile
    from .runtime_probe import probe
    import numpy

    name = check_name(name)
    root = Path(workspace or ".").resolve()
    old, new = _pair(name)
    if not examples or not all(
        isinstance(row, dict)
        and isinstance(row.get("text"), str)
        and isinstance(row.get("label"), str)
        and row["label"]
        for row in examples
    ):
        raise ValueError("Invalid holdout")
    predictions = [[], []]
    with tempfile.TemporaryDirectory() as tmp:
        folders = [Path(tmp) / key for key in ("old", "new")]
        for folder, (_, blobs) in zip(folders, (old, new)):
            _copy(folder, name, blobs)
        model = Model.load(name, folders[1], strict_directory=True)
        if not model or model.revision_id != new[0]["revision"]:
            raise ValueError("Stale candidate")
        scores = shadow(
            name, examples, root, record=False, folders=folders, predictions=predictions
        )
        runtime = probe([name, str(folders[1])])
    a, b = scores["champion"], scores["challenger"]
    directions = {
        "accuracy": ("higher", "fraction"),
        "abstention": ("lower", "fraction"),
    }
    gates = paired_profile(b, a, directions)
    flags = [r.get("case") for r in examples]
    if any(v not in (None, "critical", "benign") for v in flags):
        raise ValueError("Invalid case label")
    pairs = [
        (x == r["label"], y == r["label"])
        for x, y, r in zip(*predictions, examples, strict=True)
    ]
    worker = runtime["checks"]["candidate"]
    stages = dict(
        rollback=old[0]["revision"].startswith("rev_")
        and old[0]["revision"] != new[0]["revision"],
        calibration=bool(model.conformal_guarantee_valid),
        comparison=bool(scores["eligible"] and gates["accepted"]),
        critical=all(hit for (_, hit), flag in zip(pairs, flags) if flag == "critical")
        if "critical" in flags
        else None,
        benign=all(
            not was or hit for (was, hit), flag in zip(pairs, flags) if flag == "benign"
        )
        if "benign" in flags
        else None,
        host=worker.get("status") == "passed"
        and worker.get("weights") == new[0]["weights"]
        and worker.get("revision") == new[0]["revision"],
    )
    binding = dict(
        protocol=1,
        name=name,
        workspace=_digest(str(root)),
        target=_digest(str(store().resolve())),
        champion=old[0],
        candidate=new[0],
        corpus=_digest(examples),
        profile=_digest(directions),
        environment=[sys.version, sys.platform, numpy.__version__],
        code=runtime["package_sha256"],
        hosts=worker,
        policy="strict",
        trial=None,
    )
    if trial:
        from .trials import registry as reg

        state = reg.explain(root, trial)
        if (
            not state.get("decision")
            or reg.preview(root, trial).get("live") != "verified"
        ):
            raise ValueError("Missing verified terminal receipt")
        binding["trial"] = [trial, _digest(state["decision"])]
        spec = state["registration"]["sealed"]["plan"]
        stages["trial"] = bool(
            spec["lane"] in ("confirmation", "release")
            and spec["baseline"] == old[0]["revision"]
            and spec["recall"] == new[0]["revision"]
            and state["decision"]["report"]["review_candidate"] is True
        )
    if _pair(name) != [old, new]:
        raise ValueError("Review inputs changed")
    safety = (
        "blocked"
        if any(v is False for k, v in stages.items() if k != "comparison")
        else ("review_required" if None in stages.values() else "clear")
    )
    return dict(
        scope="evaluation",
        maturity="shadow",
        safety=safety,
        binding=binding,
        review_id=_digest(binding),
        eligible=all(stages.values()),
        metrics=scores,
        gates=gates,
        wins=pairs.count((False, True)),
        losses=pairs.count((True, False)),
        checks={
            k: "unavailable" if v is None else "passed" if v else "failed"
            for k, v in stages.items()
        },
        advisory_reviews=_advice(reviewers),
        approval=_approval_summary(name, _digest(binding)),
        rollback=old[0]["revision"],
    )


def _advice(reviews):
    seen = set()
    reviews = list(reviews)
    for item in reviews:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("reviewer"), str)
            or not item["reviewer"].strip()
            or item["reviewer"] in seen
            or item.get("vote") not in ("approve", "reject", "abstain")
        ):
            return "invalid"
        seen.add(item["reviewer"])
    if not seen:
        return "absent"
    return (
        "unanimous"
        if all(item["vote"] == "approve" for item in reviews)
        else "not_unanimous"
    )


def _approval_summary(name, rid):
    path = _approval_path(name)
    if not path.exists():
        return dict(status="missing")
    try:
        scope = json.loads(path.read_bytes())["data"]["scope"]
        signed = _approval(name, scope, rid)
        return dict(
            status=scope,
            operator=signed["operator"],
            expires=signed["expires"],
            auth_model=signed.get("auth_model", "shared_hmac_key"),
            independent_reviewers=bool(signed.get("independent_reviewers", False)),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return dict(status="unverified_or_stale")


def _auth(data):
    key = os.environ.get("AETHERIS_REVIEW_KEY", "").encode()
    if len(key) < 32:
        raise ValueError("Operator review key unavailable")
    return hmac.digest(key, _encode(data), "sha256").hex()


def _approval_path(name):
    return store() / "_reviews" / (check_name(name) + ".json")


def _replace(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(_encode(data))
        f.flush()
        os.fsync(f.fileno())
    try:
        Path(f.name).replace(path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def _approval(name, scope, review_id):
    envelope = json.loads(_approval_path(name).read_bytes())
    data = envelope["data"]
    if (
        not hmac.compare_digest(_auth(data), envelope["mac"])
        or data["scope"] != scope
        or data["review_id"] != review_id
        or time.time() >= data["expires"]
    ):
        raise ValueError("Invalid or stale approval")
    return data


def authorize_review(
    name, examples, workspace, review_id, operator, scope, *, trial=None
):
    if scope not in ("promotion", "release", "revoked") or not operator.strip():
        raise ValueError("Invalid approval")
    target = store() / (check_name(name) + ".manifest.json")
    with file_lock(target):
        now = time.time()
        data = dict(
            scope=scope,
            review_id=review_id,
            operator=operator,
            auth_model="shared_hmac_key",
            independent_reviewers=False,
            issued=now,
            expires=now + 3600,
        )
        if scope != "revoked":
            report = review(name, examples, workspace, trial=trial)
            if not report["eligible"] or report["review_id"] != review_id:
                raise ValueError("Review failed or changed")
            if scope == "release":
                prior = _approval(name, "promotion", review_id)
                data.update(promotion=prior, expires=prior["expires"])
        if scope != "revoked":
            data.update(
                checks=report.get("checks", {}),
                binding=report["binding"],
                evidence=_digest(report.get("metrics", {})),
            )
        signed = dict(data=data, mac=_auth(data))
        path = _approval_path(name)
        _replace(path.parent / name / (_digest(signed) + ".json"), signed)
        _replace(path, signed)
        return data


def _stage(name, identity, blobs):
    revision = check_name(identity["revision"])
    folder = store() / "_versions" / name / revision
    if not folder.resolve().is_relative_to(store().resolve()):
        raise ValueError("Invalid version path")
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            stage = Path(tmp) / "stage"
            _copy(stage, name, blobs)
            stage.rename(folder)
    if (
        any(p.is_symlink() for p in artifacts(folder, name))
        or tuple(p.read_bytes() for p in artifacts(folder, name)) != blobs
    ):
        raise ValueError("Immutable version conflict")
    return _pointer(name, identity)


def _pointer(name, identity):
    revision = check_name(identity["revision"])
    meta, weights = artifacts(store() / "_versions" / name / revision, name)
    return dict(
        schema_version=2,
        name=name,
        revision_id=revision,
        weights_sha256=identity["weights"],
        meta_sha256=identity["meta"],
        weights_file=weights.relative_to(store()).as_posix(),
        meta_file=meta.relative_to(store()).as_posix(),
    )


def promote(name, revision, examples, workspace=None, *, trial=None):
    target = store() / (check_name(name) + ".manifest.json")
    with file_lock(target):
        old, new = _pair(name)
        if new[0]["revision"] != revision:
            raise ValueError("Stale candidate")
        report = review(name, examples, workspace, trial=trial)
        if not report["eligible"] or [old[0], new[0]] != [
            report["binding"][k] for k in ("champion", "candidate")
        ]:
            raise ValueError("Insufficient independent evaluation evidence")
        approval = _approval(name, "release", report["review_id"])
        journal = _approval_path(name).parent / name / _digest(approval)
        if (journal / "intent.json").exists():
            raise ValueError("Approval already used. Reconcile publication")
        if old[0]["revision"] == revision:
            raise ValueError("Candidate already active")
        if not old[0]["revision"].startswith("rev_"):
            raise ValueError("Champion requires a versioned rollback snapshot")
        _stage(name, *old)
        pointer = _pointer(name, new[0])
        receipt = dict(
            active=revision, previous=old[0]["revision"], review_id=report["review_id"]
        )
        _replace(journal / "intent.json", dict(**receipt, manifest=pointer))
        _stage(name, *new)
        if (
            _pair(name) != [old, new]
            or _approval(name, "release", report["review_id"]) != approval
        ):
            raise ValueError("Publication inputs changed")
        _replace(target, pointer)
        _replace(journal / "completed.json", receipt)
        return receipt


def publication(name):
    """Read-only crash reconciliation. Never automatically complete a switch."""
    path = _approval_path(name)
    target = store() / (name + ".manifest.json")
    current = json.loads(target.read_bytes()) if target.exists() else None
    transactions = []
    for intent in sorted((path.parent / name).glob("*/intent.json")):
        data = json.loads(intent.read_bytes())
        transactions.append(
            dict(
                review_id=data["review_id"],
                completed=intent.with_name("completed.json").exists(),
                active=data["manifest"] == current,
            )
        )
    return dict(transactions=transactions)
