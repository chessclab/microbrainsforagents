"""Offline profiling of locally generated diagnosis snapshots. No field data."""
import hashlib
import json
import math
import platform
import random
import sqlite3
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from time import perf_counter_ns

from . import __version__, r30, r30_shadow, r31

FORMATS = ("json", "compact", "zlib", "indexed")


def _compact(value):
    return json.dumps(value, separators=(",", ":")).encode()


def _encode(model, kind):
    if kind == "json":
        return json.dumps(model).encode()
    if kind == "compact":
        return _compact(model)
    if kind == "zlib":
        return zlib.compress(_compact(model))
    if kind != "indexed":
        raise ValueError("Unknown format")
    # Store each feature name once. Preserve insertion order and all float bits.
    meta = model.copy()
    index = {key: i for i, key in enumerate(meta["idf"])}
    chunks = []
    for field in ("examples", "weights"):
        vectors = meta[field]
        if field == "weights":
            vectors = [vectors[label] for label in meta["labels"]]
        sizes = []
        for vector in vectors:
            n = len(vector)
            dense = list(vector) == list(index)
            sizes.append(-1 if dense else n)
            if not dense:
                chunks.append(struct.pack(f"<{n}I", *(index[k] for k in vector)))
            chunks.append(struct.pack(f"<{n}d", *vector.values()))
        meta[field] = sizes
    header = _compact(meta)
    return struct.pack("<I", len(header)) + header + b"".join(chunks)


def _decode(blob, kind):
    if kind in ("json", "compact"):
        return json.loads(blob)
    if kind == "zlib":
        return json.loads(zlib.decompress(blob))
    if kind != "indexed":
        raise ValueError("Unknown format")
    offset = 4 + struct.unpack_from("<I", blob)[0]
    meta = json.loads(blob[4:offset])
    keys = list(meta["idf"])
    for field in ("examples", "weights"):
        vectors = []
        for size in meta[field]:
            names = keys
            if size != -1:
                ids = struct.unpack_from(f"<{size}I", blob, offset)
                offset += size * 4
                names = [keys[i] for i in ids]
            values = struct.unpack_from(f"<{len(names)}d", blob, offset)
            offset += len(names) * 8
            vectors.append(dict(zip(names, values)))
        meta[field] = vectors if field == "examples" else dict(zip(meta["labels"], vectors))
    if offset != len(blob):
        raise ValueError("Unexpected trailing bytes")
    return meta


def _structure(model):
    weights = model["weights"]
    return dict(
        field_bytes={k: len(json.dumps(v).encode()) for k, v in model.items()},
        vocabulary=len(model["idf"]),
        weight_entries=sum(map(len, weights.values())),
        zero_weights=sum(v == 0 for row in weights.values() for v in row.values()),
        dense_rows=sum(list(row) == list(model["idf"]) for row in weights.values()),
        example_entries=sum(map(len, model["examples"])),
        unused_for_ranking=["targets"],
    )


def _summary(values):
    ordered = sorted(values)
    return {f"p{q}": round(ordered[math.ceil(q * len(values) / 100) - 1], 4)
            for q in (50, 95)}


def _sample(path, kind, text, db_path, event):
    times = {}
    start = last = perf_counter_ns()

    def mark(stage):
        nonlocal last
        now = perf_counter_ns()
        times[stage] = (now - last) / 1e6
        last = now

    blob = path.read_bytes()
    mark("read")
    fingerprint = hashlib.sha256(blob).digest()
    mark("sha256")
    decoded = _decode(blob, kind)
    mark("decode")
    model, trial = r30_shadow.validate_snapshot(decoded)
    mark("validate")
    if not r30_shadow.matches_trial(trial):
        raise ValueError("Invalid reference")
    mark("baseline_reference")
    raw = r30.features(text)
    mark("features")
    ranked = r30.rank_features(model, raw, text_length=len(text))
    result = r30.decide(ranked, model["threshold"])
    mark("rank_decide")
    if hashlib.sha256(path.read_bytes()).digest() != fingerprint:
        raise ValueError("Snapshot changed")
    mark("reread_hash")
    db = sqlite3.connect(db_path, timeout=0.05)
    try:
        with db:
            db.execute("INSERT INTO observations VALUES(?,?,?,?,?)",
                       (event, model["revision"], model["architecture"],
                        result["prediction"], result["reason"]))
    finally:
        db.close()
    mark("sqlite")
    times["total"] = (last - start) / 1e6
    times["baseline_estimate"] = times["total"] - times["sha256"] - times["reread_hash"]
    return times, result


def _cold(path, kind, text, db_path, event):
    start = perf_counter_ns()
    proc = subprocess.run(
        [sys.executable, "-m", "aetheris_microbrains.r32_bench"],
        input=json.dumps([str(path), kind, text, str(db_path), event]),
        text=True, capture_output=True, check=True, timeout=60,
    )
    elapsed = (perf_counter_ns() - start) / 1e6
    times, result = json.loads(proc.stdout)
    times["process_total"] = elapsed
    return times, result


def _profile(root, model, cases, formats, repeats, rows, seed, cold, regression_size):
    trial = r30_shadow.make_trial(model["revision"], 0)
    snapshot = dict(model, trial=trial)
    reference = [r30.infer(model, text) for text in cases]
    stats = {}
    db_path = root / "events.sqlite"
    db = sqlite3.connect(db_path)
    try:
        db.execute("CREATE TABLE observations(event INTEGER PRIMARY KEY, rev, arch, label, reason)")
    finally:
        db.close()
    paths = {}
    for kind in formats:
        path = paths[kind] = root / kind
        blob = _encode(snapshot, kind)
        path.write_bytes(blob)
        restored = _decode(blob, kind)
        if _compact(restored) != _compact(snapshot):
            raise ValueError("Snapshot round trip mismatch")
        restored, _ = r30_shadow.validate_snapshot(restored)
        if [r30.infer(restored, text) for text in cases] != reference:
            raise ValueError("Prediction mismatch")
        stats[kind] = dict(bytes=len(blob), parity_cases=len(cases), warm=[], cold=[])

    rng = random.Random(seed)
    event = 0
    expected = []
    for phase, count, runner in (("cold", cold, _cold), ("warm", repeats, _sample)):
        for block in range(count):
            indices = rng.sample(range(regression_size), rows if phase == "warm" else 1)
            for i in indices:
                order = list(formats)
                rng.shuffle(order)
                for kind in order:
                    event += 1
                    timings, result = runner(paths[kind], kind, cases[i], db_path, event)
                    if result != reference[i]:
                        raise ValueError("Timed prediction mismatch")
                    expected.append((event, model["revision"], model["architecture"],
                                     result["prediction"], result["reason"]))
                    stats[kind][phase].append(timings)
    db = sqlite3.connect(db_path)
    try:
        if db.execute("SELECT * FROM observations ORDER BY event").fetchall() != expected:
            raise ValueError("Observation mismatch")
    finally:
        db.close()
    for entry in stats.values():
        for phase in ("warm", "cold"):
            samples = entry.pop(phase)
            entry[phase + "_ms"] = {
                k: _summary([s[k] for s in samples]) for k in samples[0]
            } if samples else None
    return dict(revision=model["revision"], structure=_structure(model), formats=stats,
                verified_writes=event)


def benchmark(mode="compare", repeats=3, rows=4, seed=32, cold=0):
    data = r30.dataset()
    parts = data[r31.DOMAIN]
    if (mode not in ("profile", "compare") or not 1 <= repeats <= 100
            or not 1 <= rows <= len(parts["test"]) or not 0 <= cold <= 100):
        raise ValueError("Invalid mode or sample count")
    formats = FORMATS if mode == "compare" else FORMATS[:1]
    stress, _ = r31.contrasts(data)
    cases = [row[0] for row in parts["test"] + stress]
    report = dict(schema_version=2, package_version=__version__,
                  protocol=r30_shadow.SHADOW_PROTOCOL_VERSION,
                  baseline_reference=r30_shadow.baseline_reference(),
                  implementation_sha256=r30.digest([
                      hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                      for m in (r30, r30_shadow, r31, sys.modules[__name__])
                  ]), mode=mode, seed=seed, repeats=repeats, rows=rows, cold=cold,
                  python=platform.python_version(), system=platform.system(),
                  cpu=platform.processor(), fixtures=r30.digest([parts["test"], stress]),
                  promotion_allowed=False, models={})
    with tempfile.TemporaryDirectory() as tmp:
        for arch in ("centroid", "linear"):
            root = Path(tmp) / arch
            root.mkdir()
            report["models"][arch] = _profile(
                root, r31.fit(parts, arch), cases, formats, repeats, rows, seed, cold, len(parts["test"])
            )
    return report


if __name__ == "__main__":
    path, kind, text, db_path, event = json.load(sys.stdin)
    print(json.dumps(_sample(Path(path), kind, text, db_path, event)))
