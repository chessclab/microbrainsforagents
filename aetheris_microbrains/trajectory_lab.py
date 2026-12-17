"""Streaming offline trajectory inspection. Never interprets actions as robot commands."""
import hashlib
import json
import math
import re
from pathlib import Path

FIELDS = ("episode_index", "frame_index", "timestamp", "observation.state", "action")


def _rows(path, *, optional=()):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)
        return
    if path.suffix != ".parquet":
        raise ValueError("Expected a JSONL file, Parquet file or LeRobot dataset directory")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ValueError("Parquet input requires the optional pyarrow package") from exc
    reader = pq.ParquetFile(path)
    try:
        for batch in reader.iter_batches(columns=list(FIELDS) + [key for key in optional if key in reader.schema_arrow.names], batch_size=512):
            yield from batch.to_pylist()
    finally:
        reader.close()


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _natural_key(path):
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in re.split(r"(\d+)", str(path))
    )


def inspect_trajectory(source):
    root = Path(source)
    metadata = {}
    if root.is_dir():
        metadata = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
        if metadata.get("codebase_version") != "v3.0":
            raise ValueError("Expected LeRobot v3.0 metadata")
        files = sorted((root / "data").glob("chunk-*/*.parquet"), key=_natural_key)
    else:
        files = [root]
    digest = hashlib.sha256()
    sizes = {}
    previous = None
    peak_delta = 0.0
    episodes = frames = 0
    for path in files:
        for row in _rows(path):
            frames += 1
            if not isinstance(row, dict):
                raise ValueError(f"Row {frames}: expected object")
            missing = set(FIELDS).difference(row)
            if missing:
                raise ValueError(f"Row {frames}: missing {sorted(missing)}")
            episode, frame, stamp, state, action = (row[k] for k in FIELDS)
            if (type(episode) is not int or episode < 0 or type(frame) is not int
                    or not _number(stamp) or stamp < 0):
                raise ValueError(f"Row {frames}: invalid episode, frame or timestamp")
            for key, vector in zip(FIELDS[3:], (state, action)):
                if not isinstance(vector, list) or not vector or not all(map(_number, vector)):
                    raise ValueError(f"Row {frames}: invalid {key}")
                shape = metadata.get("features", {}).get(key, {}).get("shape", [len(vector)])
                if shape != [len(vector)] or sizes.setdefault(key, len(vector)) != len(vector):
                    raise ValueError(f"Row {frames}: inconsistent {key} shape")
            if previous is None or episode != previous[0]:
                if frame != 0 or (previous and episode <= previous[0]):
                    raise ValueError(f"Row {frames}: invalid episode boundary")
                episodes += 1
            else:
                if frame != previous[1] + 1 or stamp <= previous[2]:
                    raise ValueError(f"Row {frames}: non-monotone time or missing frame")
                peak_delta = max(peak_delta, max(abs(x - y) for x, y in zip(action, previous[3])))
            previous = (episode, frame, stamp, action)
            normalized = [episode, frame, float(stamp), list(map(float, state)), list(map(float, action))]
            digest.update(json.dumps(normalized, separators=(",", ":"), allow_nan=False).encode() + b"\n")
    if not frames or metadata.get("total_frames", frames) != frames or metadata.get("total_episodes", episodes) != episodes:
        raise ValueError("Empty trajectory or metadata count mismatch")
    return dict(schema="trajectory/1", mode="open_loop", frames=frames, episodes=episodes,
                dimensions=sizes, maximum_action_delta=peak_delta, sha256=digest.hexdigest(),
                actuator_output=False, physical_safety_assessed=False)
