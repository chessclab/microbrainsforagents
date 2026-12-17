"""Pinned, explicit transition data for offline experiments."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..blackbox.events import EventKind
from ..blackbox.log import EventLog
from ..blackbox.recorder import Recorder
from ..blackbox.store import BlobStore
from ..trajectory_lab import _rows
from .schemas import Episode, Transition


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        str_min_length=1,
        str_strip_whitespace=True,
    )
    version: Literal[1]
    env: str
    revision: str
    robot: str
    joints: list[str]
    state: list[str] = Field(min_length=1)
    units: list[str]
    actions: list[str] = Field(min_length=1)
    action_units: list[str]
    clock: str
    dt: float = Field(gt=0)
    policy: str
    semantics: Literal["simulator_input", "confirmed_applied"]

    @model_validator(mode="after")
    def axes(self):
        for names, units in (
            (self.state, self.units),
            (self.actions, self.action_units),
        ):
            if len(set(names)) != len(names) or len(names) != len(units):
                raise ValueError("ambiguous axes")
        if self.robot in ("franka_emika_panda", "unitree_go2"):
            n = 7 if self.robot == "franka_emika_panda" else 12
            if (
                len(self.joints) != n
                or self.state != [p + j for p in ("q.", "dq.") for j in self.joints]
                or self.units != ["rad"] * n + ["rad/s"] * n
                or self.actions != ["tau." + j for j in self.joints]
                or self.action_units != ["Nm"] * n
            ):
                raise ValueError("unsupported robot layout")
        if len(set(self.joints)) != len(self.joints):
            raise ValueError("duplicate joint")
        return self


class Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    contract: Contract
    episode: Episode
    source: str = Field(pattern="^[a-f0-9]{64}$")
    family: str = Field(min_length=1)
    count: int = Field(gt=0)

    @model_validator(mode="after")
    def check(self):
        c, ep = self.contract, self.episode
        if ep.env != c.env or not ep.episode_id.strip() or len(ep) != self.count:
            raise ValueError("episode identity or count")
        last = None
        for i, t in enumerate(ep.transitions):
            info = t.info
            stamp = info.get("time")
            if (
                "age" in info
                and (type(info["age"]) not in (int, float) or info["age"] < 0)
                or any(
                    key in info
                    for key in ("denied", "requested", "proposed", "unconfirmed")
                )
            ):
                raise ValueError("ambiguous action or age")
            if (
                type(info.get("step")) is not int
                or info["step"] != i
                or info.get("applied") != c.semantics
                or type(stamp) not in (int, float)
                or not math.isfinite(stamp)
            ):
                raise ValueError("missing step, timestamp or applied input")
            if last and (
                last.next_obs.vector != t.obs.vector
                or last.terminated
                or last.truncated
                or stamp <= last.info["time"]
                or not math.isclose(
                    stamp - last.info["time"], c.dt, abs_tol=1e-8, rel_tol=1e-5
                )
            ):
                raise ValueError("discontinuous episode")
            if (
                len(t.obs.vector) != len(c.state)
                or len(t.next_obs.vector) != len(c.state)
                or len(t.action.vector) != len(c.actions)
            ):
                raise ValueError("axis mismatch")
            last = t
        encode(self.model_dump())
        return self


def adjacent(path, contract, seed, family):
    """One complete R39 episode per file, with an explicit final observation."""
    path = Path(path)
    raw = path.read_bytes()
    with TemporaryDirectory() as temp:
        frozen = Path(temp) / ("snapshot" + path.suffix)
        frozen.write_bytes(raw)
        rows = list(
            _rows(
                frozen,
                optional=(
                    "episode_end",
                    "applied",
                    "reward",
                    "terminated",
                    "truncated",
                ),
            )
        )
    if len(rows) < 2 or rows[-1].get("episode_end") is not True:
        raise ValueError("missing final observation")
    identity = rows[0]["episode_index"]
    steps = []
    for i, row in enumerate(rows):
        if (
            type(identity) is not int
            or row["episode_index"] != identity
            or type(row["frame_index"]) is not int
            or row["frame_index"] != i
        ):
            raise ValueError("mixed or missing frames")
        if i == len(rows) - 1:
            break
        nxt = rows[i + 1]
        if (
            type(nxt["timestamp"]) not in (float, int)
            or type(row["timestamp"]) not in (float, int)
            or nxt["timestamp"] <= row["timestamp"]
            or row.get("episode_end")
            or row.get("applied") != contract.semantics
            or not math.isclose(
                nxt["timestamp"] - row["timestamp"],
                contract.dt,
                abs_tol=1e-8,
                rel_tol=1e-5,
            )
        ):
            raise ValueError("unconfirmed input or invalid clock")
        steps.append(
            Transition.model_validate(
                dict(
                    obs=dict(vector=row["observation.state"]),
                    action=dict(vector=row["action"]),
                    next_obs=dict(vector=nxt["observation.state"]),
                    reward=row.get("reward"),
                    terminated=row.get("terminated"),
                    truncated=row.get("truncated"),
                    info=dict(step=i, time=row["timestamp"], applied=row["applied"]),
                ),
                strict=True,
            )
        )
    return Record(
        contract=contract,
        source=digest(raw),
        family=family,
        count=len(steps),
        episode=Episode(
            env=contract.env, episode_id=str(identity), seed=seed, transitions=steps
        ),
    )


def parse(raw):
    records = [
        Record.model_validate_json(line, strict=True)
        for line in raw.splitlines()
        if line.strip()
    ]
    if len({r.episode.episode_id for r in records}) != len(records):
        raise ValueError("duplicate episode identity")
    if not records or any(r.contract != records[0].contract for r in records):
        raise ValueError("empty or incompatible dataset")
    return records


def summary(record, i):
    t = record.episode.transitions[i]
    return dict(
        subject=digest(
            encode([record.source, record.episode.episode_id, record.episode.seed])
        ),
        step=i,
        transition=digest(encode(t.model_dump())),
    )


def export(run, records, *, raw=False, model=None):
    data = b"\n".join(encode(r.model_dump()) for r in records)
    checked = parse(data)
    run = Path(run)
    run.mkdir(parents=True, exist_ok=False)
    with Recorder.open(
        run, agent="world", metadata=dict(dataset=digest(data), episodes=len(checked))
    ) as rec:
        for record in checked:
            refs = [rec.blob(encode(record.model_dump()))] if raw else []
            for i in range(record.count):
                payload = summary(record, i)
                if model is not None:
                    t = record.episode.transitions[i]
                    pred = model.predict(t.obs, t.action)
                    payload.update(
                        predicted=digest(encode(pred.next_state)),
                        observed=digest(encode(t.next_obs.vector)),
                        model=model.version,
                    )
                rec.record(EventKind.OBSERVATION, payload, refs=refs)
    return rec.run_id


def restore(run):
    run = Path(run)
    try:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"
            path.write_bytes((run / path.name).read_bytes())
            log = EventLog(path)
            log.verify()
            start, *events, end = log.iter_events()
        if (
            start.kind != EventKind.RUN_START
            or start.payload["agent"] != "world"
            or end.kind != EventKind.RUN_END
            or end.payload["status"] != "completed"
            or start.run_id
            != json.loads((run / "manifest.json").read_bytes())["run_id"]
        ):
            raise ValueError
        records = []
        seen = set()
        blobs = BlobStore(run / "blobs")
        i = 0
        while i < len(events):
            (ref,) = events[i].refs
            if len(ref) != 64 or any(x not in "0123456789abcdef" for x in ref):
                raise ValueError
            raw = blobs.get(ref)
            if digest(raw) != ref:
                raise ValueError
            record = Record.model_validate_json(raw, strict=True)
            if record.episode.episode_id in seen:
                raise ValueError
            seen.add(record.episode.episode_id)
            for j in range(record.count):
                event = events[i]
                if (
                    event.kind != EventKind.OBSERVATION
                    or event.refs != [ref]
                    or not summary(record, j).items() <= event.payload.items()
                    or event.run_id != start.run_id
                ):
                    raise ValueError
                i += 1
            records.append(record)
        data = b"\n".join(encode(r.model_dump()) for r in records)
        if (
            digest(data) != start.payload["dataset"]
            or len(records) != start.payload["episodes"]
        ):
            raise ValueError
        return start.run_id, parse(data)
    except Exception as exc:
        raise ValueError("unverified or incomplete world evidence") from exc


SPLITS = ("train", "calibration", "evaluation")


def load_split(path):
    path = Path(path)
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if manifest["primary"] != "episode_rmse_h10" or manifest["version"] != 1:
        raise ValueError("unsupported experiment")
    groups, seen, families = {}, set(), {}
    contract = None
    for name in SPLITS:
        item = manifest[name]
        data = (path.parent / item["path"]).read_bytes()
        if digest(data) != item["sha256"]:
            raise ValueError("split digest mismatch")
        groups[name] = parse(data)
        for r in groups[name]:
            contract = contract or r.contract
            ep = r.episode
            keys = {
                ("id", ep.episode_id),
                ("seed", ep.seed),
                (
                    "trajectory",
                    digest(
                        encode(
                            [
                                [t.obs.vector, t.action.vector, t.next_obs.vector]
                                for t in ep.transitions
                            ]
                        )
                    ),
                ),
            }
            if (
                contract != r.contract
                or seen & keys
                or families.setdefault(r.family, name) != name
            ):
                raise ValueError("split overlap or contract mismatch")
            seen.update(keys)
    return digest(raw), contract, groups


def save_split(path, groups, *, coverage=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    manifest = dict(version=1, primary="episode_rmse_h10")
    if coverage is not None:
        manifest["coverage"] = coverage
    for name in SPLITS:
        data = b"".join(encode(r.model_dump()) + b"\n" for r in groups[name])
        file = path / (name + ".jsonl")
        file.write_bytes(data)
        manifest[name] = dict(path=file.name, sha256=digest(data))
    file = path / "split.json"
    file.write_bytes(encode(manifest))
    load_split(file)
    return file
