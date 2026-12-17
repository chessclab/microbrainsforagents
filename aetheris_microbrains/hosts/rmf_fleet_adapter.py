"""Open-RMF-style fleet bidding, task assignment and traffic deconfliction.

Pure-stdlib reference logic for the fleet adapter surface: robots bid on
tasks, infeasible bids are explicit (battery reserve, missing capability,
deadline unreachable), assignments are deterministic, and path conflicts are
detected and resolved by priority instead of silently ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

Point = Tuple[float, float]


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _path_length(points: Sequence[Point]) -> float:
    return sum(_dist(points[i], points[i + 1]) for i in range(len(points) - 1))


@dataclass(frozen=True)
class RobotState:
    name: str
    position: Point
    battery_pct: float = 100.0
    capabilities: Set[str] = field(default_factory=set)
    available: bool = True
    max_speed: float = 1.0

    def __post_init__(self) -> None:
        if self.max_speed <= 0:
            raise ValueError("max_speed must be positive")
        object.__setattr__(self, "capabilities", set(self.capabilities))


@dataclass(frozen=True)
class FleetTask:
    task_id: str
    pickup: Point
    dropoff: Point
    required_capabilities: Set[str] = field(default_factory=set)
    priority: int = 0
    deadline_s: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_capabilities", set(self.required_capabilities))


@dataclass(frozen=True)
class Bid:
    robot: str
    task_id: str
    feasible: bool
    cost: float
    reasons: Tuple[str, ...] = ()


def bid(task: FleetTask, robot: RobotState, *, reserve_battery: float = 20.0) -> Bid:
    """Compute one robot's bid; infeasibility is explicit and fail-closed."""
    reasons: List[str] = []
    if not robot.available:
        reasons.append("robot unavailable")
    if robot.battery_pct < reserve_battery:
        reasons.append(f"battery {robot.battery_pct:.0f}% below reserve {reserve_battery:.0f}%")
    missing = task.required_capabilities - robot.capabilities
    if missing:
        reasons.append("missing capabilities: " + ",".join(sorted(missing)))
    distance = _dist(robot.position, task.pickup) + _dist(task.pickup, task.dropoff)
    travel_s = distance / robot.max_speed
    if task.deadline_s is not None and travel_s > task.deadline_s:
        reasons.append(f"deadline unreachable ({travel_s:.1f}s > {task.deadline_s:.1f}s)")
    battery_penalty = max(0.0, (100.0 - robot.battery_pct)) / 100.0
    cost = round(travel_s + battery_penalty, 4)
    return Bid(robot=robot.name, task_id=task.task_id, feasible=not reasons, cost=cost, reasons=tuple(reasons))


@dataclass
class AssignmentResult:
    assignments: Dict[str, str] = field(default_factory=dict)  # task_id -> robot
    unassigned: List[str] = field(default_factory=list)
    rejected_bids: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "assignments": dict(self.assignments),
            "unassigned": list(self.unassigned),
            "rejected_bids": {k: list(v) for k, v in self.rejected_bids.items()},
        }


def award(tasks: Iterable[FleetTask], robots: Iterable[RobotState]) -> AssignmentResult:
    """Greedy deterministic auction: highest priority first, then lowest cost."""
    robot_list = list(robots)
    ordered = sorted(tasks, key=lambda t: (-t.priority, t.task_id))
    result = AssignmentResult()
    used: Set[str] = set()
    for task in ordered:
        candidates = [b for b in (bid(task, r) for r in robot_list) if b.feasible and b.robot not in used]
        rejected = [f"{b.robot}: {'; '.join(b.reasons)}" for b in (bid(task, r) for r in robot_list) if not b.feasible]
        if rejected:
            result.rejected_bids[task.task_id] = rejected
        if not candidates:
            result.unassigned.append(task.task_id)
            continue
        best = min(candidates, key=lambda b: (b.cost, b.robot))
        result.assignments[task.task_id] = best.robot
        used.add(best.robot)
    return result


@dataclass(frozen=True)
class Conflict:
    robot_a: str
    robot_b: str
    step: int
    distance: float


def deconflict(
    paths: Mapping[str, Sequence[Point]],
    *,
    min_separation: float = 0.5,
) -> List[Conflict]:
    """Detect same-time-step proximity conflicts between robot paths."""
    names = sorted(paths)
    conflicts: List[Conflict] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            pa, pb = paths[a], paths[b]
            for step in range(min(len(pa), len(pb))):
                d = _dist(pa[step], pb[step])
                if d < min_separation:
                    conflicts.append(Conflict(a, b, step, round(d, 4)))
    return conflicts


@dataclass(frozen=True)
class Delay:
    robot: str
    steps: int
    reason: str


def resolve_conflicts(
    conflicts: Sequence[Conflict],
    priorities: Mapping[str, int],
) -> List[Delay]:
    """Delay the lower-priority robot in each conflict (higher int = higher priority)."""
    delays: Dict[str, int] = {}
    reasons: Dict[str, List[str]] = {}
    for c in conflicts:
        pa = int(priorities.get(c.robot_a, 0))
        pb = int(priorities.get(c.robot_b, 0))
        loser = c.robot_a if (pa, c.robot_a) <= (pb, c.robot_b) else c.robot_b
        winner = c.robot_b if loser == c.robot_a else c.robot_a
        delays[loser] = max(delays.get(loser, 0), 1)
        reasons.setdefault(loser, []).append(f"yield to {winner} at step {c.step}")
    return [
        Delay(robot=r, steps=delays[r], reason="; ".join(reasons[r]))
        for r in sorted(delays)
    ]


def replay_corridor(scenario):
    """Read-only single-door reservation replay. Telemetry never grants ownership."""
    if scenario.get("event_schema") != "corridor/1":
        raise ValueError("Unsupported fleet event schema")
    names = [robot["name"] for robot in scenario["robots"]]
    if (len(names) < 2 or not all(isinstance(n, str) and n for n in names)
            or len(set(names)) != len(names)):
        raise ValueError("Expected distinct robot names")
    events = scenario["events"]
    age = scenario.get("max_age_s")
    if type(age) not in (int, float) or not math.isfinite(age) or age <= 0:
        raise ValueError("Expected positive finite max_age_s")
    if not isinstance(events, list) or not events:
        raise ValueError("Expected nonempty events")
    telemetry = {}
    door = None
    owner = None
    reserved_at = None
    seen = set()
    last_time = -1
    trace = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Expected fleet event object")
        now, kind, ident = event["time_s"], event["kind"], event["id"]
        if (type(now) not in (int, float) or not math.isfinite(now) or now < 0
                or now < last_time or not isinstance(ident, str) or not ident):
            raise ValueError("Invalid event time or identifier")
        last_time = now
        robot = event.get("robot")
        if kind != "door" and robot not in names:
            raise ValueError("Unknown robot")
        if kind not in ("door", "telemetry", "request", "release"):
            raise ValueError("Unknown fleet event")
        if ident in seen:
            reason = "duplicate"
        elif kind in ("door", "telemetry"):
            stamp = event["observed_s"]
            if type(stamp) not in (float, int) or not math.isfinite(stamp) or not 0 <= stamp <= now:
                raise ValueError("Invalid observation time")
            value = event["open" if kind == "door" else "inside"]
            if type(value) is not bool:
                raise ValueError("Expected boolean observation")
            prior = door if kind == "door" else telemetry.get(robot)
            if prior and stamp <= prior[0]:
                reason = "out_of_order"
            else:
                if kind == "door":
                    door = (stamp, value)
                else:
                    telemetry[robot] = (stamp, value)
                reason = "observed"
        elif any(n not in telemetry or now - telemetry[n][0] > age for n in names):
            reason = "uncertain_occupancy"
        elif kind == "release":
            if owner != robot or telemetry[robot][1] or telemetry[robot][0] <= reserved_at:
                reason = "release_denied"
            else:
                owner = None
                reason = "released"
        elif not door or now - door[0] > age or not door[1]:
            reason = "door_unavailable"
        elif owner is not None or any(value for _, value in telemetry.values()):
            reason = "reserved_or_occupied"
        else:
            owner = robot
            reserved_at = now
            reason = "reserved"
        seen.add(ident)
        trace.append(dict(id=ident, time_s=now, reason=reason, owner=owner))
    return dict(schema="corridor/1", events=trace, final_owner=owner, dispatch=False)
