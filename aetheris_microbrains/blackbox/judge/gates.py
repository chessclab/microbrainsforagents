"""Declarative gate graphs: no-regression and minimum-value checks.

Metrics are higher-is-better. A gate fails when the candidate metric is
missing, when it regressed by more than ``max_regression`` from the baseline, or
when it is below ``min_value``. A missing *baseline* metric only skips the
regression check (there is nothing to regress from); ``min_value`` still
applies.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field


class GateSpec(BaseModel):
    """One metric gate."""

    name: str
    metric: str
    max_regression: float = 0.0
    min_value: float | None = None


class GateDecision(BaseModel):
    """Outcome of evaluating a gate graph, with reasons and the inputs."""

    accepted: bool
    reasons: list[str] = Field(default_factory=list)
    baseline: dict[str, float] = Field(default_factory=dict)
    candidate: dict[str, float] = Field(default_factory=dict)


class GateGraph(BaseModel):
    """A set of gates; all of them must pass for the candidate to be accepted."""

    gates: list[GateSpec] = Field(default_factory=list)

    def evaluate(
        self, baseline: dict[str, float], candidate: dict[str, float]
    ) -> GateDecision:
        reasons: list[str] = []
        if not self.gates:
            return GateDecision(
                accepted=False,
                reasons=["no gates configured"],
                baseline=dict(baseline),
                candidate=dict(candidate),
            )

        for gate in self.gates:
            if gate.metric not in candidate:
                reasons.append(
                    f"gate {gate.name!r}: candidate metric {gate.metric!r} missing"
                )
                continue
            try:
                value = float(candidate[gate.metric])
            except (TypeError, ValueError):
                reasons.append(
                    f"gate {gate.name!r}: candidate metric {gate.metric!r} "
                    f"is not a number ({candidate[gate.metric]!r})"
                )
                continue
            if not math.isfinite(value):
                reasons.append(
                    f"gate {gate.name!r}: candidate metric {gate.metric!r} "
                    f"is not finite ({value!r})"
                )
                continue

            if gate.metric in baseline:
                try:
                    base = float(baseline[gate.metric])
                except (TypeError, ValueError):
                    base = math.nan
                if math.isfinite(base) and value < base - gate.max_regression:
                    reasons.append(
                        f"gate {gate.name!r}: {gate.metric}={value:g} regressed beyond "
                        f"{gate.max_regression:g} from baseline {base:g}"
                    )

            if gate.min_value is not None and value < gate.min_value:
                reasons.append(
                    f"gate {gate.name!r}: {gate.metric}={value:g} "
                    f"below min_value {gate.min_value:g}"
                )

        return GateDecision(
            accepted=not reasons,
            reasons=reasons,
            baseline=dict(baseline),
            candidate=dict(candidate),
        )


def compare_metrics(profile, baseline, candidate):
    """Report-only v2 uses {metric: {value, unit}}. Legacy scores remain scalars."""
    if type(profile) is not dict:
        raise ValueError("invalid gate profile")
    version = profile.get("version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unknown gate version")
    if version == 1:
        result = GateGraph.model_validate(profile).evaluate(baseline, candidate)
        return dict(version=1, convention="higher", **result.model_dump())

    def number(x):
        return type(x) in (float, int) and abs(x) <= 1.7976931348623157e308

    rules = profile.get("gates")
    if set(profile) != {"version", "gates"} or not isinstance(rules, list) or not rules:
        raise ValueError("empty or invalid gate profile")
    results = {}
    required = {"id", "metric", "unit", "direction", "relative", "tolerance"}
    for rule in rules:
        if (
            type(rule) is not dict
            or not required <= rule.keys()
            or rule.keys() - required - {"floor", "ceiling"}
            or not all(
                isinstance(rule[k], str) and rule[k].strip()
                for k in ("id", "metric", "unit")
            )
            or rule["id"] in results
            or rule["direction"] not in ("higher", "lower")
            or type(rule["relative"]) is not bool
            or any(
                not number(rule[k])
                for k in ("tolerance", "floor", "ceiling")
                if k in rule
            )
            or rule["tolerance"] < 0
            or rule.get("floor", -math.inf) > rule.get("ceiling", math.inf)
            or not rule["relative"]
            and (rule["tolerance"] or not {"floor", "ceiling"} & rule.keys())
        ):
            raise ValueError("invalid or duplicate metric rule")

        def value(data):
            point = data.get(rule["metric"]) if isinstance(data, dict) else None
            if (
                not isinstance(point, dict)
                or point.get("unit") != rule["unit"]
                or not number(point.get("value"))
            ):
                raise ValueError("missing or invalid measurement")
            return point["value"]

        try:
            score = value(candidate)
            base = value(baseline) if rule["relative"] else None
        except ValueError:
            results[rule["id"]] = dict(status="invalid")
            continue
        bad = not rule.get("floor", -math.inf) <= score <= rule.get("ceiling", math.inf)
        if base is not None:
            from decimal import Decimal

            a, b = Decimal(str(base)), Decimal(str(score))
            bad |= (a - b if rule["direction"] == "higher" else b - a) > Decimal(
                str(rule["tolerance"])
            )
        results[rule["id"]] = dict(
            status="regression" if bad else "passed", baseline=base, candidate=score
        )
    return dict(
        version=2,
        rules=results,
        accepted=all(r["status"] == "passed" for r in results.values()),
    )


def paired_profile(values, baseline, directions):
    """Each direction entry declares the comparison direction and unit."""
    gates = [
        dict(id=k, metric=k, direction=d, unit=u, relative=True, tolerance=0)
        for k, (d, u) in directions.items()
    ]

    def points(row):
        return {k: dict(value=row.get(k), unit=u) for k, (_, u) in directions.items()}

    return compare_metrics(
        dict(version=2, gates=gates), points(baseline), points(values)
    )
