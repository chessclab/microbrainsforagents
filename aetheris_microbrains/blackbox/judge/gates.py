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

    def evaluate(self, baseline: dict[str, float], candidate: dict[str, float]) -> GateDecision:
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
                reasons.append(f"gate {gate.name!r}: candidate metric {gate.metric!r} missing")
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
