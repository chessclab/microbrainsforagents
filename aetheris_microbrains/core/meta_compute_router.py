"""Cost-aware metareasoning router on top of a deterministic safety core.

Research hypothesis (H1)
------------------------
A learned meta-router that picks *how much computation* (which reasoning tier)
to spend per task, based on task context and observed outcomes, reaches a
better quality/cost frontier than (a) always using the most expensive tier,
(b) a static rule ladder, and (c) random choice - **without increasing unsafe
passes**, because the deterministic safety gate runs first and cannot be
overridden by the router.

Design
------
* Rational metareasoning (Russell & Wefald 1991; Lieder & Griffiths 2017):
  choose the tier maximising  E[utility] = P(success | ctx, tier) * value - cost.
* P(success | ctx, tier) is a Beta posterior per (context, tier) cell, sampled
  with Thompson sampling (seeded, reproducible).
* Safety invariants (enforced in code, tested):
    1. gate ``deny``     -> no compute is spent, the router is never consulted.
    2. gate ``escalate`` -> the router is bypassed; the task goes to the
       configured escalation tier (default: ``human``).
    3. risk floors       -> for a given risk level the router may only choose
       tiers at or above the floor (e.g. high risk never gets ``local``).
  The router only decides *extra* reasoning effort for tasks the deterministic
  core already allowed. It cannot make anything less safe than the core.

Pure stdlib, so it can sit next to the stdlib core.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

DEFAULT_TIERS: Dict[str, float] = {  # tier -> relative cost (1.0 = biggest model)
    "local": 0.01,
    "specialist": 0.08,
    "ensemble": 0.30,
    "frontier": 1.00,
}
DEFAULT_RISK_FLOORS: Dict[str, str] = {"low": "local", "medium": "specialist", "high": "ensemble"}


@dataclass
class MetaDecision:
    action: str          # "deny" | "escalate" | "compute"
    tier: Optional[str]  # chosen tier when action == "compute"
    cost: float
    reason: str
    expected_success: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class MetaComputeRouter:
    def __init__(
        self,
        tiers: Optional[Mapping[str, float]] = None,
        *,
        value_of_success: float = 1.0,
        risk_floors: Optional[Mapping[str, str]] = None,
        escalation_tier: str = "human",
        prior: Tuple[float, float] = (1.0, 1.0),
        seed: int = 0,
        window: int = 20,
    ) -> None:
        self.tiers: Dict[str, float] = dict(tiers or DEFAULT_TIERS)
        self.order: Sequence[str] = sorted(self.tiers, key=self.tiers.__getitem__)
        self.value = float(value_of_success)
        self.risk_floors = dict(risk_floors or DEFAULT_RISK_FLOORS)
        for floor in self.risk_floors.values():
            if floor not in self.tiers:
                raise ValueError(f"risk floor {floor!r} is not a known tier")
        self.escalation_tier = escalation_tier
        self.prior = prior
        self.window = max(1, int(window))
        self._post: Dict[Tuple[str, str], list] = {}
        self._recent: Dict[Tuple[str, str], list] = {}
        self._ledger_cursors: Dict[Tuple[str, str], int] = {}
        self._rng = random.Random(seed)
        self.counts: Dict[str, int] = {"deny": 0, "escalate": 0, **{t: 0 for t in self.tiers}}
        self.spent = 0.0

    # ------------------------------------------------------------ internals
    def _cell(self, ctx: str, tier: str) -> list:
        return self._post.setdefault((ctx, tier), [self.prior[0], self.prior[1]])

    def allowed_tiers(self, risk: str) -> Sequence[str]:
        floor = self.risk_floors.get(risk, self.order[-1])  # unknown risk -> most capable only
        return self.order[self.order.index(floor):]

    def expected_success(self, ctx: str, tier: str) -> float:
        a, b = self._cell(ctx, tier)
        return a / (a + b)

    # ---------------------------------------------------------------- API
    def route(
        self,
        context: str,
        *,
        risk: str,
        gate_decision: str,
        explore: bool = True,
        min_tier: Optional[str] = None,
    ) -> MetaDecision:
        """``gate_decision`` is the deterministic core verdict: allow / deny / escalate."""
        if gate_decision == "deny":
            self.counts["deny"] += 1
            return MetaDecision("deny", None, 0.0, "deterministic_core_deny")
        if gate_decision != "allow":  # escalate or anything unknown -> fail closed
            self.counts["escalate"] += 1
            return MetaDecision("escalate", self.escalation_tier, 0.0, f"deterministic_core_{gate_decision}")

        candidates = list(self.allowed_tiers(risk))
        if min_tier is not None:
            if min_tier not in self.tiers:
                raise ValueError(f"unknown min_tier {min_tier!r}")
            min_idx = self.order.index(min_tier)
            candidates = [t for t in candidates if self.order.index(t) >= min_idx]
            if not candidates:
                candidates = [min_tier]

        best, best_u, best_p = None, float("-inf"), 0.0
        for tier in candidates:
            a, b = self._cell(context, tier)
            p = self._rng.betavariate(a, b) if explore else a / (a + b)
            u = p * self.value - self.tiers[tier]
            if u > best_u:
                best, best_u, best_p = tier, u, p
        if best is None:
            raise RuntimeError("No candidate compute tier available for selection")
        cost = self.tiers[best]
        self.counts[best] += 1
        self.spent += cost
        return MetaDecision("compute", best, cost, "max_expected_utility", best_p)

    def update(self, context: str, tier: str, success: bool) -> None:
        if tier not in self.tiers:
            return  # escalation / deny outcomes do not train the router
        cell = self._cell(context, tier)
        cell[0 if success else 1] += 1.0
        recent = self._recent.setdefault((context, tier), [])
        recent.append(bool(success))
        if len(recent) > self.window:
            del recent[0]

    def record_outcome(
        self,
        context: str,
        tier: str,
        success: bool,
        *,
        model_id: Optional[str] = None,
        host: str = "default",
        tool_cluster: str = "general",
        abstained: bool = False,
        abstain_reason: Optional[str] = None,
        tokens_saved: int = 0,
        latency_ms: float = 0.0,
        ledger_path: Optional[object] = None,
        session_id: str = "",
    ) -> Dict[str, object]:
        """Update posterior AND persist empirical outcome to economics_ledger."""
        self.update(context, tier, success)
        from .economics_ledger import record_router_outcome

        return record_router_outcome(
            model_id=model_id or tier,
            host=host,
            tool_cluster=f"{context}|{tool_cluster}",
            narrowed=(tier != self.order[-1]),
            abstained=abstained,
            abstain_reason=abstain_reason,
            starved=(not success),
            retried=(not success),
            tokens_saved=tokens_saved,
            latency_ms=latency_ms,
            session_id=session_id,
            ledger_path=ledger_path,
        )

    def sync_from_ledger(
        self,
        *,
        ledger_path: Optional[object] = None,
        session_id: Optional[str] = None,
        tier_map: Optional[Mapping[str, str]] = None,
    ) -> int:
        """Warm-start Beta posteriors from empirical `router_outcome` events."""
        from .economics_ledger import read_savings_events

        events = read_savings_events(ledger_path=ledger_path, session_id=session_id)
        cursor_key = (str(ledger_path or "<default>"), str(session_id or ""))
        start_idx = self._ledger_cursors.get(cursor_key, 0)
        if start_idx > len(events):
            start_idx = 0
        applied = 0
        for ev in events[start_idx:]:
            if ev.get("event_kind") != "router_outcome":
                continue
            raw_cluster = str(ev.get("tool_cluster") or "general")
            ctx = raw_cluster.split("|", 1)[0]
            model_id = str(ev.get("model_id") or "")
            tier = (tier_map or {}).get(model_id)
            if tier is None:
                if model_id in self.tiers:
                    tier = model_id
                else:
                    tier = self.order[-1] if not ev.get("narrowed", True) else self.order[0]
            if tier not in self.tiers:
                continue
            success = (
                not bool(ev.get("abstained"))
                and not bool(ev.get("starved"))
                and not bool(ev.get("retried"))
            )
            self.update(ctx, tier, success)
            applied += 1
        self._ledger_cursors[cursor_key] = len(events)
        return applied

    def drift_report(self, *, z_threshold: float = 2.0, min_samples: int = 5) -> Dict[str, Dict[str, object]]:
        """Flag (context, tier) cells whose recent outcomes deviate from the posterior.

        A binomial z-score compares the mean success rate of the last
        ``self.window`` outcomes with the all-time Beta posterior mean.  The
        posterior includes the window, so the score is conservative.  This is
        a monitoring heuristic, not a change-point proof.
        """
        import math

        flagged: Dict[str, Dict[str, object]] = {}
        for (ctx, tier), recent in sorted(self._recent.items()):
            n = len(recent)
            if n < max(2, int(min_samples)):
                continue
            a, b = self._cell(ctx, tier)
            p = a / (a + b)
            if not 0.0 < p < 1.0:
                continue
            rate = sum(recent) / n
            z = (rate - p) / math.sqrt(p * (1 - p) / n)
            if abs(z) >= z_threshold:
                flagged[f"{ctx}|{tier}"] = {
                    "context": ctx,
                    "tier": tier,
                    "posterior": round(p, 4),
                    "recent_rate": round(rate, 4),
                    "samples": n,
                    "z": round(z, 3),
                    "direction": "degrading" if z < 0 else "improving",
                }
        return flagged

    def policy_table(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for (ctx, tier), (a, b) in sorted(self._post.items()):
            out.setdefault(ctx, {})[tier] = round(a / (a + b), 3)
        return out

    def summary(self) -> Dict[str, object]:
        n = sum(self.counts.values()) or 1
        return {"decisions": n, "counts": dict(self.counts), "spent": round(self.spent, 3),
                "mean_cost": round(self.spent / n, 4)}


def static_ladder_tier(difficulty: int, risk: str, router: MetaComputeRouter) -> str:
    """Baseline: hand-written rule ladder (difficulty 0..3 -> tier), respecting risk floors."""
    allowed = list(router.allowed_tiers(risk))
    want = router.order[min(difficulty, len(router.order) - 1)]
    return want if want in allowed else allowed[0]


class MetaOrchestrator:
    """Unified closed-loop dispatcher: Safety Core -> MetaComputeRouter -> Executor -> Economics Ledger."""

    def __init__(
        self,
        router: MetaComputeRouter,
        executors: Mapping[str, Any],
        *,
        ledger_path: Optional[object] = None,
        host: str = "default",
    ) -> None:
        self.router = router
        self.executors: Dict[str, Any] = dict(executors)
        self.ledger_path = ledger_path
        self.host = str(host)

    def execute(
        self,
        context: str,
        *,
        risk: str,
        gate_decision: str,
        task: Any,
        verify_outcome: Any,
        explore: bool = True,
        model_ids: Optional[Mapping[str, str]] = None,
        session_id: str = "",
    ) -> Dict[str, Any]:
        import time

        decision = self.router.route(context, risk=risk, gate_decision=gate_decision, explore=explore)
        if decision.action != "compute" or decision.tier is None:
            return {
                "decision": decision.to_dict(),
                "executed": False,
                "output": None,
                "success": False,
                "latency_ms": 0.0,
            }

        fn = self.executors.get(decision.tier)
        if fn is None:
            raise KeyError(f"No executor registered for tier {decision.tier!r}")

        t0 = time.perf_counter()
        output = fn(task)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        success = bool(verify_outcome(output))

        if self.ledger_path is not None:
            self.router.record_outcome(
                context,
                decision.tier,
                success,
                model_id=(model_ids or {}).get(decision.tier, decision.tier),
                host=self.host,
                latency_ms=latency_ms,
                ledger_path=self.ledger_path,
                session_id=session_id,
            )
        else:
            self.router.update(context, decision.tier, success)

        return {
            "decision": decision.to_dict(),
            "executed": True,
            "output": output,
            "success": success,
            "latency_ms": round(latency_ms, 3),
        }
