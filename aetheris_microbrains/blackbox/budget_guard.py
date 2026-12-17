"""Pre-flight budget & retry circuit-breaker over :class:`BudgetLedger` and :class:`FailureDB`."""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

from .budget import BudgetLedger
from .events import Actor, EventKind
from .failuredb import FailureDB
from .recorder import Recorder

__all__ = [
    "BudgetExceededError",
    "BudgetGuard",
    "BudgetPolicy",
    "GuardDecision",
]


class BudgetPolicy(BaseModel):
    """Hard caps enforced before the next agent step or sandbox execution."""

    max_usd: float | None = None
    max_tokens: float | None = None
    max_wall_s: float | None = None
    max_retries_per_signature: int | None = None


class GuardDecision(BaseModel):
    """Outcome of a pre-flight budget and failure-memory check."""

    allowed: bool
    reason: str
    breaches: list[str] = Field(default_factory=list)
    current_spend: dict[str, float] = Field(default_factory=dict)


class BudgetExceededError(RuntimeError):
    """Raised by :meth:`BudgetGuard.enforce` when a policy limit is breached."""

    def __init__(self, decision: GuardDecision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


class BudgetGuard:
    """Fail-closed circuit-breaker checked prior to expensive or risky steps."""

    def __init__(
        self,
        ledger: BudgetLedger,
        policy: BudgetPolicy,
        *,
        failure_db: FailureDB | None = None,
    ) -> None:
        self.ledger = ledger
        self.policy = policy
        self.failure_db = failure_db

    def check(
        self,
        run_id: str,
        *,
        next_usd: float = 0.0,
        next_tokens: float = 0.0,
        next_wall_s: float = 0.0,
        failure_signature: str | None = None,
        proposed_fix: str | None = None,
    ) -> GuardDecision:
        """Evaluate whether ``run_id`` is allowed to proceed with the next step."""
        report = self.ledger.spend_report(run_id).get(run_id, {})
        current_usd = float(report.get("usd", 0.0))
        current_tokens = float(report.get("tokens", 0.0))
        current_wall_s = float(report.get("seconds", 0.0))
        current_spend = {
            "usd": current_usd,
            "tokens": current_tokens,
            "seconds": current_wall_s,
        }

        breaches: list[str] = []

        checks = (
            ("usd", current_usd, next_usd, self.policy.max_usd),
            ("tokens", current_tokens, next_tokens, self.policy.max_tokens),
            ("seconds", current_wall_s, next_wall_s, self.policy.max_wall_s),
        )
        for unit, current, delta, limit in checks:
            if not math.isfinite(delta) or delta < 0:
                breaches.append(f"invalid projected {unit} delta: {delta}")
                continue
            if limit is not None and (current + delta) > limit:
                breaches.append(
                    f"{unit} cap exceeded: {current + delta:.4g} > {limit:.4g}"
                )

        if failure_signature is not None and self.failure_db is not None:
            if proposed_fix is not None and self.failure_db.has_fix_already_failed(
                failure_signature, proposed_fix
            ):
                breaches.append(
                    f"proposed fix already failed for signature {failure_signature[:12]}"
                )
            if self.policy.max_retries_per_signature is not None:
                record = self.failure_db.lookup(failure_signature)
                if record is not None:
                    unsuccessful = sum(
                        1 for attempt in record.fix_attempts if attempt.outcome != "succeeded"
                    )
                    if unsuccessful >= self.policy.max_retries_per_signature:
                        breaches.append(
                            f"retry cap exceeded for {failure_signature[:12]}: "
                            f"{unsuccessful} >= {self.policy.max_retries_per_signature}"
                        )

        if breaches:
            return GuardDecision(
                allowed=False,
                reason="; ".join(breaches),
                breaches=breaches,
                current_spend=current_spend,
            )
        return GuardDecision(
            allowed=True,
            reason="within budget",
            breaches=[],
            current_spend=current_spend,
        )

    def enforce(
        self,
        run_id: str,
        *,
        recorder: Recorder | None = None,
        next_usd: float = 0.0,
        next_tokens: float = 0.0,
        next_wall_s: float = 0.0,
        failure_signature: str | None = None,
        proposed_fix: str | None = None,
    ) -> GuardDecision:
        """Check policy and fail closed by recording a decision and raising on breach."""
        decision = self.check(
            run_id,
            next_usd=next_usd,
            next_tokens=next_tokens,
            next_wall_s=next_wall_s,
            failure_signature=failure_signature,
            proposed_fix=proposed_fix,
        )
        if not decision.allowed:
            if recorder is not None:
                recorder.record(
                    EventKind.GATE_DECISION,
                    {
                        "decision": "reject",
                        "reason": "budget_exceeded",
                        "detail": decision.reason,
                        "breaches": decision.breaches,
                        "current_spend": decision.current_spend,
                    },
                    actor=Actor.JUDGE,
                )
            raise BudgetExceededError(decision)
        return decision
