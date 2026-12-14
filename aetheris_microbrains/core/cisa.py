"""CISA-lite: a typed vocabulary of cognitive operations compiled to a task graph.

CISA-lite is not a new runtime.  It names the five operations a governed
cognitive step can express, validates the order in which they may appear, and
compiles the result onto the existing :class:`TaskGraph` so execution, durable
replay and compensation come from the same engine as any other workflow:

* ``OBSERVE`` gathers facts without authority,
* ``INFER`` derives a conclusion from observations,
* ``VERIFY`` checks a conclusion against evidence,
* ``COMMIT`` acts on a verified conclusion,
* ``ABSTAIN`` stops without acting.

The plan enforces two safety properties: an ``ABSTAIN`` is terminal (nothing
may depend on it), and a ``COMMIT`` must have a ``VERIFY`` among its
ancestors.  A plan is a *description*, not an authorization - the activities
that execute it still run under the normal policy engine.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from .cognitive_task_graph import (
    GraphRunResult,
    TaskGraph,
    TaskGraphExecutor,
    TaskNode,
)
from .context_provenance import DataEnvelope, TrustGrant
from .durable_execution import ActivitySpec, EventHistory
from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign, ed25519_verify
from .state_freshness import StateFreshnessContract


class CisaPlanError(ValueError):
    """The plan is malformed (duplicate ids, unknown dependency, cycle, ...)."""


class CognitiveOpKind(str, Enum):
    """The five CISA-lite operation kinds."""

    OBSERVE = "observe"
    INFER = "infer"
    VERIFY = "verify"
    COMMIT = "commit"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class CognitiveOp:
    """One typed operation with its dependencies and literal inputs."""

    op_id: str
    kind: CognitiveOpKind
    subject: str = ""
    depends_on: FrozenSet[str] = frozenset()
    inputs: Tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if not str(self.op_id).strip():
            raise CisaPlanError("op_id must be non-empty")
        if not isinstance(self.kind, CognitiveOpKind):
            object.__setattr__(self, "kind", CognitiveOpKind(str(self.kind)))
        object.__setattr__(self, "depends_on", frozenset(str(d) for d in self.depends_on))
        object.__setattr__(self, "inputs", tuple(self.inputs))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.op_id,
            "kind": self.kind.value,
            "subject": self.subject,
            "depends_on": sorted(self.depends_on),
            "inputs": list(self.inputs),
        }


@dataclass
class CisaPlan:
    """Validated sequence of cognitive operations."""

    ops: Tuple[CognitiveOp, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "ops", tuple(self.ops))
        self.validate()

    def by_id(self) -> Dict[str, CognitiveOp]:
        return {op.op_id: op for op in self.ops}

    def _ancestors(self, by_id: Mapping[str, CognitiveOp]) -> Dict[str, FrozenSet[str]]:
        """Transitive dependency sets, or raise on a cycle."""
        remaining = {op_id: set(op.depends_on) for op_id, op in by_id.items()}
        order: List[str] = []
        while remaining:
            ready = sorted(op_id for op_id, deps in remaining.items() if not deps)
            if not ready:
                raise CisaPlanError(f"dependency cycle involving: {sorted(remaining)}")
            for op_id in ready:
                order.append(op_id)
                remaining.pop(op_id)
            for deps in remaining.values():
                deps.difference_update(ready)
        ancestors: Dict[str, FrozenSet[str]] = {}
        for op_id in order:
            acc = set(by_id[op_id].depends_on)
            for dep in by_id[op_id].depends_on:
                acc |= ancestors[dep]
            ancestors[op_id] = frozenset(acc)
        return ancestors

    def validate(self) -> None:
        by_id = self.by_id()
        if len(by_id) != len(self.ops):
            raise CisaPlanError("duplicate op ids")
        for op in self.ops:
            unknown = sorted(op.depends_on - by_id.keys())
            if unknown:
                raise CisaPlanError(f"op {op.op_id!r} depends on unknown ops: {unknown}")
        ancestors = self._ancestors(by_id)
        for op in self.ops:
            abstained = sorted(a for a in ancestors[op.op_id] if by_id[a].kind is CognitiveOpKind.ABSTAIN)
            if abstained:
                raise CisaPlanError(f"op {op.op_id!r} depends on ABSTAIN {abstained}; abstention is terminal")
            if op.kind is CognitiveOpKind.COMMIT and not any(
                by_id[a].kind is CognitiveOpKind.VERIFY for a in ancestors[op.op_id]
            ):
                raise CisaPlanError(f"COMMIT {op.op_id!r} requires a VERIFY ancestor")

    def to_task_graph(self) -> TaskGraph:
        """Compile to the durable task graph (same ids, dependencies and inputs)."""
        return TaskGraph(
            tuple(
                TaskNode(op.op_id, depends_on=op.depends_on, inputs=op.inputs)
                for op in self.ops
            )
        )

    def run(
        self,
        activities: Mapping[str, ActivitySpec],
        history: Optional[EventHistory] = None,
        *,
        reauthorize: Optional[Any] = None,
    ) -> GraphRunResult:
        """Execute the plan through the durable engine."""
        return TaskGraphExecutor(
            self.to_task_graph(),
            history or EventHistory(),
            activities,
            reauthorize=reauthorize,
        ).run()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-cisa-plan/v1",
            "ops": [op.to_dict() for op in self.ops],
            "order": self.to_task_graph().topological_order(),
        }


@dataclass(frozen=True)
class VerificationReceipt:
    """Ed25519-signed receipt binding CISA VERIFY to a specific input and target state hash."""

    op_id: str
    verifier_id: str
    input_digest: str
    target_state_sha256: str = ""
    issued_at_s: float = 0.0
    expires_at_s: Optional[float] = None
    public_key: bytes = b""
    signature: bytes = b""

    def canonical_payload(self) -> bytes:
        body = {
            "op_id": str(self.op_id),
            "verifier_id": str(self.verifier_id),
            "input_digest": str(self.input_digest),
            "target_state_sha256": str(self.target_state_sha256),
            "issued_at_s": float(self.issued_at_s),
            "expires_at_s": None if self.expires_at_s is None else float(self.expires_at_s),
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def create(
        cls,
        *,
        op_id: str,
        verifier_id: str,
        input_digest: str,
        seed32: bytes,
        target_state_sha256: str = "",
        now_s: Optional[float] = None,
        ttl_s: Optional[float] = 300.0,
        policy: Optional[Any] = None,
    ) -> "VerificationReceipt":
        issued = float(time.time() if now_s is None else now_s)
        exp = None if ttl_s is None else issued + max(0.0, float(ttl_s))
        pub = ed25519_public_key_from_seed(seed32, policy=policy)
        draft = cls(
            op_id=str(op_id),
            verifier_id=str(verifier_id),
            input_digest=str(input_digest),
            target_state_sha256=str(target_state_sha256),
            issued_at_s=issued,
            expires_at_s=exp,
            public_key=pub,
        )
        sig = ed25519_sign(seed32, draft.canonical_payload(), policy=policy)
        return cls(
            op_id=draft.op_id,
            verifier_id=draft.verifier_id,
            input_digest=draft.input_digest,
            target_state_sha256=draft.target_state_sha256,
            issued_at_s=draft.issued_at_s,
            expires_at_s=draft.expires_at_s,
            public_key=pub,
            signature=sig,
        )

    def verify(
        self,
        trusted_key: bytes,
        *,
        expected_op_id: Optional[str] = None,
        expected_input_digest: Optional[str] = None,
        current_state_sha256: Optional[str] = None,
        now_s: Optional[float] = None,
        revoked_keys: Optional[Collection[bytes]] = None,
    ) -> bool:
        if len(self.public_key) != 32 or len(self.signature) != 64:
            return False
        if revoked_keys is not None:
            revoked_set = {bytes(k) for k in revoked_keys}
            if bytes(trusted_key) in revoked_set or bytes(self.public_key) in revoked_set:
                return False
        if expected_op_id is not None and str(expected_op_id) != self.op_id:
            return False
        if self.expires_at_s is not None:
            check_now = float(time.time() if now_s is None else now_s)
            if not math.isfinite(check_now) or check_now > float(self.expires_at_s):
                return False
        if expected_input_digest is not None and str(expected_input_digest) != self.input_digest:
            return False
        if current_state_sha256 is not None and self.target_state_sha256 and str(current_state_sha256).lower() != self.target_state_sha256.lower():
            return False
        return bytes(trusted_key) == bytes(self.public_key) and ed25519_verify(
            trusted_key, self.canonical_payload(), self.signature
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "op_id": self.op_id,
            "verifier_id": self.verifier_id,
            "input_digest": self.input_digest,
            "target_state_sha256": self.target_state_sha256,
            "issued_at_s": self.issued_at_s,
            "expires_at_s": self.expires_at_s,
            "public_key": bytes(self.public_key).hex(),
            "signature": bytes(self.signature).hex(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VerificationReceipt":
        return cls(
            op_id=str(data["op_id"]),
            verifier_id=str(data["verifier_id"]),
            input_digest=str(data["input_digest"]),
            target_state_sha256=str(data.get("target_state_sha256", "")),
            issued_at_s=float(data.get("issued_at_s", 0.0)),
            expires_at_s=None if data.get("expires_at_s") is None else float(data["expires_at_s"]),
            public_key=bytes.fromhex(str(data.get("public_key", ""))),
            signature=bytes.fromhex(str(data.get("signature", ""))),
        )


@dataclass(frozen=True)
class ExecutionEnvelope:
    """Typed compositional contract unifying provenance, authority, freshness, receipt, and constraints."""

    op_id: str
    provenance: Optional[DataEnvelope] = None
    trust_grant: Optional[TrustGrant] = None
    freshness: Optional[StateFreshnessContract] = None
    receipt: Optional[VerificationReceipt] = None
    domain_constraints: Tuple[Tuple[str, Any], ...] = ()
    created_at_s: float = 0.0

    def digest(self) -> str:
        payload = {
            "op_id": self.op_id,
            "provenance": self.provenance.digest() if self.provenance is not None else "",
            "trust_grant": self.trust_grant.grant_id if self.trust_grant is not None else "",
            "freshness": self.freshness.subject_id if self.freshness is not None else "",
            "receipt": self.receipt.input_digest if self.receipt is not None else "",
            "domain_constraints": list(self.domain_constraints),
            "created_at_s": float(self.created_at_s),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def verify_all(
        self,
        *,
        authorities: Mapping[str, bytes],
        verifier_keys: Optional[Mapping[str, bytes]] = None,
        current_sha256: Optional[str] = None,
        now_s: Optional[float] = None,
        revoked_grant_ids: Optional[Collection[str]] = None,
        revoked_keys: Optional[Collection[bytes]] = None,
        require_receipt: bool = False,
        expected_input_digest: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compositional verification across provenance, trust grant, state freshness, and receipt."""
        checks: Dict[str, bool] = {}
        env_digest = self.digest()

        if self.provenance is not None:
            prov_ok = (
                self.provenance.trusted
                and not self.provenance.taint_labels
                and self.provenance.verify_trust(
                    authorities,
                    now_s=now_s,
                    revoked_grant_ids=revoked_grant_ids,
                    revoked_keys=revoked_keys,
                )
            )
            checks["provenance"] = bool(prov_ok)
            if not prov_ok:
                return {"allowed": False, "reason": "untrusted_or_tainted_provenance", "envelope_digest": env_digest, "checks": checks}

        if self.trust_grant is not None:
            auth_key = authorities.get(self.trust_grant.authority_id)
            grant_ok = auth_key is not None and self.trust_grant.verify(
                auth_key,
                now_s=now_s,
                revoked_grant_ids=revoked_grant_ids,
                revoked_keys=revoked_keys,
            )
            checks["trust_grant"] = bool(grant_ok)
            if not grant_ok:
                return {"allowed": False, "reason": "invalid_or_revoked_grant", "envelope_digest": env_digest, "checks": checks}

        if self.freshness is not None:
            f_verdict = self.freshness.verify(current_sha256=current_sha256, now_s=now_s)
            checks["freshness"] = bool(f_verdict.fresh)
            if not f_verdict.fresh:
                return {"allowed": False, "reason": f"stale_state:{f_verdict.reason}", "envelope_digest": env_digest, "checks": checks}

        if require_receipt or self.receipt is not None:
            v_keys = verifier_keys if verifier_keys is not None else authorities
            r_ok = False
            if self.receipt is not None:
                v_key = v_keys.get(self.receipt.verifier_id)
                if v_key is not None:
                    r_ok = self.receipt.verify(
                        v_key,
                        expected_op_id=self.op_id,
                        expected_input_digest=expected_input_digest,
                        current_state_sha256=current_sha256,
                        now_s=now_s,
                        revoked_keys=revoked_keys,
                    )
            checks["receipt"] = bool(r_ok)
            if not r_ok:
                return {"allowed": False, "reason": "missing_or_invalid_verification_receipt", "envelope_digest": env_digest, "checks": checks}

        return {"allowed": True, "reason": "execution_envelope_verified", "envelope_digest": env_digest, "checks": checks}


def authorize_cisa_commit(
    plan: CisaPlan,
    op_id: str,
    *,
    grant: TrustGrant,
    authorities: Mapping[str, bytes],
    remaining_budget: int,
    now_s: Optional[float] = None,
    revoked_grant_ids: Optional[Collection[str]] = None,
    revoked_keys: Optional[Collection[bytes]] = None,
    receipt: Optional[VerificationReceipt] = None,
    verifier_keys: Optional[Mapping[str, bytes]] = None,
    expected_input_digest: Optional[str] = None,
    current_state_sha256: Optional[str] = None,
    require_receipt: bool = False,
) -> Dict[str, Any]:
    """Authorize a CISA ``COMMIT`` operation using verified TrustGrant, receipt, and monotonic budget."""
    by_id = plan.by_id()
    if op_id not in by_id:
        return {"allowed": False, "reason": "unknown_op", "remaining_budget": int(remaining_budget)}
    op = by_id[op_id]
    if op.kind is not CognitiveOpKind.COMMIT:
        return {"allowed": False, "reason": "not_commit_op", "remaining_budget": int(remaining_budget)}
    ancestors = plan._ancestors(by_id)
    if not any(by_id[a].kind is CognitiveOpKind.VERIFY for a in ancestors[op_id]):
        return {"allowed": False, "reason": "missing_verify_ancestor", "remaining_budget": int(remaining_budget)}
    budget = int(remaining_budget)
    if budget < 1:
        return {"allowed": False, "reason": "budget_exhausted", "remaining_budget": budget}
    key = authorities.get(grant.authority_id)
    if key is None:
        return {"allowed": False, "reason": "unknown_authority", "remaining_budget": budget}
    if not grant.verify(
        key,
        now_s=now_s,
        revoked_grant_ids=revoked_grant_ids,
        revoked_keys=revoked_keys,
    ):
        return {"allowed": False, "reason": "invalid_or_revoked_grant", "remaining_budget": budget}
    if require_receipt or receipt is not None:
        v_keys = verifier_keys if verifier_keys is not None else authorities
        r_ok = False
        if receipt is not None:
            v_key = v_keys.get(receipt.verifier_id)
            if v_key is not None:
                r_ok = receipt.verify(
                    v_key,
                    expected_op_id=op_id,
                    expected_input_digest=expected_input_digest,
                    current_state_sha256=current_state_sha256,
                    now_s=now_s,
                    revoked_keys=revoked_keys,
                )
        if not r_ok:
            return {"allowed": False, "reason": "missing_or_invalid_verification_receipt", "remaining_budget": budget}
    return {
        "allowed": True,
        "reason": "commit_authorized",
        "remaining_budget": budget - 1,
        "op_id": op_id,
    }


_VALID_TX_STATES = frozenset({"idle", "prepared", "vfs_committed", "committed", "aborted"})
_ALLOWED_TX_TRANSITIONS = {
    "idle": frozenset({"idle", "prepared", "aborted"}),
    "prepared": frozenset({"prepared", "vfs_committed", "aborted"}),
    "vfs_committed": frozenset({"vfs_committed", "committed"}),
    "committed": frozenset({"committed", "idle"}),
    "aborted": frozenset({"aborted", "idle"}),
}


def verify_compositional_trace_refinement(trace: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Verify an execution trace refines `spec/CompositionalSafety.tla` states and invariants."""
    violations: List[Dict[str, Any]] = []
    prev_state: Optional[str] = None
    for idx, step in enumerate(trace):
        tx_state = str(step.get("tx_state") or "idle")
        if tx_state not in _VALID_TX_STATES:
            violations.append({"step": idx, "invariant": "ValidState", "tx_state": tx_state})
            continue
        if prev_state is None and tx_state != "idle":
            violations.append({
                "step": idx,
                "invariant": "InitState",
                "tx_state": tx_state,
                "expected": "idle",
            })
        elif prev_state is not None and tx_state not in _ALLOWED_TX_TRANSITIONS.get(prev_state, frozenset()):
            violations.append({
                "step": idx,
                "invariant": "RefinementTransition",
                "from": prev_state,
                "to": tx_state,
            })
        compensated_after_vfs = bool(step.get("compensated_after_vfs", False))
        preconditions_at_commit = bool(step.get("preconditions_at_commit", False))
        if compensated_after_vfs:
            violations.append({"step": idx, "invariant": "Inv_NoCompensationAfterVFSCommit"})
        if tx_state in {"vfs_committed", "committed"} and not preconditions_at_commit:
            violations.append({"step": idx, "invariant": "Inv_NoUnsafeExecution"})
        if tx_state == "vfs_committed" and prev_state != "vfs_committed":
            pre_now = bool(step.get("grant_valid", False) and step.get("state_fresh", False) and step.get("cbf_safe", False))
            if not pre_now or not preconditions_at_commit:
                violations.append({"step": idx, "invariant": "Inv_CommittedRequiresValidPreconditions"})
        prev_state = tx_state

    return {
        "ok": len(violations) == 0,
        "steps_checked": len(trace),
        "violations": violations,
        "spec": "spec/CompositionalSafety.tla",
    }


__all__ = [
    "CisaPlan",
    "CisaPlanError",
    "CognitiveOp",
    "CognitiveOpKind",
    "ExecutionEnvelope",
    "VerificationReceipt",
    "authorize_cisa_commit",
    "verify_compositional_trace_refinement",
]
