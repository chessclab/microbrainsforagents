"""Mini-OS 16, 18–21: Universal Deterministic Runtime Extensions (pure stdlib, zero NumPy).

Implements the constitutional separation between probabilistic cognition/perception and
deterministic operational enforcement:
  - Mini-OS 16: Declarative `DomainExtensionSpec` + `UniversalDomainEngine` + `DeterministicStateMachine`
  - Mini-OS 18: `MonotonicPerceptionGate` (tighten-only invariant) & `HumanAuthorityQuorum` (M-of-N)
  - Mini-OS 19: `TopologyBlastRadiusGuard` (Tarjan articulation points & control-root reachability)
  - Mini-OS 20: `DisconnectedAutonomyLease` (time-stepped offline authority degradation)
  - Mini-OS 21: `FormalDomainVerifier` (static verification of polytopes, bounds, and FSM reachability)
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union
import uuid

from .atomic import atomic_replace
from .domain_envelopes import EnvelopeVerdict, _all_finite, _dykstra_project_stdlib
from .flight_recorder import FlightDataRecorder
from .runtime_paths import file_lock
from .security_hardening import (
    ACTION_INTENT_META_KEYS,
    ActionIntentBinder,
    ArgumentSmugglingDetector,
    IFCDomainActuationGuard,
    ReplayWindowGuard,
    verify_action_intent_and_replay,
)
from .state_freshness import verify_sensor_freshness

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mini-OS 16: Deterministic Finite State Machine & Declarative Domain Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateMachineSpec:
    """Formal finite-state operational model for a domain."""

    states: Tuple[str, ...]
    initial_state: str
    safe_halt_state: str
    transitions: Mapping[str, Mapping[str, str]]  # {state: {event: next_state}}
    min_dwell_s: Mapping[str, float] = field(default_factory=dict)


class DeterministicStateMachine:
    """Stateful executor enforcing legal transitions, dwell cooldowns, and absorbing SAFE_HALT."""

    def __init__(self, spec: StateMachineSpec, *, started_at_s: Optional[float] = None) -> None:
        self.spec = spec
        self.state = str(spec.initial_state)
        self.entered_at_s = float(time.time() if started_at_s is None else started_at_s)
        self.history: List[Dict[str, Any]] = []

    def reset(self, *, now_s: Optional[float] = None) -> None:
        self.state = str(self.spec.initial_state)
        self.entered_at_s = float(time.time() if now_s is None else now_s)
        self.history.clear()

    def can_transition(self, event: str, *, now_s: Optional[float] = None) -> Dict[str, Any]:
        """Validate a candidate FSM transition without mutating current state."""
        ev = str(event or "").strip()
        ts = float(time.time() if now_s is None else now_s)
        if self.state == self.spec.safe_halt_state and ev != "RESET":
            return {
                "allowed": False,
                "state": self.state,
                "next_state": self.state,
                "reason": f"absorbing_safe_halt:{self.state}",
            }
        edges = self.spec.transitions.get(self.state, {})
        if ev not in edges:
            return {
                "allowed": False,
                "state": self.state,
                "next_state": self.state,
                "reason": f"illegal_transition:{self.state}+{ev}",
            }
        next_state = str(edges[ev])
        dwell_req = float(self.spec.min_dwell_s.get(self.state, 0.0))
        elapsed = ts - self.entered_at_s
        # Emergency transitions to SAFE_HALT bypass min_dwell cooldown so safety stops are immediate
        if dwell_req > 0.0 and next_state != self.spec.safe_halt_state and elapsed + 1e-9 < dwell_req:
            return {
                "allowed": False,
                "state": self.state,
                "next_state": self.state,
                "reason": f"dwell_cooldown_active:{self.state}:{elapsed:.3f}s<{dwell_req:.3f}s",
            }
        return {"allowed": True, "state": self.state, "next_state": next_state, "event": ev, "at_s": ts, "reason": "ok"}

    def commit_transition(self, event: str, *, now_s: Optional[float] = None) -> Dict[str, Any]:
        """Commit a validated transition after all downstream checks pass."""
        chk = self.can_transition(event, now_s=now_s)
        if not chk["allowed"]:
            return chk
        prev = self.state
        nxt = str(chk["next_state"])
        ts = float(chk["at_s"])
        self.state = nxt
        self.entered_at_s = ts
        self.history.append({"from": prev, "event": str(chk["event"]), "to": nxt, "at_s": ts})
        return {"allowed": True, "state": self.state, "prev_state": prev, "event": str(chk["event"]), "reason": "ok"}

    def transition(self, event: str, *, now_s: Optional[float] = None) -> Dict[str, Any]:
        return self.commit_transition(event, now_s=now_s)


@dataclass(frozen=True)
class FieldBound:
    """Numeric actuator/parameter box constraint mapped by tool argument name."""

    name: str
    low: float
    high: float
    default: float = 0.0


@dataclass(frozen=True)
class PolytopeConstraint:
    """Linear half-space constraint: sum(a_i * u_i) >= b."""

    a_row: Tuple[float, ...]
    b_val: float


# ---------------------------------------------------------------------------
# Mini-OS 18: Monotonic Perception Tightening & M-of-N Human Authority Quorum
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerceptionAttestation:
    """Probabilistic perception signal passed from sensors/ML detectors to the deterministic core."""

    source: str
    confidence: float = 1.0
    anomaly_score: float = 0.0
    tightening_factor: float = 1.0  # 1.0 = no tightening; <1.0 shrinks range toward midpoint
    suspected_faults: Tuple[str, ...] = ()
    observed_at_s: Optional[float] = None


class MonotonicPerceptionGate:
    """Ensures probabilistic perception can ONLY tighten, never widen, deterministic limits."""

    AUDIT_DELIVERY_CONTRACT = "at_least_once_with_idempotent_sink"

    def __init__(
        self,
        *,
        escalate_anomaly_threshold: float = 0.75,
        deny_anomaly_threshold: float = 0.92,
        min_confidence: float = 0.25,
    ) -> None:
        self.escalate_anomaly_threshold = float(escalate_anomaly_threshold)
        self.deny_anomaly_threshold = float(deny_anomaly_threshold)
        self.min_confidence = float(min_confidence)

    def check_health(self, attestation: PerceptionAttestation) -> Optional[Tuple[str, str]]:
        if not _all_finite((attestation.confidence, attestation.anomaly_score, attestation.tightening_factor)):
            return ("deny", "non_finite_perception_attestation")
        if attestation.anomaly_score >= self.deny_anomaly_threshold:
            return ("deny", f"perception_anomaly_deny:{attestation.anomaly_score:.3f}")
        if attestation.anomaly_score >= self.escalate_anomaly_threshold or attestation.confidence < self.min_confidence:
            return ("escalate", f"perception_low_confidence_or_anomaly:{attestation.source}")
        return None

    @staticmethod
    def _clamp_factor(raw: float) -> float:
        # Strict monotonicity: factor > 1.0 or NaN NEVER widens bounds
        if not isinstance(raw, (int, float)) or isinstance(raw, bool) or not math.isfinite(float(raw)):
            return 0.0
        return max(0.0, min(1.0, float(raw)))

    def tighten_bounds(
        self,
        u_min: Sequence[float],
        u_max: Sequence[float],
        attestation: PerceptionAttestation,
    ) -> Tuple[List[float], List[float]]:
        """Shrink [u_min, u_max] monotonically toward midpoint; mathematically impossible to widen."""
        if len(u_min) != len(u_max):
            raise ValueError("u_min and u_max length mismatch")
        alpha = self._clamp_factor(attestation.tightening_factor)
        new_min: List[float] = []
        new_max: List[float] = []
        for lo, hi in zip(u_min, u_max):
            lo_f = float(lo)
            hi_f = float(hi)
            mid = 0.5 * (lo_f + hi_f)
            half = 0.5 * max(0.0, hi_f - lo_f) * alpha
            # Explicit subset clamp against original [lo_f, hi_f]
            new_min.append(max(lo_f, mid - half))
            new_max.append(min(hi_f, mid + half))
        return new_min, new_max

    @staticmethod
    def tighten_polytope(
        b_vec: Sequence[float],
        b_tighten_deltas: Sequence[float],
    ) -> List[float]:
        """Tighten half-space offsets {A u >= b}: b' = b + max(0, delta) >= b."""
        if len(b_vec) != len(b_tighten_deltas):
            raise ValueError("b_vec and b_tighten_deltas length mismatch")
        out: List[float] = []
        for b, d in zip(b_vec, b_tighten_deltas):
            d_val = float(d) if isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(float(d)) else 0.0
            out.append(float(b) + max(0.0, d_val))
        return out


@dataclass(frozen=True)
class HumanAuthorityTicket:
    """M-of-N cryptographic authorization issued by human operators."""

    action_hash: str
    scope: str
    expires_at_s: float
    signatures: Dict[str, str]  # {signer_id: hmac_hex}


class HumanAuthorityQuorum:
    """Verifies explicit M-of-N human co-signatures; cannot override hard physical safety."""

    AUDIT_DELIVERY_CONTRACT = "at_least_once_with_idempotent_sink"

    def __init__(
        self,
        *,
        authorized_signers: Sequence[str],
        m_required: int,
        secret_by_signer: Mapping[str, Union[str, bytes]],
    ) -> None:
        self.authorized_signers: Set[str] = {str(s) for s in authorized_signers if str(s).strip()}
        self.m_required = max(1, int(m_required))
        self._secrets: Dict[str, bytes] = {
            str(k): (v.encode("utf-8") if isinstance(v, str) else bytes(v))
            for k, v in secret_by_signer.items()
        }

    @staticmethod
    def _canonical_msg(action_hash: str, scope: str, expires_at_s: float) -> bytes:
        payload = {"action_hash": str(action_hash), "scope": str(scope), "expires_at_s": round(float(expires_at_s), 3)}
        return b"aetheris-human-auth-v1|" + json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def sign_action(
        self,
        *,
        action_hash: str,
        scope: str,
        expires_at_s: float,
        signer_ids: Sequence[str],
    ) -> HumanAuthorityTicket:
        msg = self._canonical_msg(action_hash, scope, expires_at_s)
        sigs: Dict[str, str] = {}
        for sid in signer_ids:
            s = str(sid)
            sec = self._secrets.get(s)
            if s in self.authorized_signers and sec:
                sigs[s] = hmac.new(sec, msg, hashlib.sha256).hexdigest()
        return HumanAuthorityTicket(action_hash=str(action_hash), scope=str(scope), expires_at_s=float(expires_at_s), signatures=sigs)

    def verify_ticket(
        self,
        ticket: Optional[HumanAuthorityTicket],
        *,
        action_hash: str,
        scope: str,
        now_s: Optional[float] = None,
        hard_safety: bool = False,
    ) -> Dict[str, Any]:
        if hard_safety:
            return {"ok": False, "reason": "human_ticket_cannot_override_hard_safety"}
        if ticket is None:
            return {"ok": False, "reason": "missing_human_authority_ticket"}
        now_val = float(time.time() if now_s is None else now_s)
        if now_val > float(ticket.expires_at_s):
            return {"ok": False, "reason": "human_authority_ticket_expired"}
        if str(ticket.action_hash) != str(action_hash) or str(ticket.scope) != str(scope):
            return {"ok": False, "reason": "human_authority_scope_or_action_mismatch"}

        msg = self._canonical_msg(action_hash, scope, ticket.expires_at_s)
        valid_signers: Set[str] = set()
        for sid, provided in ticket.signatures.items():
            s = str(sid)
            sec = self._secrets.get(s)
            if s not in self.authorized_signers or not sec:
                continue
            expected = hmac.new(sec, msg, hashlib.sha256).hexdigest()
            if hmac.compare_digest(str(provided), expected):
                valid_signers.add(s)

        if len(valid_signers) < self.m_required:
            return {
                "ok": False,
                "reason": f"insufficient_quorum:{len(valid_signers)}<{self.m_required}",
                "valid_signers": sorted(valid_signers),
            }
        return {"ok": True, "reason": "ok", "valid_signers": sorted(valid_signers)}


# ---------------------------------------------------------------------------
# Mini-OS 19: Deterministic Graph Blast-Radius & Articulation-Point Guard
# ---------------------------------------------------------------------------


class TopologyBlastRadiusGuard:
    """Pure-stdlib graph guard preventing self-lockout, root isolation, and N-1 partition."""

    @staticmethod
    def _build_adj(nodes: Iterable[str], edges: Iterable[Tuple[str, str]]) -> Dict[str, Set[str]]:
        adj: Dict[str, Set[str]] = {str(n): set() for n in nodes}
        for u_raw, v_raw in edges:
            u, v = str(u_raw), str(v_raw)
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
        return adj

    @classmethod
    def find_articulation_points(
        cls,
        nodes: Iterable[str],
        edges: Iterable[Tuple[str, str]],
    ) -> Set[str]:
        """Tarjan's algorithm for articulation points in an undirected dependency graph."""
        adj = cls._build_adj(nodes, edges)
        disc: Dict[str, int] = {}
        low: Dict[str, int] = {}
        ap: Set[str] = set()
        timer = 0

        for start in sorted(adj.keys()):
            if start in disc:
                continue
            stack: List[Tuple[str, Optional[str], List[str], int]] = [(start, None, sorted(adj[start]), 0)]
            disc[start] = low[start] = timer
            timer += 1
            root_children = 0

            while stack:
                u, parent, nbrs, idx = stack[-1]
                if idx < len(nbrs):
                    v = nbrs[idx]
                    stack[-1] = (u, parent, nbrs, idx + 1)
                    if v == parent:
                        continue
                    if v not in disc:
                        if parent is None:
                            root_children += 1
                        disc[v] = low[v] = timer
                        timer += 1
                        stack.append((v, u, sorted(adj[v]), 0))
                    else:
                        low[u] = min(low[u], disc[v])
                else:
                    stack.pop()
                    if parent is not None:
                        low[parent] = min(low[parent], low[u])
                        if parent != start and low[u] >= disc[parent]:
                            ap.add(parent)
                    elif root_children > 1:
                        ap.add(start)
        return ap

    @classmethod
    def evaluate_removal(
        cls,
        *,
        nodes: Iterable[str],
        edges: Iterable[Tuple[str, str]],
        remove_nodes: Iterable[str],
        control_roots: Iterable[str] = (),
        max_blast_ratio: float = 0.25,
        require_n_minus_1: bool = True,
    ) -> Dict[str, Any]:
        node_set = {str(n) for n in nodes}
        if not node_set:
            return {"allowed": True, "reason": "empty_topology", "blast_ratio": 0.0}
        rem = {str(r) for r in remove_nodes}
        roots = {str(r) for r in control_roots}

        # 1. Never sever management / DNS / IAM / safety control roots
        root_hit = sorted(rem & roots)
        if root_hit:
            return {"allowed": False, "reason": f"control_root_isolation_forbidden:{','.join(root_hit)}"}

        blast_ratio = len(rem & node_set) / float(len(node_set))
        if blast_ratio > float(max_blast_ratio) + 1e-12:
            return {
                "allowed": False,
                "reason": f"blast_radius_exceeded:{blast_ratio:.3f}>{max_blast_ratio:.3f}",
                "blast_ratio": blast_ratio,
            }

        surviving = sorted(node_set - rem)
        if not surviving:
            return {"allowed": False, "reason": "total_network_blackout", "blast_ratio": 1.0}

        adj_full = cls._build_adj(node_set, edges)
        surv_set = set(surviving)
        surv_edges = [(u, v) for u, v in edges if str(u) in surv_set and str(v) in surv_set]

        # 2. If control_roots are specified, verify all surviving nodes remain reachable from roots
        if roots:
            active_roots = roots & surv_set
            if not active_roots:
                return {"allowed": False, "reason": "no_surviving_control_roots", "blast_ratio": blast_ratio}
            visited: Set[str] = set(active_roots)
            q: deque[str] = deque(sorted(active_roots))
            while q:
                cur = q.popleft()
                for nxt in adj_full.get(cur, ()):
                    if nxt in surv_set and nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            unreachable = sorted(surv_set - visited)
            if unreachable:
                return {
                    "allowed": False,
                    "reason": f"nodes_disconnected_from_control_plane:{','.join(unreachable[:5])}",
                    "unreachable_count": len(unreachable),
                    "blast_ratio": blast_ratio,
                }

        # 3. True N-1 biconnectivity check on surviving graph (not merely N-0 connectedness)
        if require_n_minus_1 and len(surviving) > 1:
            surv_adj = cls._build_adj(surviving, surv_edges)
            visited2: Set[str] = {surviving[0]}
            q2: deque[str] = deque([surviving[0]])
            while q2:
                cur = q2.popleft()
                for nxt in surv_adj.get(cur, ()):
                    if nxt not in visited2:
                        visited2.add(nxt)
                        q2.append(nxt)
            if len(visited2) != len(surviving):
                return {"allowed": False, "reason": "n_minus_1_partition_detected", "blast_ratio": blast_ratio}
            if len(surviving) >= 3:
                aps = cls.find_articulation_points(surviving, surv_edges)
                if aps:
                    return {
                        "allowed": False,
                        "reason": f"n_minus_1_articulation_points:{','.join(sorted(aps)[:5])}",
                        "articulation_points": sorted(aps),
                        "blast_ratio": blast_ratio,
                    }
            if roots and len(roots & surv_set) < 2 and len(surviving) >= 2:
                return {
                    "allowed": False,
                    "reason": "n_minus_1_single_control_root",
                    "blast_ratio": blast_ratio,
                }

        return {"allowed": True, "reason": "ok", "blast_ratio": blast_ratio}


# ---------------------------------------------------------------------------
# Mini-OS 20: Disconnected Autonomy Lease
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DisconnectedAutonomyLease:
    """Time-stepped authority degradation lease with optional HMAC signature, nonce, and reuse semantics."""

    lease_id: str
    issued_at_s: float
    nominal_ttl_s: float = 60.0
    conservative_ttl_s: float = 300.0
    min_conservative_scale: float = 0.35
    domain: str = ""
    nonce: str = ""
    expires_at_s: Optional[float] = None
    reusable_until_expiry: bool = False
    signature: str = ""

    def evaluate(
        self,
        *,
        now_s: Optional[float] = None,
        last_contact_s: Optional[float] = None,
        offline_elapsed_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        if offline_elapsed_s is not None:
            elapsed = max(0.0, float(offline_elapsed_s))
        else:
            ts = float(time.time() if now_s is None else now_s)
            ref = float(self.issued_at_s if last_contact_s is None else last_contact_s)
            elapsed = max(0.0, ts - ref)

        if elapsed <= float(self.nominal_ttl_s):
            return {"allowed": True, "mode": "NOMINAL", "scale": 1.0, "offline_elapsed_s": elapsed}
        if elapsed <= float(self.nominal_ttl_s) + float(self.conservative_ttl_s):
            span = max(1e-6, float(self.conservative_ttl_s))
            frac = min(1.0, (elapsed - float(self.nominal_ttl_s)) / span)
            scale = 1.0 - frac * (1.0 - max(0.05, min(1.0, float(self.min_conservative_scale))))
            return {"allowed": True, "mode": "CONSERVATIVE", "scale": round(scale, 6), "offline_elapsed_s": elapsed}
        return {"allowed": False, "mode": "SAFE_HALT", "scale": 0.0, "offline_elapsed_s": elapsed}


class LeaseRegistryCorruptedError(RuntimeError):
    """Raised when `PersistentLeaseRegistry` backing storage fails integrity/JSON validation (fail-closed)."""


class AuditOutboxCorruptedError(RuntimeError):
    """Raised when persistent audit outbox fails integrity/durability requirements in strict mode."""


class PersistentLeaseRegistry:
    """Locked, fail-closed JSON registry persisting spent lease nonces, eviction watermarks, and heartbeats."""

    AUDIT_DELIVERY_CONTRACT = "at_least_once_with_idempotent_sink"

    def __init__(self, path: Union[str, Path], *, max_nonces: int = 10000) -> None:
        self.path = Path(path)
        self.max_nonces = max(1, int(max_nonces))

    def _ensure_dir(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load_unlocked(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {
                "seen_nonces": {},
                "last_contact_by_domain": {},
                "min_valid_issued_at_s": 0.0,
                "registry_version": 0,
            }
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise LeaseRegistryCorruptedError(f"corrupted_lease_registry:{self.path}:{exc}") from exc
        if not isinstance(raw, dict):
            raise LeaseRegistryCorruptedError(f"corrupted_lease_registry_type:{self.path}")

        raw_nonces = raw.get("seen_nonces", {})
        nonces_map: Dict[str, Dict[str, Any]] = {}
        if isinstance(raw_nonces, list):
            for x in raw_nonces:
                nonces_map[str(x)] = {"issued_at_s": 0.0, "expires_at_s": None}
        elif isinstance(raw_nonces, dict):
            for k, meta in raw_nonces.items():
                if not isinstance(meta, Mapping):
                    raise LeaseRegistryCorruptedError(f"corrupted_lease_nonce_entry:{k}")
                issued = float(meta.get("issued_at_s", 0.0))
                exp_raw = meta.get("expires_at_s")
                exp = float(exp_raw) if exp_raw is not None else None
                entry: Dict[str, Any] = {"issued_at_s": issued, "expires_at_s": exp}
                if meta.get("owner_tx_id") is not None:
                    entry["owner_tx_id"] = str(meta["owner_tx_id"])
                nonces_map[str(k)] = entry
        else:
            raise LeaseRegistryCorruptedError(f"corrupted_lease_nonces_container:{self.path}")

        raw_contacts = raw.get("last_contact_by_domain", {})
        if not isinstance(raw_contacts, dict):
            raise LeaseRegistryCorruptedError(f"corrupted_lease_contacts:{self.path}")
        contacts: Dict[str, float] = {}
        for k, v in raw_contacts.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise LeaseRegistryCorruptedError(f"corrupted_lease_contact_value:{k}")
            contacts[str(k)] = float(v)

        wm_raw = raw.get("min_valid_issued_at_s", 0.0)
        if isinstance(wm_raw, bool) or not isinstance(wm_raw, (int, float)) or not math.isfinite(float(wm_raw)):
            raise LeaseRegistryCorruptedError(f"corrupted_lease_watermark:{self.path}")
        reg_ver_raw = raw.get("registry_version", 0)
        if isinstance(reg_ver_raw, bool) or not isinstance(reg_ver_raw, int) or reg_ver_raw < 0:
            raise LeaseRegistryCorruptedError(f"corrupted_lease_registry_version:{self.path}")
        return {
            "seen_nonces": nonces_map,
            "last_contact_by_domain": contacts,
            "min_valid_issued_at_s": float(wm_raw),
            "registry_version": int(reg_ver_raw),
        }

    def _save_unlocked(self, data: Mapping[str, Any]) -> None:
        self._ensure_dir()
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=str(self.path.parent))
        try:
            if os.name != "nt":
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            atomic_replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def has_nonce(self, nonce: str) -> bool:
        self._ensure_dir()
        with file_lock(self.path):
            return str(nonce) in self._load_unlocked()["seen_nonces"]

    def get_min_valid_issued_at(self) -> float:
        self._ensure_dir()
        with file_lock(self.path):
            return float(self._load_unlocked()["min_valid_issued_at_s"])

    def claim_nonce(
        self,
        nonce: str,
        *,
        issued_at_s: float = 0.0,
        expires_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        owner_tx_id: Optional[str] = None,
    ) -> Tuple[bool, int]:
        """Atomically claim a one-time lease nonce under file lock; returns (claimed, reg_ver)."""
        n = str(nonce).strip()
        if not n:
            return False, 0
        now_val = float(time.time() if now_s is None else now_s)
        self._ensure_dir()
        with file_lock(self.path):
            data = self._load_unlocked()
            nonces_map: Dict[str, Dict[str, Any]] = dict(data["seen_nonces"])
            wm = float(data["min_valid_issued_at_s"])
            reg_ver = int(data.get("registry_version", 0))
            if issued_at_s > 0.0 and float(issued_at_s) <= wm:
                return False, reg_ver
            if n in nonces_map:
                return False, reg_ver
            entry: Dict[str, Any] = {
                "issued_at_s": round(float(issued_at_s), 6),
                "expires_at_s": round(float(expires_at_s), 6) if expires_at_s is not None else None,
            }
            if owner_tx_id is not None:
                entry["owner_tx_id"] = str(owner_tx_id)
            nonces_map[n] = entry
            if len(nonces_map) > self.max_nonces:
                # 1. Evict entries already past expires_at_s first (safe: expiry check rejects them)
                expired_keys = [
                    k
                    for k, m in nonces_map.items()
                    if k != n and m.get("expires_at_s") is not None and float(m["expires_at_s"]) < now_val
                ]
                for k in expired_keys:
                    nonces_map.pop(k, None)
            if len(nonces_map) > self.max_nonces:
                # 2. Force-evict oldest active nonces and raise min_valid_issued_at_s watermark so they can NEVER replay
                candidates = sorted(
                    [(k, float(m.get("issued_at_s", 0.0))) for k, m in nonces_map.items() if k != n],
                    key=lambda kv: kv[1],
                )
                excess = len(nonces_map) - self.max_nonces
                for k, iss in candidates[:excess]:
                    nonces_map.pop(k, None)
                    if iss > wm:
                        wm = iss
            reg_ver += 1
            data["seen_nonces"] = nonces_map
            data["min_valid_issued_at_s"] = wm
            data["registry_version"] = reg_ver
            self._save_unlocked(data)
            return True, reg_ver

    def record_nonce(
        self,
        nonce: str,
        *,
        issued_at_s: float = 0.0,
        expires_at_s: Optional[float] = None,
        now_s: Optional[float] = None,
        owner_tx_id: Optional[str] = None,
    ) -> int:
        _claimed, reg_ver = self.claim_nonce(
            nonce,
            issued_at_s=issued_at_s,
            expires_at_s=expires_at_s,
            now_s=now_s,
            owner_tx_id=owner_tx_id,
        )
        return reg_ver

    def remove_nonce(
        self,
        nonce: str,
        *,
        expected_owner_tx_id: Optional[str] = None,
        expected_version: Optional[int] = None,
    ) -> bool:
        """Conditionally remove a previously recorded nonce matching owner transaction and version."""
        n = str(nonce).strip()
        if not n:
            return False
        self._ensure_dir()
        with file_lock(self.path):
            data = self._load_unlocked()
            nonces_map: Dict[str, Dict[str, Any]] = dict(data["seen_nonces"])
            entry = nonces_map.get(n)
            if entry is None:
                return False
            if expected_version is not None and int(data.get("registry_version", 0)) != int(expected_version):
                return False
            if expected_owner_tx_id is not None and str(entry.get("owner_tx_id") or "") != str(expected_owner_tx_id):
                return False
            nonces_map.pop(n, None)
            data["seen_nonces"] = nonces_map
            data["registry_version"] = int(data.get("registry_version", 0)) + 1
            self._save_unlocked(data)
            return True

    def snapshot(self) -> Dict[str, Any]:
        """Return a deep snapshot of the current registry state under lock."""
        self._ensure_dir()
        with file_lock(self.path):
            return copy.deepcopy(self._load_unlocked())

    def restore_snapshot(self, prev_data: Mapping[str, Any], *, expected_version: int) -> bool:
        """Conditionally restore full registry state (including evicted nonces & watermark) if uncontended."""
        self._ensure_dir()
        with file_lock(self.path):
            cur = self._load_unlocked()
            if int(cur.get("registry_version", 0)) != int(expected_version):
                return False
            restored = copy.deepcopy(dict(prev_data))
            restored["registry_version"] = int(expected_version) + 1
            self._save_unlocked(restored)
            return True

    def get_last_contact(self, domain: str) -> Optional[float]:
        self._ensure_dir()
        with file_lock(self.path):
            val = self._load_unlocked()["last_contact_by_domain"].get(str(domain))
            return float(val) if val is not None else None

    def set_last_contact(self, domain: str, ts: float) -> float:
        self._ensure_dir()
        with file_lock(self.path):
            data = self._load_unlocked()
            contacts: Dict[str, float] = dict(data["last_contact_by_domain"])
            prev = contacts.get(str(domain))
            new_val = float(ts) if prev is None else max(float(prev), float(ts))
            contacts[str(domain)] = new_val
            data["last_contact_by_domain"] = contacts
            self._save_unlocked(data)
            return new_val


def _canonical_offline_lease_bytes(lease: DisconnectedAutonomyLease) -> bytes:
    payload = {
        "lease_id": str(lease.lease_id),
        "issued_at_s": round(float(lease.issued_at_s), 3),
        "nominal_ttl_s": round(float(lease.nominal_ttl_s), 3),
        "conservative_ttl_s": round(float(lease.conservative_ttl_s), 3),
        "min_conservative_scale": round(float(lease.min_conservative_scale), 6),
        "domain": str(lease.domain),
        "nonce": str(lease.nonce),
        "expires_at_s": round(float(lease.expires_at_s), 3) if lease.expires_at_s is not None else None,
        "reusable_until_expiry": bool(lease.reusable_until_expiry),
    }
    return b"aetheris-offline-lease-v1|" + json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def mint_offline_lease(
    *,
    lease_id: str,
    domain: str,
    issued_at_s: float,
    root_secret: Union[str, bytes],
    nominal_ttl_s: float = 60.0,
    conservative_ttl_s: float = 300.0,
    min_conservative_scale: float = 0.35,
    expires_at_s: Optional[float] = None,
    reusable_until_expiry: bool = False,
    nonce: Optional[str] = None,
) -> DisconnectedAutonomyLease:
    """Issue a signed, nonce-bound DisconnectedAutonomyLease."""
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key:
        raise ValueError("root_secret must be non-empty")
    n_val = str(nonce or uuid.uuid4().hex[:16])
    exp = float(issued_at_s + nominal_ttl_s + conservative_ttl_s) if expires_at_s is None else float(expires_at_s)
    unsigned = DisconnectedAutonomyLease(
        lease_id=str(lease_id),
        issued_at_s=float(issued_at_s),
        nominal_ttl_s=float(nominal_ttl_s),
        conservative_ttl_s=float(conservative_ttl_s),
        min_conservative_scale=float(min_conservative_scale),
        domain=str(domain),
        nonce=n_val,
        expires_at_s=exp,
        reusable_until_expiry=bool(reusable_until_expiry),
        signature="",
    )
    sig = hmac.new(key, _canonical_offline_lease_bytes(unsigned), hashlib.sha256).hexdigest()
    return DisconnectedAutonomyLease(
        lease_id=unsigned.lease_id,
        issued_at_s=unsigned.issued_at_s,
        nominal_ttl_s=unsigned.nominal_ttl_s,
        conservative_ttl_s=unsigned.conservative_ttl_s,
        min_conservative_scale=unsigned.min_conservative_scale,
        domain=unsigned.domain,
        nonce=unsigned.nonce,
        expires_at_s=unsigned.expires_at_s,
        reusable_until_expiry=unsigned.reusable_until_expiry,
        signature=sig,
    )


def verify_offline_lease(
    lease: DisconnectedAutonomyLease,
    root_secret: Union[str, bytes],
    *,
    expected_domain: Optional[str] = None,
    now_s: Optional[float] = None,
    seen_nonces: Optional[Set[str]] = None,
    lease_registry: Optional[PersistentLeaseRegistry] = None,
    record_nonce_now: bool = True,
) -> Dict[str, Any]:
    """Fail-closed verification of a signed DisconnectedAutonomyLease with explicit single-use or reusable semantics."""
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key:
        return {"ok": False, "reason": "missing_lease_verification_secret"}
    if not str(lease.signature or "").strip():
        return {"ok": False, "reason": "unsigned_offline_lease_rejected"}
    if expected_domain and str(lease.domain) and str(lease.domain) != str(expected_domain):
        return {"ok": False, "reason": f"offline_lease_domain_mismatch:{lease.domain}!={expected_domain}"}
    ts = float(time.time() if now_s is None else now_s)
    if lease.expires_at_s is not None and ts > float(lease.expires_at_s):
        return {"ok": False, "reason": "offline_lease_hard_expired"}
    if not str(lease.nonce or "").strip():
        return {"ok": False, "reason": "missing_offline_lease_nonce"}

    if not lease.reusable_until_expiry:
        if seen_nonces is not None and lease.nonce in seen_nonces:
            return {"ok": False, "reason": f"replayed_offline_lease_nonce:{lease.nonce}"}
        if lease_registry is not None:
            try:
                wm = lease_registry.get_min_valid_issued_at()
                if wm > 0.0 and float(lease.issued_at_s) <= wm + 1e-9:
                    return {"ok": False, "reason": "offline_lease_below_watermark"}
                if lease_registry.has_nonce(lease.nonce):
                    return {"ok": False, "reason": f"replayed_offline_lease_nonce:{lease.nonce}"}
            except LeaseRegistryCorruptedError:
                return {"ok": False, "reason": "lease_registry_corrupted"}

    expected_sig = hmac.new(key, _canonical_offline_lease_bytes(lease), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(str(lease.signature), expected_sig):
        return {"ok": False, "reason": "invalid_offline_lease_signature"}

    if not lease.reusable_until_expiry and record_nonce_now:
        if seen_nonces is not None:
            seen_nonces.add(lease.nonce)
        if lease_registry is not None:
            try:
                lease_registry.record_nonce(
                    lease.nonce,
                    issued_at_s=lease.issued_at_s,
                    expires_at_s=lease.expires_at_s,
                    now_s=ts,
                )
            except LeaseRegistryCorruptedError:
                return {"ok": False, "reason": "lease_registry_corrupted"}
    return {"ok": True, "reason": "ok"}


# ---------------------------------------------------------------------------
# Mini-OS 16 & 21: DomainExtensionSpec, UniversalDomainEngine & Verifier
# ---------------------------------------------------------------------------


@dataclass
class DomainExtensionSpec:
    """Declarative domain cartridge running on top of Aetheris Universal Runtime."""

    domain: str
    tool_prefixes: Tuple[str, ...]
    bounds: Tuple[FieldBound, ...] = ()
    polytope_constraints: Tuple[PolytopeConstraint, ...] = ()
    fsm: Optional[StateMachineSpec] = None
    require_topology_guard: bool = False
    max_blast_ratio: float = 0.25
    require_n_minus_1: bool = True
    require_saga: bool = False
    max_age_s: float = 30.0
    enforce_tool_prefixes: bool = True
    require_replay_guard: bool = False
    default_offline_lease: Optional[DisconnectedAutonomyLease] = None
    custom_validator: Optional[Callable[[str, Mapping[str, Any], Dict[str, Any]], Optional[EnvelopeVerdict]]] = None


@dataclass
class PreparedDomainEvaluation:
    """Non-mutating PREPARE handle carrying staged state/FSM changes and an atomic commit callback."""

    verdict: EnvelopeVerdict
    allowed: bool
    commit: Callable[[], Any]


class UniversalDomainEngine:
    """Single shared deterministic interpreter for any `DomainExtensionSpec` cartridge."""

    AUDIT_DELIVERY_CONTRACT = "at_least_once_with_idempotent_sink"

    def __init__(
        self,
        spec: DomainExtensionSpec,
        *,
        max_age_s: Optional[float] = None,
        lease_root_secret: Optional[Union[str, bytes]] = None,
        lease_registry: Optional[PersistentLeaseRegistry] = None,
        require_trusted_contact: bool = False,
        replay_guard: Optional[ReplayWindowGuard] = None,
        require_replay_guard: Optional[bool] = None,
        saga_verifier: Optional[Callable[[str, str], bool]] = None,
        require_trusted_saga: bool = False,
        audit_outbox_path: Optional[Union[str, Path]] = None,
        strict_audit_durability: bool = False,
    ) -> None:
        self.spec = spec
        self.domain = str(spec.domain)
        self.max_age_s = float(spec.max_age_s if max_age_s is None else max_age_s)
        self.recorder = FlightDataRecorder(capacity=2048)
        self._tick = 0
        self._lock = threading.RLock()
        self._state_version = 0
        self.perception_gate = MonotonicPerceptionGate()
        self.fsm: Optional[DeterministicStateMachine] = DeterministicStateMachine(spec.fsm) if spec.fsm else None
        self.state_store: Dict[str, Any] = {}
        self._lease_root_secret: Optional[Union[str, bytes]] = lease_root_secret
        self._lease_registry: Optional[PersistentLeaseRegistry] = lease_registry
        self._require_trusted_contact: bool = bool(require_trusted_contact)
        self._replay_guard: ReplayWindowGuard = replay_guard if replay_guard is not None else ReplayWindowGuard()
        self._require_replay_guard: bool = bool(
            spec.require_replay_guard if require_replay_guard is None else require_replay_guard
        )
        self._saga_verifier: Optional[Callable[[str, str], bool]] = saga_verifier
        self._require_trusted_saga: bool = bool(require_trusted_saga)
        self._trusted_last_contact_s: Optional[float] = None
        self._contact_provider: Optional[Callable[[], Optional[float]]] = None
        self._seen_lease_nonces: Set[str] = set()
        self._audit_outbox_path: Optional[Path] = Path(audit_outbox_path) if audit_outbox_path is not None else None
        self._strict_audit_durability: bool = bool(strict_audit_durability)
        self.audit_recovery_required: bool = False
        self.audit_last_error: Optional[str] = None
        self.last_commit_status: Optional[Dict[str, Any]] = None
        acked_ids = self._load_flushed_decision_ids()
        self._flushed_decision_order: List[str] = list(acked_ids)
        self._flushed_decision_ids: Set[str] = set(acked_ids)
        self.audit_outbox: List[Dict[str, Any]] = self._load_audit_outbox()

    def _audit_ack_path(self) -> Optional[Path]:
        if self._audit_outbox_path is None:
            return None
        return self._audit_outbox_path.with_name(self._audit_outbox_path.name + ".acked.json")

    def _load_flushed_decision_ids(self) -> List[str]:
        ack_path = self._audit_ack_path()
        if ack_path is None or not ack_path.is_file():
            return []
        try:
            with file_lock(ack_path):
                raw = json.loads(ack_path.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    raise ValueError(f"expected list root, got {type(raw).__name__}")
                seen: Set[str] = set()
                out: List[str] = []
                for item in raw:
                    sid = str(item or "").strip()
                    if sid and sid not in seen:
                        seen.add(sid)
                        out.append(sid)
                return out[-4096:]
        except Exception as exc:
            err_msg = f"corrupted_audit_ack_journal:{ack_path}:{exc}"
            _log.warning("Audit ack journal load failed (%s); recovery may re-deliver", err_msg)
            if self._strict_audit_durability:
                raise AuditOutboxCorruptedError(err_msg) from exc
            return []

    def _save_flushed_decision_ids(self) -> None:
        ack_path = self._audit_ack_path()
        if ack_path is None:
            return
        ack_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._flushed_decision_order[-4096:]
        with file_lock(ack_path):
            fd, tmp_name = tempfile.mkstemp(prefix=f".{ack_path.name}.", dir=str(ack_path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, separators=(",", ":")) + "\n")
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                atomic_replace(tmp_name, ack_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    def _record_flushed_decision_id(self, did: str) -> None:
        if not did:
            return
        if did not in self._flushed_decision_ids:
            self._flushed_decision_ids.add(did)
            self._flushed_decision_order.append(did)
            if len(self._flushed_decision_order) > 4096:
                evicted = self._flushed_decision_order.pop(0)
                if evicted not in self._flushed_decision_order:
                    self._flushed_decision_ids.discard(evicted)
        try:
            self._save_flushed_decision_ids()
        except Exception as exc:
            _log.warning("Failed to persist flushed audit decision_id %s: %s", did, exc)

    def _load_audit_outbox(self) -> List[Dict[str, Any]]:
        if self._audit_outbox_path is None or not self._audit_outbox_path.is_file():
            return []
        try:
            with file_lock(self._audit_outbox_path):
                raw = json.loads(self._audit_outbox_path.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    raise ValueError(f"expected list root, got {type(raw).__name__}")
                out: List[Dict[str, Any]] = []
                for idx, item in enumerate(raw):
                    if not isinstance(item, Mapping):
                        raise ValueError(f"outbox entry {idx} is not an object")
                    out.append(dict(item))
                return out
        except Exception as exc:
            err_msg = f"corrupted_audit_outbox:{self._audit_outbox_path}:{exc}"
            self.audit_recovery_required = True
            self.audit_last_error = err_msg
            _log.warning("Audit outbox load failed (%s); recovery required", err_msg)
            if self._strict_audit_durability:
                raise AuditOutboxCorruptedError(err_msg) from exc
            return []

    def _save_audit_outbox(self, entries: Optional[List[Dict[str, Any]]] = None) -> None:
        if self._audit_outbox_path is None:
            return
        payload = self.audit_outbox if entries is None else entries
        p = self._audit_outbox_path
        p.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(p):
            fd, tmp_name = tempfile.mkstemp(prefix=f".{p.name}.", dir=str(p.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
                    fh.flush()
                    try:
                        os.fsync(fh.fileno())
                    except OSError:
                        pass
                atomic_replace(tmp_name, p)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    def record_trusted_heartbeat(self, now_s: Optional[float] = None) -> float:
        """Record a monotonic heartbeat from a trusted control-plane transport."""
        with self._lock:
            ts = float(time.time() if now_s is None else now_s)
            if self._trusted_last_contact_s is None or ts > self._trusted_last_contact_s:
                self._trusted_last_contact_s = ts
            if self._lease_registry is not None:
                self._trusted_last_contact_s = self._lease_registry.set_last_contact(self.domain, self._trusted_last_contact_s)
            return self._trusted_last_contact_s

    def set_trusted_contact_provider(self, provider: Optional[Callable[[], Optional[float]]]) -> None:
        """Attach a trusted callback returning the timestamp of the last authenticated contact."""
        self._contact_provider = provider

    def _commit_staged(
        self,
        staged_state: Dict[str, Any],
        pending_fsm_event: Optional[str],
        now_val: float,
        pending_lease_nonce: Optional[str] = None,
        pending_lease_issued_at: float = 0.0,
        pending_lease_expires_at: Optional[float] = None,
        pending_replay_session: Optional[str] = None,
        pending_replay_seq: Optional[int] = None,
        pending_trusted_contact: Optional[float] = None,
        expected_version: Optional[int] = None,
        decision_id: Optional[str] = None,
    ) -> None:
        """Commit external persistence first, then atomically publish state/FSM with rollback on failure."""
        with self._lock:
            if expected_version is not None and self._state_version != expected_version:
                raise RuntimeError(f"concurrent_state_conflict:{expected_version}!={self._state_version}")
            if self.fsm is not None and pending_fsm_event is not None:
                fsm_chk = self.fsm.can_transition(pending_fsm_event, now_s=now_val)
                if not fsm_chk.get("allowed"):
                    raise RuntimeError(f"fsm_commit_rejected:{fsm_chk.get('reason')}")
            if pending_replay_seq is not None and pending_replay_session:
                pk_res = self._replay_guard.peek(pending_replay_session, int(pending_replay_seq))
                if not pk_res.get("ok"):
                    raise RuntimeError(f"replay_commit_rejected:{pk_res.get('reason')}")

            # Persist external durable registries before mutating in-memory state (with full snapshot rollback)
            lease_persisted = False
            recorded_reg_ver: Optional[int] = None
            prev_lease_snapshot: Optional[Dict[str, Any]] = None
            replay_persisted = False
            prev_replay_entry: Optional[Dict[str, int]] = None
            recorded_replay_max_seq: Optional[int] = None

            def _rollback_lease() -> None:
                if not (lease_persisted and pending_lease_nonce and self._lease_registry is not None):
                    return
                try:
                    if prev_lease_snapshot is not None and recorded_reg_ver is not None and hasattr(self._lease_registry, "restore_snapshot"):
                        if self._lease_registry.restore_snapshot(prev_lease_snapshot, expected_version=recorded_reg_ver):
                            return
                    self._lease_registry.remove_nonce(
                        pending_lease_nonce,
                        expected_owner_tx_id=decision_id,
                        expected_version=recorded_reg_ver,
                    )
                except OSError as rb_exc:
                    _log.warning("Lease compensation failed for %s: %s", pending_lease_nonce, rb_exc)

            def _rollback_replay() -> None:
                if not (replay_persisted and pending_replay_session and hasattr(self._replay_guard, "restore_session")):
                    return
                try:
                    self._replay_guard.restore_session(
                        pending_replay_session,
                        prev_replay_entry,
                        expected_max_seq=recorded_replay_max_seq,
                    )
                except Exception as rb_exc:
                    _log.warning("Replay compensation failed for %s: %s", pending_replay_session, rb_exc)

            if pending_lease_nonce and pending_lease_nonce in self._seen_lease_nonces:
                raise RuntimeError(f"lease_nonce_already_claimed:{pending_lease_nonce}")
            if pending_lease_nonce and self._lease_registry is not None:
                if hasattr(self._lease_registry, "snapshot"):
                    prev_lease_snapshot = self._lease_registry.snapshot()
                reg_cls = type(self._lease_registry)
                legacy_record_override = (
                    isinstance(self._lease_registry, PersistentLeaseRegistry)
                    and reg_cls.record_nonce is not PersistentLeaseRegistry.record_nonce
                    and reg_cls.claim_nonce is PersistentLeaseRegistry.claim_nonce
                )
                if not legacy_record_override and hasattr(self._lease_registry, "claim_nonce"):
                    claimed, recorded_reg_ver = self._lease_registry.claim_nonce(
                        pending_lease_nonce,
                        issued_at_s=pending_lease_issued_at,
                        expires_at_s=pending_lease_expires_at,
                        now_s=now_val,
                        owner_tx_id=decision_id,
                    )
                    if not claimed:
                        raise RuntimeError(f"lease_nonce_already_claimed:{pending_lease_nonce}")
                else:
                    recorded_reg_ver = self._lease_registry.record_nonce(
                        pending_lease_nonce,
                        issued_at_s=pending_lease_issued_at,
                        expires_at_s=pending_lease_expires_at,
                        now_s=now_val,
                        owner_tx_id=decision_id,
                    )
                lease_persisted = True
            if pending_replay_seq is not None and pending_replay_session:
                if hasattr(self._replay_guard, "snapshot_session"):
                    prev_replay_entry = self._replay_guard.snapshot_session(pending_replay_session)
                try:
                    rep_res = self._replay_guard.check_and_record(pending_replay_session, int(pending_replay_seq))
                except Exception:
                    _rollback_lease()
                    raise
                if not rep_res.get("ok"):
                    _rollback_lease()
                    raise RuntimeError(f"replay_commit_rejected:{rep_res.get('reason')}")
                replay_persisted = True
                recorded_replay_max_seq = int(
                    rep_res.get("max_seq") if rep_res.get("max_seq") is not None else max(
                        int(pending_replay_seq),
                        int(prev_replay_entry["max_seq"]) if prev_replay_entry is not None else 0,
                    )
                )

            # Publish in-memory state atomically with snapshot + external registry rollback on failure
            prev_state = self.state_store
            prev_ver = self._state_version
            prev_contact = self._trusted_last_contact_s
            prev_fsm_snap = (
                (self.fsm.state, self.fsm.entered_at_s, len(self.fsm.history))
                if self.fsm is not None
                else None
            )
            nonce_added = False
            try:
                self.state_store = staged_state
                self._state_version += 1
                if self.fsm is not None and pending_fsm_event is not None:
                    self.fsm.commit_transition(pending_fsm_event, now_s=now_val)
                if pending_lease_nonce and pending_lease_nonce not in self._seen_lease_nonces:
                    self._seen_lease_nonces.add(pending_lease_nonce)
                    nonce_added = True
                if pending_trusted_contact is not None and (
                    self._trusted_last_contact_s is None or pending_trusted_contact > self._trusted_last_contact_s
                ):
                    self._trusted_last_contact_s = pending_trusted_contact
            except Exception:
                self.state_store = prev_state
                self._state_version = prev_ver
                self._trusted_last_contact_s = prev_contact
                if nonce_added and pending_lease_nonce:
                    self._seen_lease_nonces.discard(pending_lease_nonce)
                if self.fsm is not None and prev_fsm_snap is not None:
                    self.fsm.state, self.fsm.entered_at_s, hist_len = prev_fsm_snap
                    del self.fsm.history[hist_len:]
                _rollback_replay()
                _rollback_lease()
                raise

    def _record(
        self,
        action: str,
        args: Mapping[str, Any],
        verdict: EnvelopeVerdict,
        *,
        phase: str = "DENIED",
        decision_id: Optional[str] = None,
    ) -> EnvelopeVerdict:
        with self._lock:
            self._tick += 1
            tick = self._tick
            safe_slack = float(verdict.min_slack) if math.isfinite(float(verdict.min_slack)) else -1.0
            safe_nom = {
                str(k): v
                for k, v in args.items()
                if isinstance(v, (bool, str, int, float)) and not (isinstance(v, float) and not math.isfinite(v))
            }
            state_meta: Dict[str, Any] = {
                "domain": self.domain,
                "tool": str(action),
                "phase": str(phase),
            }
            if decision_id is not None:
                state_meta["decision_id"] = str(decision_id)
            self.recorder.record(
                tick=tick,
                timestamp_ns=time.time_ns(),
                state=state_meta,
                u_nominal=safe_nom,
                u_filtered=verdict.filtered if verdict.filtered is not None else {},
                min_barrier_slack=safe_slack,
                aci_q_hat=0.0,
                token_id=None,
                status=f"{self.domain}:{phase}:{verdict.action}:{verdict.reason}",
                idempotency_key=f"{phase}:{decision_id}" if decision_id else None,
            )
            return verdict

    def prepare(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        now_s: Optional[float] = None,
        perception: Optional[PerceptionAttestation] = None,
        offline_lease: Optional[DisconnectedAutonomyLease] = None,
        human_ticket: Optional[HumanAuthorityTicket] = None,
        quorum: Optional[HumanAuthorityQuorum] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
        _check_replay_guard: bool = True,
        _pending_replay: Optional[Tuple[str, int]] = None,
    ) -> PreparedDomainEvaluation:
        """Non-mutating PREPARE phase returning staged commit callback for atomic orchestration."""
        now_val = float(time.time() if now_s is None else now_s)
        arg_dict = dict(args or {})
        decision_id = uuid.uuid4().hex[:16]

        def _deny(verdict: EnvelopeVerdict) -> PreparedDomainEvaluation:
            return PreparedDomainEvaluation(
                verdict=self._record(tool_name, arg_dict, verdict, phase="DENIED", decision_id=decision_id),
                allowed=False,
                commit=lambda: None,
            )

        # 0. Explicit tool_prefix verification even when invoked directly or with forced domain
        if self.spec.enforce_tool_prefixes and self.spec.tool_prefixes:
            t_norm = str(tool_name or "").strip().lower()
            if "__" in t_norm:
                t_norm = t_norm.split("__", 2)[-1]
            if not any(t_norm.startswith(str(p).lower()) for p in self.spec.tool_prefixes):
                return _deny(EnvelopeVerdict(self.domain, False, "deny", f"tool_prefix_mismatch:{t_norm}"))

        # 0b. SEC-3: Polyglot Unicode/bidi/homoglyph argument smuggling & SSRF literal guard
        scan_res = ArgumentSmugglingDetector.scan(arg_dict, check_ssrf_urls=True)
        if not scan_res["clean"]:
            return _deny(
                EnvelopeVerdict(
                    self.domain,
                    False,
                    "deny",
                    f"argument_smuggling_detected:{scan_res['findings'][0]}",
                )
            )

        # 0c. SEC-2: Parameter-bound intent hash & sliding replay window (non-mutating peek; consumed strictly in commit())
        pending_replay_session: Optional[str] = None
        pending_replay_seq: Optional[int] = None
        replay_sid = str(arg_dict.get("session_id") or self.domain).strip() or self.domain
        bind_sid = str(arg_dict.get("session_id") or "")
        if _check_replay_guard:
            sec2_res = verify_action_intent_and_replay(
                guard=self._replay_guard,
                session_id=replay_sid,
                domain=self.domain,
                tool_name=tool_name,
                args=arg_dict,
                require_seq=self._require_replay_guard,
                consume=False,
            )
            # If caller computed action_hash with session_id="" while replay uses domain fallback, check both cleanly
            if (
                not sec2_res["ok"]
                and sec2_res["reason"] == "action_intent_hash_mismatch"
                and bind_sid != replay_sid
            ):
                sec2_res = verify_action_intent_and_replay(
                    guard=self._replay_guard,
                    session_id=bind_sid,
                    domain=self.domain,
                    tool_name=tool_name,
                    args=arg_dict,
                    require_seq=False,
                    consume=False,
                )
                if sec2_res["ok"] and sec2_res.get("seq_no") is not None:
                    sec2_res = self._replay_guard.peek(replay_sid, int(sec2_res["seq_no"]))
                    sec2_res["seq_no"] = arg_dict.get("seq_no") if arg_dict.get("seq_no") is not None else (
                        arg_dict.get("intent_seq") if arg_dict.get("intent_seq") is not None else arg_dict.get("replay_seq")
                    )
            if not sec2_res["ok"]:
                return _deny(EnvelopeVerdict(self.domain, False, "deny", str(sec2_res["reason"])))
            if sec2_res.get("seq_no") is not None:
                pending_replay_session = replay_sid
                pending_replay_seq = int(sec2_res["seq_no"])
        elif _pending_replay is not None:
            pending_replay_session = str(_pending_replay[0])
            pending_replay_seq = int(_pending_replay[1])

        # 0d. SEC-1: IFC untrusted provenance -> domain actuation guard (merges trusted_context & caller taints)
        merged_taints: List[Any] = []
        has_taint_field = False
        if isinstance(trusted_context, Mapping) and "ifc_taints" in trusted_context:
            t_trusted = trusted_context.get("ifc_taints")
            if t_trusted is not None and not isinstance(t_trusted, (str, bytes)):
                has_taint_field = True
                merged_taints.extend(t_trusted)
        raw_taints = arg_dict.get("ifc_taints")
        if raw_taints is not None and not isinstance(raw_taints, (str, bytes)):
            has_taint_field = True
            merged_taints.extend(raw_taints)
        if has_taint_field:
            act_hash = ActionIntentBinder.compute_action_hash(
                session_id=bind_sid,
                domain=self.domain,
                tool_name=tool_name,
                args={k: v for k, v in arg_dict.items() if k not in ACTION_INTENT_META_KEYS},
                seq_no=pending_replay_seq,
            )
            ifc_res = IFCDomainActuationGuard.evaluate(
                merged_taints,
                domain=self.domain,
                action_hash=act_hash,
                human_ticket=human_ticket,
                quorum=quorum,
                now_s=now_val,
            )
            if not ifc_res["allowed"]:
                return _deny(EnvelopeVerdict(self.domain, False, "deny", str(ifc_res["reason"])))

        # 1. Age-of-Information (AoI) telemetry freshness gate
        obs_at = arg_dict.get("observed_at_s")
        obs_at_f: Optional[float] = None
        if obs_at is not None:
            if isinstance(obs_at, bool):
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "invalid_observed_at_s"))
            try:
                obs_at_f = float(obs_at)
            except (ValueError, TypeError):
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "invalid_observed_at_s"))
            if not math.isfinite(obs_at_f):
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "invalid_observed_at_s"))
        fresh = verify_sensor_freshness(
            self.domain,
            observed_at_s=obs_at_f,
            max_age_ms=self.max_age_s * 1000.0,
            now_s=now_val,
        )
        if not fresh.fresh:
            return _deny(EnvelopeVerdict(self.domain, False, "deny", f"stale_telemetry:{fresh.reason}"))

        # 2. Mandatory Saga registration gate
        if self.spec.require_saga:
            saga_id_str = str(arg_dict.get("saga_id") or "").strip()
            if self._saga_verifier is not None:
                if not saga_id_str or not bool(self._saga_verifier(saga_id_str, self.domain)):
                    return _deny(EnvelopeVerdict(self.domain, False, "deny", "unverified_saga_authorization"))
            elif isinstance(trusted_context, Mapping) and "saga_authorized" in trusted_context:
                if not saga_id_str or not bool(trusted_context.get("saga_authorized")):
                    return _deny(EnvelopeVerdict(self.domain, False, "deny", "unverified_saga_authorization"))
            elif self._require_trusted_saga:
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "unverified_saga_authorization"))
            else:
                saga_ok = bool(arg_dict.get("saga_registered", False)) or bool(saga_id_str)
                if not saga_ok:
                    return _deny(EnvelopeVerdict(self.domain, False, "deny", "saga_registration_required"))

        # 3. Unconditional Disconnected Autonomy Lease verification (persistent replay registry + trusted heartbeat)
        lease = offline_lease or self.spec.default_offline_lease
        scale = 1.0
        lease_mode = "NOMINAL"
        pending_lease_nonce: Optional[str] = None
        pending_trusted_contact: Optional[float] = None
        if lease is not None:
            if self._lease_root_secret is not None and (offline_lease is not None or bool(lease.signature)):
                v_lease = verify_offline_lease(
                    lease,
                    self._lease_root_secret,
                    expected_domain=self.domain,
                    now_s=now_val,
                    seen_nonces=self._seen_lease_nonces,
                    lease_registry=self._lease_registry,
                    record_nonce_now=False,  # Consumed strictly in commit() so failed PREPARE leaves nonces untouched
                )
                if not v_lease["ok"]:
                    return _deny(EnvelopeVerdict(self.domain, False, "deny", str(v_lease["reason"])))
                if not lease.reusable_until_expiry:
                    pending_lease_nonce = lease.nonce
            elif bool(lease.signature) and self._lease_root_secret is None:
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "missing_lease_verification_secret"))

            trusted_contact = self._contact_provider() if self._contact_provider is not None else None
            if trusted_contact is None and self._lease_registry is not None:
                try:
                    trusted_contact = self._lease_registry.get_last_contact(self.domain)
                except LeaseRegistryCorruptedError:
                    return _deny(EnvelopeVerdict(self.domain, False, "deny", "lease_registry_corrupted"))
            if trusted_contact is None:
                trusted_contact = self._trusted_last_contact_s

            if trusted_contact is not None:
                trusted_elapsed = max(0.0, now_val - float(trusted_contact))
            elif float(lease.issued_at_s) > 0.0:
                trusted_elapsed = max(0.0, now_val - float(lease.issued_at_s))
            elif self._require_trusted_contact:
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "missing_trusted_contact_heartbeat"))
            else:
                pending_trusted_contact = now_val
                trusted_elapsed = 0.0

            reported = arg_dict.get("offline_elapsed_s")
            if reported is not None:
                if isinstance(reported, bool) or not isinstance(reported, (int, float)) or not math.isfinite(float(reported)):
                    return _deny(EnvelopeVerdict(self.domain, False, "deny", "invalid_offline_elapsed_s"))
                eff_elapsed = max(trusted_elapsed, max(0.0, float(reported)))
            else:
                eff_elapsed = trusted_elapsed

            l_res = lease.evaluate(offline_elapsed_s=eff_elapsed)
            lease_mode = str(l_res["mode"])
            if not l_res["allowed"]:
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "disconnected_lease_expired_safe_halt", details=l_res))
            scale = float(l_res["scale"])

        # 4. Monotonic Perception Gate (Mini-OS 18)
        eff_perception = perception
        if eff_perception is None and isinstance(arg_dict.get("perception"), Mapping):
            pm = arg_dict["perception"]
            eff_perception = PerceptionAttestation(
                source=str(pm.get("source") or "telemetry"),
                confidence=float(pm.get("confidence", 1.0)),
                anomaly_score=float(pm.get("anomaly_score", 0.0)),
                tightening_factor=float(pm.get("tightening_factor", 1.0)),
            )
        if eff_perception is not None:
            p_issue = self.perception_gate.check_health(eff_perception)
            if p_issue is not None:
                p_act, p_reason = p_issue
                if p_act == "escalate" and quorum is not None and human_ticket is not None:
                    q_res = quorum.verify_ticket(
                        human_ticket,
                        action_hash=str(arg_dict.get("action_hash") or tool_name),
                        scope=self.domain,
                        now_s=now_val,
                        hard_safety=False,
                    )
                    if not q_res["ok"]:
                        return _deny(EnvelopeVerdict(self.domain, False, "escalate", f"{p_reason}:{q_res['reason']}"))
                else:
                    return _deny(EnvelopeVerdict(self.domain, False, p_act, p_reason))

        # 5. Deterministic Topology Blast-Radius Guard (Mini-OS 19)
        topo = arg_dict.get("topology")
        if self.spec.require_topology_guard or isinstance(topo, Mapping):
            if not isinstance(topo, Mapping):
                return _deny(EnvelopeVerdict(self.domain, False, "deny", "missing_required_topology_graph"))
            t_res = TopologyBlastRadiusGuard.evaluate_removal(
                nodes=topo.get("nodes") or (),
                edges=[tuple(e) for e in (topo.get("edges") or ())],
                remove_nodes=topo.get("remove_nodes") or (),
                control_roots=topo.get("control_roots") or (),
                max_blast_ratio=float(topo.get("max_blast_ratio", self.spec.max_blast_ratio)),
                require_n_minus_1=bool(topo.get("require_n_minus_1", self.spec.require_n_minus_1)),
            )
            if not t_res["allowed"]:
                return _deny(EnvelopeVerdict(self.domain, False, "deny", str(t_res["reason"]), details=t_res))

        # 6-7. Snapshot state version/store + FSM check + custom validator under RLock
        with self._lock:
            base_version = self._state_version
            staged_state = copy.deepcopy(self.state_store)
            pending_fsm_event: Optional[str] = None
            if self.fsm is not None and "fsm_event" in arg_dict:
                pending_fsm_event = str(arg_dict["fsm_event"])
                fsm_res = self.fsm.can_transition(pending_fsm_event, now_s=now_val)
                if not fsm_res["allowed"]:
                    return _deny(EnvelopeVerdict(self.domain, False, "deny", str(fsm_res["reason"]), details=fsm_res))

        if self.spec.custom_validator is not None:
            if trusted_context is not None:
                staged_state["__trusted_context__"] = dict(trusted_context)
            try:
                custom_verdict = self.spec.custom_validator(tool_name, arg_dict, staged_state)
            finally:
                staged_state.pop("__trusted_context__", None)
            if custom_verdict is not None and not custom_verdict.allowed:
                return _deny(custom_verdict)

        def _make_allow(verdict: EnvelopeVerdict) -> PreparedDomainEvaluation:
            recorded = self._record(tool_name, arg_dict, verdict, phase="PREPARED", decision_id=decision_id)
            l_iss = float(lease.issued_at_s) if lease is not None else 0.0
            l_exp = lease.expires_at_s if lease is not None else None
            committed_flag = [False]

            def _guarded_commit() -> Dict[str, Any]:
                with self._lock:
                    if committed_flag[0]:
                        raise RuntimeError("prepared_evaluation_already_committed")
                    try:
                        self._commit_staged(
                            staged_state,
                            pending_fsm_event,
                            now_val,
                            pending_lease_nonce,
                            l_iss,
                            l_exp,
                            pending_replay_session,
                            pending_replay_seq,
                            pending_trusted_contact=pending_trusted_contact,
                            expected_version=base_version,
                            decision_id=decision_id,
                        )
                    except Exception as exc:
                        try:
                            self._record(
                                tool_name,
                                arg_dict,
                                EnvelopeVerdict(self.domain, False, "deny", f"commit_aborted:{exc}"),
                                phase="ABORTED",
                                decision_id=decision_id,
                            )
                        except Exception as rec_exc:
                            _log.debug("Failed to record ABORTED frame for %s: %s", decision_id, rec_exc)
                        raise
                    committed_flag[0] = True
                    status: Dict[str, Any] = {
                        "execution_committed": True,
                        "audit_durability": "durable",
                        "delivery_contract": self.AUDIT_DELIVERY_CONTRACT,
                        "decision_id": decision_id,
                        "audit_error": None,
                    }
                    try:
                        self._record(tool_name, arg_dict, verdict, phase="COMMITTED", decision_id=decision_id)
                    except Exception as audit_exc:
                        err_text = f"{type(audit_exc).__name__}: {audit_exc}"
                        self.audit_outbox.append(
                            {
                                "decision_id": decision_id,
                                "domain": self.domain,
                                "tool_name": tool_name,
                                "phase": "COMMITTED",
                                "action": verdict.action,
                                "reason": verdict.reason,
                                "error": err_text,
                                "recorded_at_s": now_val,
                            }
                        )
                        if self._audit_outbox_path is not None:
                            try:
                                self._save_audit_outbox()
                                status["audit_durability"] = "outbox_persisted"
                                status["audit_error"] = err_text
                            except Exception as save_exc:
                                save_err = f"{type(save_exc).__name__}: {save_exc}"
                                self.audit_recovery_required = True
                                self.audit_last_error = f"audit_outbox_persist_failed:{save_err}"
                                status["audit_durability"] = "in_memory_only"
                                status["audit_error"] = save_err
                                _log.warning("Failed to persist audit outbox for %s: %s", decision_id, save_err)
                                if self._strict_audit_durability:
                                    self.last_commit_status = dict(status)
                                    raise AuditOutboxCorruptedError(self.audit_last_error) from save_exc
                        else:
                            status["audit_durability"] = "in_memory_only"
                            status["audit_error"] = err_text
                            if self._strict_audit_durability:
                                self.audit_recovery_required = True
                                self.audit_last_error = f"audit_recording_failed_no_outbox_path:{err_text}"
                                self.last_commit_status = dict(status)
                                raise AuditOutboxCorruptedError(self.audit_last_error) from audit_exc
                    self.last_commit_status = dict(status)
                    return status

            return PreparedDomainEvaluation(
                verdict=recorded,
                allowed=True,
                commit=_guarded_commit,
            )

        # 8. Mandatory Box + Polytope Dykstra projection with monotonic perception + lease scaling
        if not self.spec.bounds:
            return _make_allow(EnvelopeVerdict(self.domain, True, "allow", "ok", details={"lease_mode": lease_mode}))

        present = [b for b in self.spec.bounds if b.name in arg_dict]
        if not present and not self.spec.polytope_constraints:
            return _make_allow(EnvelopeVerdict(self.domain, True, "allow", "ok", details={"lease_mode": lease_mode}))

        names = [b.name for b in self.spec.bounds]
        u_nom: List[float] = []
        u_min: List[float] = []
        u_max: List[float] = []
        for b in self.spec.bounds:
            raw_v = arg_dict.get(b.name, b.default)
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)) or not math.isfinite(float(raw_v)):
                return _deny(EnvelopeVerdict(self.domain, False, "deny", f"non_finite_field:{b.name}"))
            u_nom.append(float(raw_v))
            u_min.append(float(b.low))
            u_max.append(float(b.high))

        if scale < 1.0:
            u_min, u_max = self.perception_gate.tighten_bounds(
                u_min,
                u_max,
                PerceptionAttestation(source="offline_lease", tightening_factor=scale),
            )
        if eff_perception is not None and eff_perception.tightening_factor < 1.0:
            u_min, u_max = self.perception_gate.tighten_bounds(u_min, u_max, eff_perception)

        a_rows = [list(c.a_row) for c in self.spec.polytope_constraints]
        b_vec = [float(c.b_val) for c in self.spec.polytope_constraints]
        feasible, u_proj, min_slack = _dykstra_project_stdlib(u_nom, a_rows, b_vec, u_min, u_max)
        if not feasible:
            return _deny(EnvelopeVerdict(self.domain, False, "deny", "infeasible_safety_polytope", min_slack=min_slack))

        changed = any(abs(u_proj[i] - u_nom[i]) > 1e-6 for i in range(len(names)))
        filtered_map = {names[i]: round(u_proj[i], 6) for i in range(len(names)) if names[i] in arg_dict}
        act = "project" if changed else "allow"
        reason = "projected_to_universal_safety_polytope" if changed else "ok"
        return _make_allow(
            EnvelopeVerdict(
                self.domain,
                True,
                act,
                reason,
                filtered=filtered_map if changed else None,
                min_slack=min_slack,
                details={
                    "lease_mode": lease_mode,
                    "fsm_state": self.fsm.state if self.fsm else None,
                    "pending_fsm_event": pending_fsm_event,
                },
            )
        )

    def flush_audit_outbox(self) -> int:
        """Retry delivery of buffered COMMITTED audit events with decision_id dedup and write-first persistence."""
        with self._lock:
            flushed = 0
            remaining: List[Dict[str, Any]] = []
            for idx, entry in enumerate(self.audit_outbox):
                did = str(entry.get("decision_id") or "")
                if did and did in self._flushed_decision_ids:
                    flushed += 1
                    continue
                try:
                    self._record(
                        str(entry.get("tool_name") or self.domain),
                        {},
                        EnvelopeVerdict(
                            self.domain,
                            True,
                            str(entry.get("action") or "allow"),
                            str(entry.get("reason") or "ok"),
                        ),
                        phase=str(entry.get("phase") or "COMMITTED"),
                        decision_id=did,
                    )
                    if did:
                        self._record_flushed_decision_id(did)
                    flushed += 1
                except Exception:
                    remaining.extend(self.audit_outbox[idx:])
                    break
            try:
                self._save_audit_outbox(entries=remaining)
            except Exception as save_exc:
                err_msg = f"audit_outbox_flush_persist_failed:{save_exc}"
                self.audit_recovery_required = True
                self.audit_last_error = err_msg
                _log.warning("Failed to persist flushed audit outbox; retaining in-memory queue: %s", save_exc)
                if self._strict_audit_durability:
                    raise AuditOutboxCorruptedError(err_msg) from save_exc
                return flushed
            self.audit_outbox = remaining
            if not remaining:
                self.audit_recovery_required = False
                self.audit_last_error = None
            return flushed

    def evaluate(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        now_s: Optional[float] = None,
        perception: Optional[PerceptionAttestation] = None,
        offline_lease: Optional[DisconnectedAutonomyLease] = None,
        human_ticket: Optional[HumanAuthorityTicket] = None,
        quorum: Optional[HumanAuthorityQuorum] = None,
        trusted_context: Optional[Mapping[str, Any]] = None,
    ) -> EnvelopeVerdict:
        with self._lock:
            prep = self.prepare(
                tool_name,
                args,
                now_s=now_s,
                perception=perception,
                offline_lease=offline_lease,
                human_ticket=human_ticket,
                quorum=quorum,
                trusted_context=trusted_context,
            )
            if prep.allowed:
                prep.commit()
            return prep.verdict


def verify_domain_spec(spec: DomainExtensionSpec) -> Dict[str, Any]:
    """Mini-OS 21: Static formal verifier for declarative domain specifications."""
    errors: List[str] = []
    checks: Dict[str, bool] = {"bounds_valid": True, "polytope_feasible": True, "fsm_safe_halt_reachable": True}

    dim = len(spec.bounds)
    u_min: List[float] = []
    u_max: List[float] = []
    u_mid: List[float] = []
    for b in spec.bounds:
        if not _all_finite((b.low, b.high, b.default)) or float(b.low) > float(b.high):
            checks["bounds_valid"] = False
            errors.append(f"invalid_bound:{b.name}")
        else:
            u_min.append(float(b.low))
            u_max.append(float(b.high))
            u_mid.append(0.5 * (float(b.low) + float(b.high)))

    if spec.polytope_constraints and checks["bounds_valid"] and dim > 0:
        a_rows: List[List[float]] = []
        b_vec: List[float] = []
        for idx, pc in enumerate(spec.polytope_constraints):
            if len(pc.a_row) != dim or not _all_finite(pc.a_row) or not _all_finite((pc.b_val,)):
                checks["polytope_feasible"] = False
                errors.append(f"polytope_dim_mismatch_or_non_finite:{idx}")
                break
            a_rows.append([float(v) for v in pc.a_row])
            b_vec.append(float(pc.b_val))
        if checks["polytope_feasible"]:
            ok, _, _ = _dykstra_project_stdlib(u_mid, a_rows, b_vec, u_min, u_max)
            if not ok:
                checks["polytope_feasible"] = False
                errors.append("empty_polytope_intersection")

    if spec.fsm is not None:
        states = set(spec.fsm.states)
        if spec.fsm.initial_state not in states or spec.fsm.safe_halt_state not in states:
            checks["fsm_safe_halt_reachable"] = False
            errors.append("fsm_initial_or_safe_halt_not_in_states")
        else:
            # Build reverse graph to check every reachable state can reach safe_halt_state
            fwd: Dict[str, Set[str]] = {s: set() for s in states}
            rev: Dict[str, Set[str]] = {s: set() for s in states}
            for src, edges in spec.fsm.transitions.items():
                if src not in states:
                    checks["fsm_safe_halt_reachable"] = False
                    errors.append(f"fsm_unknown_source_state:{src}")
                    continue
                for dst in edges.values():
                    if dst not in states:
                        checks["fsm_safe_halt_reachable"] = False
                        errors.append(f"fsm_unknown_target_state:{dst}")
                        continue
                    fwd[src].add(dst)
                    rev[dst].add(src)

            # Forward reachability from initial_state
            reachable: Set[str] = {spec.fsm.initial_state}
            qf: deque[str] = deque([spec.fsm.initial_state])
            while qf:
                cur = qf.popleft()
                for nxt in fwd[cur]:
                    if nxt not in reachable:
                        reachable.add(nxt)
                        qf.append(nxt)

            # Backward reachability from safe_halt_state
            can_halt: Set[str] = {spec.fsm.safe_halt_state}
            qb: deque[str] = deque([spec.fsm.safe_halt_state])
            while qb:
                cur = qb.popleft()
                for prev in rev[cur]:
                    if prev not in can_halt:
                        can_halt.add(prev)
                        qb.append(prev)

            trapped = sorted(reachable - can_halt)
            if trapped:
                checks["fsm_safe_halt_reachable"] = False
                errors.append(f"fsm_states_cannot_reach_safe_halt:{','.join(trapped)}")

    return {
        "ok": len(errors) == 0,
        "domain": spec.domain,
        "verification_scope": "static_spec_only",
        "limitations": (
            "Verifies static bounds, polytope feasibility, and FSM SAFE_HALT reachability only; "
            "does not formally prove dynamic custom_validator or runtime semantics."
        ),
        "checks": checks,
        "errors": errors,
    }


def verify_all_domain_specs(specs: Sequence[DomainExtensionSpec]) -> Dict[str, Any]:
    """Run `verify_domain_spec` over a sequence of domain specs and aggregate results."""
    results = [verify_domain_spec(s) for s in specs]
    all_ok = all(r["ok"] for r in results)
    return {
        "ok": all_ok,
        "verification_scope": "static_spec_only",
        "total": len(results),
        "passed": sum(1 for r in results if r["ok"]),
        "results": results,
    }


__all__ = [
    "DeterministicStateMachine",
    "DisconnectedAutonomyLease",
    "DomainExtensionSpec",
    "FieldBound",
    "HumanAuthorityQuorum",
    "HumanAuthorityTicket",
    "LeaseRegistryCorruptedError",
    "MonotonicPerceptionGate",
    "PerceptionAttestation",
    "PersistentLeaseRegistry",
    "PolytopeConstraint",
    "PreparedDomainEvaluation",
    "StateMachineSpec",
    "TopologyBlastRadiusGuard",
    "UniversalDomainEngine",
    "mint_offline_lease",
    "verify_all_domain_specs",
    "verify_domain_spec",
    "verify_offline_lease",
]
