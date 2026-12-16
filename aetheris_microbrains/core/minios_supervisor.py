"""Mini-OS 22–25: Deadlock-Free Lock Table, Hierarchical Rate Limiter, Tamper-Evident Checkpoints, and Health Supervisor (pure stdlib).

Provides:
  - Mini-OS 22: `ResourceLockTable` with Wait-For Graph (WFG) cycle deadlock prevention and TTL lease reaping.
  - Mini-OS 23: `HierarchicalRateLimiter` cgroup-style parent->child token buckets with atomic all-or-nothing deduction.
  - Mini-OS 24: `MerkleCheckpointStore` locked (`file_lock`), content-addressable, HMAC-attested snapshot DAG (fail-closed on corruption).
  - Mini-OS 25: `HealthEscalationSupervisor` (`HEALTHY -> DEGRADED -> QUARANTINED -> SAFE_HALT`) emitting `PerceptionAttestation`.
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

from .atomic import atomic_replace
from .runtime_paths import file_lock
from .universal_runtime import PerceptionAttestation


# ---------------------------------------------------------------------------
# Mini-OS 22: Wait-For Graph Deadlock-Preventing Resource Lock Table
# ---------------------------------------------------------------------------


@dataclass
class _LockEntry:
    resource_id: str
    mode: str  # "read" | "write"
    holders: Dict[str, float]  # {owner_id: expires_at_s}


class ResourceLockTable:
    """Mini-OS 22: Shared/exclusive resource lock manager with TTL reaping and WFG cycle prevention."""

    def __init__(self) -> None:
        self._locks: Dict[str, _LockEntry] = {}
        # Wait-For edges keyed per waiter & specific waited resource: {waiter_id: {resource_id: {blocker_owner_ids}}}
        self._waits: Dict[str, Dict[str, Set[str]]] = {}

    def _clear_wait_for_resource(self, waiter_id: str, resource_id: str) -> None:
        res_map = self._waits.get(waiter_id)
        if not res_map:
            return
        res_map.pop(resource_id, None)
        if not res_map:
            self._waits.pop(waiter_id, None)

    def _prune_stale_waits(self) -> None:
        """Drop wait edges whose blocker no longer holds the specific awaited resource."""
        for waiter_id in list(self._waits.keys()):
            res_map = self._waits[waiter_id]
            for res_id in list(res_map.keys()):
                entry = self._locks.get(res_id)
                if entry is None:
                    res_map.pop(res_id, None)
                else:
                    res_map[res_id] = res_map[res_id] & set(entry.holders.keys())
                    if not res_map[res_id]:
                        res_map.pop(res_id, None)
            if not res_map:
                self._waits.pop(waiter_id, None)

    def _reap_expired(self, now_s: float) -> None:
        empty_res: List[str] = []
        for res_id, entry in self._locks.items():
            expired_owners = [owner for owner, exp in entry.holders.items() if now_s > exp]
            for owner in expired_owners:
                entry.holders.pop(owner, None)
            if not entry.holders:
                empty_res.append(res_id)
        for res_id in empty_res:
            self._locks.pop(res_id, None)
        self._prune_stale_waits()

    def _blocked_by(self, owner_id: str) -> Set[str]:
        out: Set[str] = set()
        for blockers in self._waits.get(owner_id, {}).values():
            out.update(blockers)
        return out

    def _find_cycle_if_waiting(self, requester: str, blockers: Set[str]) -> Optional[List[str]]:
        """Check whether adding edges `requester -> b` for `b in blockers` forms a Wait-For cycle."""
        for start_blocker in sorted(blockers):
            if start_blocker == requester:
                return [requester, requester]
            q: deque[Tuple[str, List[str]]] = deque([(start_blocker, [requester, start_blocker])])
            visited: Set[str] = {start_blocker}
            while q:
                cur, path = q.popleft()
                for nxt in sorted(self._blocked_by(cur)):
                    if nxt == requester:
                        return [*path, requester]
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append((nxt, [*path, nxt]))
        return None

    def acquire(
        self,
        resource_id: str,
        owner_id: str,
        *,
        mode: str = "write",
        ttl_s: float = 30.0,
        wait: bool = True,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        res = str(resource_id).strip()
        owner = str(owner_id).strip()
        m = str(mode).strip().lower()
        if not res or not owner or m not in {"read", "write"}:
            return {"acquired": False, "deadlock_detected": False, "reason": "invalid_lock_request"}
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not math.isfinite(float(ttl_s)) or ttl_s <= 0.0:
            return {"acquired": False, "deadlock_detected": False, "reason": "invalid_lock_ttl"}

        ts = float(time.time() if now_s is None else now_s)
        self._reap_expired(ts)
        exp = ts + float(ttl_s)
        cur = self._locks.get(res)

        if cur is None:
            self._locks[res] = _LockEntry(resource_id=res, mode=m, holders={owner: exp})
            self._clear_wait_for_resource(owner, res)
            return {"acquired": True, "deadlock_detected": False, "mode": m, "expires_at_s": exp}

        # Re-entrant renewal / upgrade when sole holder
        if set(cur.holders.keys()) == {owner}:
            cur.mode = "write" if (cur.mode == "write" or m == "write") else "read"
            cur.holders[owner] = exp
            self._clear_wait_for_resource(owner, res)
            return {"acquired": True, "deadlock_detected": False, "mode": cur.mode, "expires_at_s": exp}

        # Compatible shared read lock
        if cur.mode == "read" and m == "read":
            cur.holders[owner] = exp
            self._clear_wait_for_resource(owner, res)
            return {"acquired": True, "deadlock_detected": False, "mode": "read", "expires_at_s": exp}

        blockers = {h for h in cur.holders.keys() if h != owner}
        if not wait:
            return {"acquired": False, "deadlock_detected": False, "reason": "resource_busy", "blockers": sorted(blockers)}

        cycle = self._find_cycle_if_waiting(owner, blockers)
        if cycle is not None:
            return {
                "acquired": False,
                "deadlock_detected": True,
                "reason": "wait_for_graph_cycle_detected",
                "cycle": cycle,
            }
        self._waits.setdefault(owner, {})[res] = set(blockers)
        return {
            "acquired": False,
            "deadlock_detected": False,
            "waiting": True,
            "reason": "queued_in_wait_graph",
            "blockers": sorted(blockers),
        }

    def release(self, resource_id: str, owner_id: str) -> bool:
        res = str(resource_id).strip()
        owner = str(owner_id).strip()
        entry = self._locks.get(res)
        if entry is None or owner not in entry.holders:
            return False
        entry.holders.pop(owner, None)
        if not entry.holders:
            self._locks.pop(res, None)
        self._prune_stale_waits()
        return True


# ---------------------------------------------------------------------------
# Mini-OS 23: Cgroup-Style Hierarchical Token-Bucket Rate & Burst Limiter
# ---------------------------------------------------------------------------


@dataclass
class _BucketNode:
    node_id: str
    rate_per_s: float
    burst: float
    tokens: float
    last_refill_s: float
    parent_id: Optional[str] = None


class HierarchicalRateLimiter:
    """Mini-OS 23: Atomic hierarchical token-bucket limiter across parent->child agent trees."""

    def __init__(self) -> None:
        self._nodes: Dict[str, _BucketNode] = {}

    def register_bucket(
        self,
        node_id: str,
        *,
        rate_per_s: float,
        burst: float,
        parent_id: Optional[str] = None,
        now_s: Optional[float] = None,
    ) -> None:
        nid = str(node_id).strip()
        if not nid or rate_per_s <= 0.0 or burst <= 0.0:
            raise ValueError("Invalid bucket parameters")
        if parent_id is not None and str(parent_id) not in self._nodes:
            raise KeyError(f"Unknown parent bucket: {parent_id}")
        ts = float(time.monotonic() if now_s is None else now_s)
        self._nodes[nid] = _BucketNode(
            node_id=nid,
            rate_per_s=float(rate_per_s),
            burst=float(burst),
            tokens=float(burst),
            last_refill_s=ts,
            parent_id=str(parent_id) if parent_id is not None else None,
        )

    def consume(self, node_id: str, amount: float = 1.0, *, now_s: Optional[float] = None) -> Dict[str, Any]:
        nid = str(node_id).strip()
        if nid not in self._nodes:
            return {"allowed": False, "reason": f"unknown_bucket:{nid}"}
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(float(amount)) or amount < 0.0:
            return {"allowed": False, "reason": "invalid_consume_amount"}

        ts = float(time.monotonic() if now_s is None else now_s)
        chain: List[_BucketNode] = []
        seen: Set[str] = set()
        cur_id: Optional[str] = nid
        while cur_id is not None:
            if cur_id in seen:
                return {"allowed": False, "reason": "hierarchy_cycle_detected"}
            seen.add(cur_id)
            node = self._nodes[cur_id]
            elapsed = max(0.0, ts - node.last_refill_s)
            node.tokens = min(node.burst, node.tokens + elapsed * node.rate_per_s)
            node.last_refill_s = ts
            chain.append(node)
            cur_id = node.parent_id

        req = float(amount)
        for node in chain:
            if node.tokens + 1e-12 < req:
                deficit = req - node.tokens
                retry_s = deficit / node.rate_per_s
                return {
                    "allowed": False,
                    "throttled_by": node.node_id,
                    "retry_after_s": round(retry_s, 6),
                    "reason": f"rate_limit_exceeded:{node.node_id}",
                }

        # Atomic deduction across entire ancestor chain ONLY after every ancestor succeeded
        for node in chain:
            node.tokens = max(0.0, node.tokens - req)
        return {
            "allowed": True,
            "remaining_tokens": round(self._nodes[nid].tokens, 6),
            "root_remaining_tokens": round(chain[-1].tokens, 6),
        }


# ---------------------------------------------------------------------------
# Mini-OS 24: Fail-Closed Content-Addressable Merkle Checkpoint Store
# ---------------------------------------------------------------------------


class CheckpointCorruptedError(RuntimeError):
    """Raised fail-closed when a persisted checkpoint fails JSON, SHA-256, or HMAC verification."""


class MerkleCheckpointStore:
    """Mini-OS 24: Locked, content-addressable, HMAC-signed snapshot DAG store."""

    def __init__(self, store_path: Union[str, Path], *, root_secret: Union[str, bytes]) -> None:
        self.path = Path(store_path)
        self._key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
        if not self._key:
            raise ValueError("root_secret must be non-empty")

    @staticmethod
    def _canonical_bytes(obj: Any) -> bytes:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")

    def _sign_entry(self, entry_without_sig: Mapping[str, Any]) -> str:
        return hmac.new(self._key, b"aetheris-ckpt-v1|" + self._canonical_bytes(entry_without_sig), hashlib.sha256).hexdigest()

    def _load_unlocked(self) -> Dict[str, Dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CheckpointCorruptedError(f"corrupted_checkpoint_store:{self.path}:{exc}") from exc
        if not isinstance(raw, dict):
            raise CheckpointCorruptedError(f"invalid_checkpoint_store_root:{self.path}")
        return raw

    def _save_unlocked(self, store: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=str(self.path.parent))
        try:
            if os.name != "nt":
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(self._canonical_bytes(store).decode("utf-8") + "\n")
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

    def save_checkpoint(
        self,
        *,
        session_id: str,
        state: Mapping[str, Any],
        parent_checkpoint_id: Optional[str] = None,
        created_at_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        state_copy = copy.deepcopy(dict(state))
        state_sha = hashlib.sha256(self._canonical_bytes(state_copy)).hexdigest()
        ts = round(float(time.time() if created_at_s is None else created_at_s), 6)
        parent_id = str(parent_checkpoint_id or "0" * 64)
        ckpt_id = hashlib.sha256(f"{session_id}|{parent_id}|{state_sha}|{ts}".encode("utf-8")).hexdigest()

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.path):
            store = self._load_unlocked()
            if parent_checkpoint_id is not None and parent_id not in store:
                raise KeyError(f"Unknown parent_checkpoint_id: {parent_id}")
            body = {
                "checkpoint_id": ckpt_id,
                "session_id": str(session_id),
                "parent_checkpoint_id": parent_id,
                "state_sha256": state_sha,
                "created_at_s": ts,
                "state": state_copy,
            }
            sig = self._sign_entry(body)
            store[ckpt_id] = {**body, "_hmac": sig}
            self._save_unlocked(store)
        return {"checkpoint_id": ckpt_id, "state_sha256": state_sha, "parent_checkpoint_id": parent_id}

    def restore_checkpoint(self, checkpoint_id: str) -> Dict[str, Any]:
        cid = str(checkpoint_id).strip()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.path):
            store = self._load_unlocked()
            rec = store.get(cid)
            if not isinstance(rec, dict):
                raise KeyError(f"Checkpoint not found: {cid}")
            provided_sig = str(rec.get("_hmac") or "")
            body = {k: v for k, v in rec.items() if k != "_hmac"}
            expected_sig = self._sign_entry(body)
            if not provided_sig or not hmac.compare_digest(provided_sig, expected_sig):
                raise CheckpointCorruptedError(f"checkpoint_hmac_mismatch:{cid}")
            state_obj = body.get("state")
            if not isinstance(state_obj, dict):
                raise CheckpointCorruptedError(f"checkpoint_state_invalid:{cid}")
            actual_sha = hashlib.sha256(self._canonical_bytes(state_obj)).hexdigest()
            if actual_sha != str(body.get("state_sha256") or ""):
                raise CheckpointCorruptedError(f"checkpoint_content_hash_mismatch:{cid}")
            return copy.deepcopy(state_obj)


# ---------------------------------------------------------------------------
# Mini-OS 25: Subsystem Health & Circuit-Breaker Escalation Supervisor
# ---------------------------------------------------------------------------


class HealthEscalationSupervisor:
    """Mini-OS 25: Tracks subsystem failures/heartbeats and emits monotonic `PerceptionAttestation`."""

    STATES = ("HEALTHY", "DEGRADED", "QUARANTINED", "SAFE_HALT")

    def __init__(
        self,
        *,
        window_s: float = 60.0,
        degraded_failures: int = 2,
        quarantine_failures: int = 4,
        halt_failures: int = 6,
        heartbeat_timeout_s: float = 30.0,
    ) -> None:
        self.window_s = float(window_s)
        self.degraded_failures = max(1, int(degraded_failures))
        self.quarantine_failures = max(self.degraded_failures + 1, int(quarantine_failures))
        self.halt_failures = max(self.quarantine_failures + 1, int(halt_failures))
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self._failures: Dict[str, List[float]] = {}
        self._last_heartbeat: Dict[str, float] = {}
        self._latched_halt: Set[str] = set()

    def record_heartbeat(self, subsystem: str, *, now_s: Optional[float] = None) -> None:
        ts = float(time.time() if now_s is None else now_s)
        self._last_heartbeat[str(subsystem)] = ts

    def record_failure(self, subsystem: str, *, now_s: Optional[float] = None) -> str:
        sub = str(subsystem)
        ts = float(time.time() if now_s is None else now_s)
        ev = [t for t in self._failures.get(sub, []) if ts - t <= self.window_s]
        ev.append(ts)
        self._failures[sub] = ev
        if len(ev) >= self.halt_failures:
            self._latched_halt.add(sub)
        return self.evaluate_state(sub, now_s=ts)["state"]

    def reset_subsystem(self, subsystem: str) -> None:
        sub = str(subsystem)
        self._failures.pop(sub, None)
        self._latched_halt.discard(sub)

    def evaluate_state(self, subsystem: str, *, now_s: Optional[float] = None) -> Dict[str, Any]:
        sub = str(subsystem)
        ts = float(time.time() if now_s is None else now_s)
        if sub in self._latched_halt:
            return {"subsystem": sub, "state": "SAFE_HALT", "recent_failures": len(self._failures.get(sub, ())), "hb_stale": False}

        ev = [t for t in self._failures.get(sub, []) if ts - t <= self.window_s]
        self._failures[sub] = ev
        hb = self._last_heartbeat.get(sub)
        hb_stale = hb is not None and (ts - hb) > self.heartbeat_timeout_s

        n_fail = len(ev)
        if n_fail >= self.halt_failures:
            self._latched_halt.add(sub)
            state = "SAFE_HALT"
        elif n_fail >= self.quarantine_failures or hb_stale:
            state = "QUARANTINED"
        elif n_fail >= self.degraded_failures:
            state = "DEGRADED"
        else:
            state = "HEALTHY"
        return {"subsystem": sub, "state": state, "recent_failures": n_fail, "hb_stale": hb_stale}

    def to_perception_attestation(self, subsystem: str, *, now_s: Optional[float] = None) -> PerceptionAttestation:
        """Map discrete supervisor state to symbolic confidence/tightening policy constants (not empirical distributions)."""
        ts = float(time.time() if now_s is None else now_s)
        st = self.evaluate_state(subsystem, now_s=ts)
        s_name = st["state"]
        if s_name == "SAFE_HALT":
            return PerceptionAttestation(source=str(subsystem), confidence=0.0, anomaly_score=1.0, tightening_factor=0.0, observed_at_s=ts)
        if s_name == "QUARANTINED":
            return PerceptionAttestation(source=str(subsystem), confidence=0.3, anomaly_score=0.82, tightening_factor=0.25, observed_at_s=ts)
        if s_name == "DEGRADED":
            return PerceptionAttestation(source=str(subsystem), confidence=0.7, anomaly_score=0.45, tightening_factor=0.5, observed_at_s=ts)
        return PerceptionAttestation(source=str(subsystem), confidence=1.0, anomaly_score=0.0, tightening_factor=1.0, observed_at_s=ts)


__all__ = [
    "CheckpointCorruptedError",
    "HealthEscalationSupervisor",
    "HierarchicalRateLimiter",
    "MerkleCheckpointStore",
    "ResourceLockTable",
]
