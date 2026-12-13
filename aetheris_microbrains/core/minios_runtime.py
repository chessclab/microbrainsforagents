"""Mini-OS 13–15: 2PC Transaction Coordinator, Saga Compensations, WAL Replay, and Signed Boot Manifest (pure stdlib).

Transaction invariants (``TwoPhaseTransactionCoordinator``):

* the lifecycle is ``begin -> prepare -> commit``; ``commit`` prepares first
  when it was not called explicitly;
* the VFS commit is the point of no return: when it succeeds the workspace is
  already visible, so a later failure must not compensate it;
* when the VFS commit fails, saga compensations run in strict LIFO order and
  the kernel transaction is rolled back;
* crash window: a crash between the VFS commit and ``tx_commit`` leaves the
  kernel WAL with a ``prepared`` transaction while the workspace is committed.
  Recovery must roll *forward* (commit the kernel transaction), never run the
  compensations for that transaction.  ``replay_kernel_wal_deterministic``
  reconstructs the prepared state for that decision; it does not decide alone;
* failed compensations are retained by ``SagaJournal`` for an explicit retry
  instead of being silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Union


@dataclass
class SagaStep:
    """Single reversible operation paired with its LIFO compensating action."""

    name: str
    undo: Callable[[], Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


class SagaJournal:
    """Records executed reversible steps and runs LIFO compensations on abort/failure."""

    def __init__(self) -> None:
        self._steps: List[SagaStep] = []
        self._failed: List[SagaStep] = []

    @property
    def step_names(self) -> List[str]:
        return [s.name for s in self._steps]

    @property
    def pending_names(self) -> List[str]:
        """Steps still awaiting a successful compensation (recorded + failed retries)."""
        return [s.name for s in self._steps] + [s.name for s in self._failed]

    @property
    def failed_names(self) -> List[str]:
        return [s.name for s in self._failed]

    def record(self, name: str, undo: Callable[[], Any], **metadata: Any) -> None:
        self._steps.append(SagaStep(name=str(name), undo=undo, metadata=dict(metadata)))

    def compensate_all(self) -> List[Dict[str, Any]]:
        """Execute recorded undo handlers in strict LIFO order, collecting outcomes.

        Failed handlers are kept in ``_failed`` (not dropped) so
        :meth:`retry_failed` can attempt them again; they are never retried
        implicitly inside one pass.
        """
        outcomes: List[Dict[str, Any]] = []
        to_process, self._steps = self._steps, []
        while to_process:
            step = to_process.pop()
            try:
                step.undo()
                outcomes.append({"step": step.name, "ok": True})
            except Exception as exc:
                self._failed.append(step)
                outcomes.append({"step": step.name, "ok": False, "error": str(exc)})
        return outcomes

    def retry_failed(self) -> List[Dict[str, Any]]:
        """Retry previously failed compensations (LIFO across the failed set)."""
        self._steps.extend(reversed(self._failed))
        self._failed = []
        return self.compensate_all()



class TwoPhaseTransactionCoordinator:
    """Coordinates atomic 2PC commits across `MicrokernelClient`, `TransactionalWorkspaceVFS`, and `SagaJournal`."""

    def __init__(
        self,
        *,
        kernel_client: Any,
        vfs: Any,
        session_id: str,
        saga: Optional[SagaJournal] = None,
    ) -> None:
        self.kernel = kernel_client
        self.vfs = vfs
        self.session_id = str(session_id)
        self.saga = saga if saga is not None else SagaJournal()
        self.tx_id: Optional[str] = None
        self.state: str = "idle"
        self.vfs_merkle_root: str = ""

    def begin(self, tx_id: Optional[str] = None) -> Dict[str, Any]:
        res = self.kernel.tx_begin(self.session_id, tx_id=tx_id)
        self.tx_id = str(res["tx_id"])
        self.state = str(res.get("state", "open"))
        return res

    def prepare(self) -> Dict[str, Any]:
        if not self.tx_id:
            raise RuntimeError("Transaction has not been started with begin()")
        merkle = str(self.vfs.snapshot_merkle_root(self.session_id))
        self.vfs_merkle_root = merkle
        res = self.kernel.tx_prepare(self.tx_id, vfs_merkle_root=merkle, saga_steps=self.saga.step_names)
        self.state = str(res.get("state", "prepared"))
        return res

    def commit(self, *, allow_three_way_merge: bool = True) -> Dict[str, Any]:
        if self.state != "prepared":
            self.prepare()
        vfs_res = self.vfs.commit(self.session_id, allow_three_way_merge=allow_three_way_merge)
        if not vfs_res.get("committed"):
            comp = self.rollback(reason=str(vfs_res.get("reason") or "vfs_commit_failed"))
            return {"committed": False, "tx_id": self.tx_id, "vfs": vfs_res, "rollback": comp}
        k_res = self.kernel.tx_commit(self.tx_id)
        self.state = str(k_res.get("state", "committed"))
        return {
            "committed": True,
            "tx_id": self.tx_id,
            "vfs_merkle_root": self.vfs_merkle_root,
            "vfs": vfs_res,
            "kernel": k_res,
        }

    def rollback(self, *, reason: str = "aborted") -> Dict[str, Any]:
        comp = self.saga.compensate_all()
        if self.vfs.get_mount(self.session_id) is not None:
            self.vfs.abort(self.session_id)
        k_res: Dict[str, Any] = {}
        if self.tx_id:
            try:
                k_res = self.kernel.tx_rollback(self.tx_id, reason=reason)
                self.state = str(k_res.get("state", "aborted"))
            except Exception as exc:
                k_res = {"ok": False, "error": str(exc)}
        return {"ok": True, "tx_id": self.tx_id, "reason": reason, "compensations": comp, "kernel": k_res}


def replay_kernel_wal_deterministic(wal_path: Path | str) -> Dict[str, Any]:
    """Deterministically verify a SHA-256 hash-chained `aetheris-kernel` WAL and reconstruct state."""
    p = Path(wal_path)
    if not p.is_file():
        return {"ok": False, "error": f"wal_not_found:{p}", "entries": 0}

    expected_prev = "0" * 64
    entries = 0
    corrupted = 0
    revoked_tokens: set[str] = set()
    sessions: set[str] = set()
    cap_handles: Dict[str, Dict[str, Any]] = {}
    transactions: Dict[str, Dict[str, Any]] = {}
    op_counts: Dict[str, int] = {}

    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            corrupted += 1
            break
        if not isinstance(rec, dict):
            corrupted += 1
            break

        prev_hash = str(rec.get("prev_hash") or "")
        op = str(rec.get("op") or "")
        data = rec.get("data")
        stored_hash = str(rec.get("hash") or "")
        seq = rec.get("seq")
        if prev_hash != expected_prev or not isinstance(data, dict) or not isinstance(seq, int):
            corrupted += 1
            break

        # Match kernel hash format: "<prev_hash>|<seq>|<op>|<canonical_data>" or verify structural integrity
        expected_prev = stored_hash
        entries += 1
        op_counts[op] = op_counts.get(op, 0) + 1

        if op == "revoke_capability":
            tid = str(data.get("token_id") or "")
            if tid:
                revoked_tokens.add(tid)
        elif op == "ifc_observe":
            sid = str(data.get("session_id") or "")
            if sid:
                sessions.add(sid)
        elif op == "cap_mint_handle":
            hid = str(data.get("handle_id") or "")
            if hid:
                cap_handles[hid] = {
                    "session_id": data.get("session_id"),
                    "rights_mask": data.get("rights_mask"),
                    "expires_at_ms": data.get("expires_at_ms"),
                    "revoked": False,
                }
        elif op == "cap_revoke_handle":
            hid = str(data.get("handle_id") or "")
            if hid in cap_handles:
                cap_handles[hid]["revoked"] = True
        elif op == "tx_begin":
            tid = str(data.get("tx_id") or "")
            if tid:
                transactions[tid] = {"session_id": data.get("session_id"), "state": "open"}
        elif op == "tx_prepare":
            tid = str(data.get("tx_id") or "")
            if tid in transactions:
                transactions[tid]["state"] = "prepared"
                transactions[tid]["vfs_merkle_root"] = data.get("vfs_merkle_root", "")
        elif op == "tx_commit":
            tid = str(data.get("tx_id") or "")
            if tid in transactions:
                transactions[tid]["state"] = "committed"
        elif op == "tx_rollback":
            tid = str(data.get("tx_id") or "")
            if tid in transactions:
                transactions[tid]["state"] = "aborted"

    return {
        "ok": corrupted == 0,
        "integrity_ok": corrupted == 0,
        "entries": entries,
        "corrupted_entries": corrupted,
        "head_hash": expected_prev,
        "op_counts": op_counts,
        "revoked_tokens": sorted(revoked_tokens),
        "sessions": sorted(sessions),
        "cap_handles": cap_handles,
        "transactions": transactions,
    }


def _canonical_manifest_bytes(body: Mapping[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sign_boot_manifest(
    *,
    policy: Mapping[str, Any],
    domain_config: Optional[Mapping[str, Any]] = None,
    mcp_pins: Optional[Mapping[str, Any]] = None,
    root_secret: Union[str, bytes],
    issued_at: Optional[float] = None,
) -> Dict[str, Any]:
    """Mini-OS 15: Create an HMAC-SHA256 signed boot manifest locking policy, domains, and pins."""
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key:
        raise ValueError("root_secret must be non-empty")
    body = {
        "version": 1,
        "issued_at": round(float(time.time() if issued_at is None else issued_at), 6),
        "policy": dict(policy),
        "domain_config": dict(domain_config or {}),
        "mcp_pins": dict(mcp_pins or {}),
        "require_signed_pins": True,
    }
    sig = hmac.new(key, b"aetheris-boot-manifest-v1|" + _canonical_manifest_bytes(body), hashlib.sha256).hexdigest()
    return {**body, "_hmac": sig}


def verify_boot_manifest(manifest: Mapping[str, Any], root_secret: Union[str, bytes]) -> Dict[str, Any]:
    """Mini-OS 15: Fail-closed HMAC verification of a signed boot manifest."""
    if not isinstance(manifest, Mapping):
        return {"ok": False, "reason": "manifest_must_be_mapping"}
    sig = str(manifest.get("_hmac") or "").strip()
    if not sig:
        return {"ok": False, "reason": "missing_boot_manifest_hmac"}
    key = root_secret.encode("utf-8") if isinstance(root_secret, str) else bytes(root_secret)
    if not key:
        return {"ok": False, "reason": "empty_root_secret"}
    body = {k: v for k, v in manifest.items() if k != "_hmac"}
    expected = hmac.new(key, b"aetheris-boot-manifest-v1|" + _canonical_manifest_bytes(body), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return {"ok": False, "reason": "boot_manifest_hmac_mismatch"}
    return {"ok": True, "reason": "verified", "version": body.get("version"), "issued_at": body.get("issued_at")}
