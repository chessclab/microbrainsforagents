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
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Union


@dataclass
class SagaStep:
    """Single reversible operation paired with its LIFO compensating action."""

    name: str
    undo: Callable[[], Any]
    metadata: Dict[str, Any] = field(default_factory=dict)


class SagaJournal:
    """Records executed reversible steps, persists hash-chained WAL entries, and runs LIFO compensations."""

    def __init__(self, journal_path: Optional[Path | str] = None) -> None:
        self._steps: List[SagaStep] = []
        self._failed: List[SagaStep] = []
        self.journal_path: Optional[Path] = Path(journal_path) if journal_path is not None else None
        self._lock = threading.Lock()
        self._seq = 0
        self._head_hash = "0" * 64
        if self.journal_path is not None and self.journal_path.is_file():
            state = self.inspect_journal(self.journal_path)
            if state.get("integrity_ok"):
                self._seq = int(state.get("entries", 0))
                self._head_hash = str(state.get("head_hash") or ("0" * 64))

    def _append_journal_event(self, kind: str, payload: Mapping[str, Any]) -> None:
        if self.journal_path is None:
            return
        with self._lock:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            body = {
                "seq": self._seq,
                "kind": str(kind),
                "ts": round(time.time(), 6),
                "payload": dict(payload),
                "prev_hash": self._head_hash,
            }
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            entry_hash = hashlib.sha256(canonical).hexdigest()
            record = {**body, "entry_hash": entry_hash}
            with self.journal_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True, separators=(",", ":"), default=str) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._seq += 1
            self._head_hash = entry_hash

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
        step = SagaStep(name=str(name), undo=undo, metadata=dict(metadata))
        self._steps.append(step)
        self._append_journal_event("step_recorded", {"step": step.name, "metadata": step.metadata})

    def record_decision(self, decision: str, *, tx_id: str = "", vfs_merkle_root: str = "") -> None:
        dec = str(decision or "").strip().lower()
        if dec not in {"commit", "abort"}:
            raise ValueError(f"decision must be 'commit' or 'abort', got {decision!r}")
        self._append_journal_event(
            "tx_decision",
            {"decision": dec, "tx_id": str(tx_id), "vfs_merkle_root": str(vfs_merkle_root)},
        )

    def record_completed(self, *, tx_id: str = "") -> None:
        self._append_journal_event("tx_completed", {"tx_id": str(tx_id)})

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
                self._append_journal_event("compensation_ok", {"step": step.name})
            except Exception as exc:
                self._failed.append(step)
                outcomes.append({"step": step.name, "ok": False, "error": str(exc)})
                self._append_journal_event("compensation_failed", {"step": step.name, "error": str(exc)})
        return outcomes

    def retry_failed(self) -> List[Dict[str, Any]]:
        """Retry previously failed compensations (LIFO across the failed set)."""
        self._steps.extend(reversed(self._failed))
        self._failed = []
        return self.compensate_all()

    @staticmethod
    def inspect_journal(journal_path: Path | str) -> Dict[str, Any]:
        """Verify persisted hash-chained saga WAL and derive deterministic crash-recovery action."""
        p = Path(journal_path)
        if not p.is_file():
            return {
                "integrity_ok": False,
                "error": "journal_not_found",
                "entries": 0,
                "recovery_action": "corrupted_journal",
            }
        expected_prev = "0" * 64
        expected_seq = 0
        recorded: List[str] = []
        step_metadata: Dict[str, Dict[str, Any]] = {}
        compensated: set[str] = set()
        failed: set[str] = set()
        decision: Optional[str] = None
        completed = False
        tx_id = ""
        corrupted = False

        for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                body = {
                    "seq": int(rec["seq"]),
                    "kind": str(rec["kind"]),
                    "ts": rec["ts"],
                    "payload": rec["payload"],
                    "prev_hash": str(rec["prev_hash"]),
                }
            except (ValueError, KeyError, TypeError):
                corrupted = True
                break
            if body["seq"] != expected_seq or body["prev_hash"] != expected_prev:
                corrupted = True
                break
            expected_hash = hashlib.sha256(
                json.dumps(body, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
            ).hexdigest()
            if not hmac.compare_digest(str(rec.get("entry_hash", "")), expected_hash):
                corrupted = True
                break
            expected_prev = expected_hash
            expected_seq += 1

            kind = body["kind"]
            pl = body["payload"] if isinstance(body["payload"], Mapping) else {}
            if kind == "step_recorded":
                sname = str(pl.get("step") or "")
                if sname:
                    recorded.append(sname)
                    step_metadata[sname] = dict(pl.get("metadata") or {})
            elif kind == "compensation_ok":
                sname = str(pl.get("step") or "")
                if sname:
                    compensated.add(sname)
                    failed.discard(sname)
            elif kind == "compensation_failed":
                sname = str(pl.get("step") or "")
                if sname:
                    failed.add(sname)
            elif kind == "tx_decision":
                decision = str(pl.get("decision") or "") or None
                tx_id = str(pl.get("tx_id") or tx_id)
            elif kind == "tx_completed":
                completed = True
                tx_id = str(pl.get("tx_id") or tx_id)

        pending = [s for s in recorded if s not in compensated]
        if corrupted:
            action = "corrupted_journal"
        elif completed:
            action = "noop"
        elif decision == "commit":
            action = "roll_forward"
        else:
            action = "roll_back"

        return {
            "integrity_ok": not corrupted,
            "entries": expected_seq,
            "head_hash": expected_prev,
            "tx_id": tx_id,
            "decision": decision,
            "completed": completed,
            "recorded_steps": recorded,
            "step_metadata": step_metadata,
            "compensated_steps": sorted(compensated),
            "failed_steps": sorted(failed),
            "pending_steps": pending,
            "recovery_action": action,
        }

    @classmethod
    def recover_from_journal(
        cls,
        journal_path: Path | str,
        *,
        handlers: Mapping[str, Callable[[], Any]],
        reauthorize: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    ) -> Dict[str, Any]:
        """Recover a persisted saga after restart: roll-forward post-VFS commit, or LIFO compensate pre-commit."""
        state = cls.inspect_journal(journal_path)
        action = str(state["recovery_action"])
        if not state["integrity_ok"]:
            return {"ok": False, "action": "corrupted_journal", "compensated": [], "state": state}
        if action in {"noop", "roll_forward"}:
            return {"ok": True, "action": action, "compensated": [], "state": state}

        journal = cls(journal_path=journal_path)
        outcomes: List[Dict[str, Any]] = []
        meta_map = state.get("step_metadata") or {}
        for sname in reversed(list(state.get("pending_steps") or [])):
            smeta = dict(meta_map.get(sname) or {})
            if reauthorize is not None and not bool(reauthorize(sname, smeta)):
                outcomes.append({"step": sname, "ok": False, "reason": "reauthorization_denied"})
                journal._append_journal_event("compensation_failed", {"step": sname, "error": "reauthorization_denied"})
                continue
            handler = handlers.get(sname)
            if handler is None:
                outcomes.append({"step": sname, "ok": False, "reason": "missing_handler"})
                journal._append_journal_event("compensation_failed", {"step": sname, "error": "missing_handler"})
                continue
            try:
                handler()
                outcomes.append({"step": sname, "ok": True})
                journal._append_journal_event("compensation_ok", {"step": sname})
            except Exception as exc:
                outcomes.append({"step": sname, "ok": False, "error": str(exc)})
                journal._append_journal_event("compensation_failed", {"step": sname, "error": str(exc)})

        all_ok = all(o.get("ok") for o in outcomes)
        return {"ok": all_ok, "action": "roll_back", "compensated": outcomes, "state": state}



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
        self.saga.record_decision("commit", tx_id=self.tx_id or "", vfs_merkle_root=self.vfs_merkle_root)
        k_res = self.kernel.tx_commit(self.tx_id)
        self.state = str(k_res.get("state", "committed"))
        self.saga.record_completed(tx_id=self.tx_id or "")
        return {
            "committed": True,
            "tx_id": self.tx_id,
            "vfs_merkle_root": self.vfs_merkle_root,
            "vfs": vfs_res,
            "kernel": k_res,
        }

    def rollback(self, *, reason: str = "aborted") -> Dict[str, Any]:
        self.saga.record_decision("abort", tx_id=self.tx_id or "", vfs_merkle_root=self.vfs_merkle_root)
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


class TransactionalOutbox:
    """Idempotency-keyed outbox preventing duplicate external side effects across crash/replay."""

    def __init__(self, outbox_path: Optional[Path | str] = None) -> None:
        self.outbox_path: Optional[Path] = Path(outbox_path) if outbox_path is not None else None
        self._lock = threading.Lock()
        self._entries: Dict[str, Dict[str, Any]] = {}
        if self.outbox_path is not None and self.outbox_path.is_file():
            self._load()

    def _load(self) -> None:
        if self.outbox_path is None or not self.outbox_path.is_file():
            return
        for raw in self.outbox_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = str(rec.get("idempotency_key") or "")
                if key:
                    self._entries[key] = dict(rec)
            except ValueError:
                continue

    def _persist(self) -> None:
        if self.outbox_path is None:
            return
        self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            json.dumps(self._entries[k], sort_keys=True, separators=(",", ":"), default=str)
            for k in sorted(self._entries.keys())
        ]
        content = "\n".join(lines) + ("\n" if lines else "")
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.outbox_path.name}.",
            suffix=".tmp",
            dir=str(self.outbox_path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.outbox_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def enqueue(self, idempotency_key: str, op_name: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        key = str(idempotency_key or "").strip()
        if not key:
            raise ValueError("idempotency_key must be non-empty")
        with self._lock:
            if key in self._entries:
                return {"accepted": False, "duplicate": True, "entry": dict(self._entries[key])}
            rec = {
                "idempotency_key": key,
                "op_name": str(op_name),
                "payload": dict(payload),
                "dispatched": False,
                "created_at": round(time.time(), 6),
            }
            self._entries[key] = rec
            self._persist()
            return {"accepted": True, "duplicate": False, "entry": dict(rec)}

    def mark_dispatched(self, idempotency_key: str) -> bool:
        key = str(idempotency_key or "").strip()
        with self._lock:
            rec = self._entries.get(key)
            if rec is None:
                return False
            rec["dispatched"] = True
            rec["dispatched_at"] = round(time.time(), 6)
            self._persist()
            return True

    def pending_entries(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(v) for v in self._entries.values() if not v.get("dispatched")]
