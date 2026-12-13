"""Recovery contracts for Mini-OS saga compensation and kernel WAL replay (MB-003/MB-007)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aetheris_microbrains.core.minios_runtime import (
    SagaJournal,
    TwoPhaseTransactionCoordinator,
    replay_kernel_wal_deterministic,
)


class _FakeVFS:
    def __init__(self, *, commit_ok: bool = True) -> None:
        self.commit_ok = commit_ok
        self.aborted = False
        self.mounted = True

    def snapshot_merkle_root(self, _session_id):
        return "m" * 64

    def commit(self, _session_id, allow_three_way_merge=True):
        return {"committed": self.commit_ok, "reason": "" if self.commit_ok else "conflict"}

    def get_mount(self, _session_id):
        return object() if self.mounted else None

    def abort(self, _session_id):
        self.aborted = True
        self.mounted = False


class _FakeKernel:
    def __init__(self) -> None:
        self.calls = []

    def tx_begin(self, session_id, tx_id=None):
        self.calls.append(("begin", session_id))
        return {"tx_id": tx_id or "tx-1", "state": "open"}

    def tx_prepare(self, tx_id, vfs_merkle_root="", saga_steps=()):
        self.calls.append(("prepare", tx_id, tuple(saga_steps)))
        return {"state": "prepared"}

    def tx_commit(self, tx_id):
        self.calls.append(("commit", tx_id))
        return {"state": "committed"}

    def tx_rollback(self, tx_id, reason="aborted"):
        self.calls.append(("rollback", tx_id, reason))
        return {"state": "aborted"}


def test_saga_lifo_and_failed_compensation_is_retained():
    journal = SagaJournal()
    order = []
    attempts = {"flaky": 0}

    def flaky():
        attempts["flaky"] += 1
        order.append(f"flaky{attempts['flaky']}")
        if attempts["flaky"] == 1:
            raise RuntimeError("transient")

    journal.record("first", lambda: order.append("first"))
    journal.record("flaky", flaky)

    outcomes = journal.compensate_all()
    assert order == ["flaky1", "first"]
    assert outcomes == [
        {"step": "flaky", "ok": False, "error": "transient"},
        {"step": "first", "ok": True},
    ]
    # The failed undo is not silently dropped.
    assert journal.failed_names == ["flaky"]
    assert journal.pending_names == ["flaky"]

    retried = journal.retry_failed()
    assert order[-1] == "flaky2"
    assert retried == [{"step": "flaky", "ok": True}]
    assert journal.pending_names == []


def test_commit_failure_compensates_and_rolls_back():
    saga = SagaJournal()
    undone = []
    saga.record("step", lambda: undone.append("undo"))
    kernel = _FakeKernel()
    vfs = _FakeVFS(commit_ok=False)
    coord = TwoPhaseTransactionCoordinator(kernel_client=kernel, vfs=vfs, session_id="s", saga=saga)
    coord.begin()
    result = coord.commit()
    assert result["committed"] is False
    assert undone == ["undo"]
    assert vfs.aborted is True
    assert ("rollback", "tx-1", "conflict") in kernel.calls


def test_commit_without_begin_is_rejected():
    coord = TwoPhaseTransactionCoordinator(kernel_client=_FakeKernel(), vfs=_FakeVFS(), session_id="s")
    with pytest.raises(RuntimeError):
        coord.prepare()


def _wal(tmp_path: Path, records) -> Path:
    path = tmp_path / "wal.jsonl"
    lines = []
    prev = "0" * 64
    for seq, (op, data) in enumerate(records, start=1):
        digest = f"h{seq}"
        lines.append(json.dumps({"prev_hash": prev, "seq": seq, "op": op, "data": data, "hash": digest}))
        prev = digest
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_wal_replay_reconstructs_transaction_and_revocations(tmp_path):
    wal = _wal(
        tmp_path,
        [
            ("tx_begin", {"tx_id": "t1", "session_id": "s1"}),
            ("tx_prepare", {"tx_id": "t1", "vfs_merkle_root": "m" * 64}),
            ("cap_mint_handle", {"handle_id": "h1", "session_id": "s1", "rights_mask": 1}),
            ("cap_revoke_handle", {"handle_id": "h1"}),
        ],
    )
    report = replay_kernel_wal_deterministic(wal)
    assert report["integrity_ok"] is True
    assert report["entries"] == 4
    assert report["transactions"]["t1"]["state"] == "prepared"
    assert report["transactions"]["t1"]["vfs_merkle_root"] == "m" * 64
    assert report["cap_handles"]["h1"]["revoked"] is True


def test_wal_replay_detects_a_broken_hash_chain(tmp_path):
    wal = _wal(tmp_path, [("tx_begin", {"tx_id": "t1"}), ("tx_commit", {"tx_id": "t1"})])
    lines = wal.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["prev_hash"] = "f" * 64
    wal.write_text(lines[0] + "\n" + json.dumps(tampered) + "\n", encoding="utf-8")
    report = replay_kernel_wal_deterministic(wal)
    assert report["integrity_ok"] is False
    assert report["corrupted_entries"] == 1
    # Only the valid prefix is trusted.
    assert report["transactions"]["t1"]["state"] == "open"


def test_wal_replay_missing_file_is_fail_closed(tmp_path):
    report = replay_kernel_wal_deterministic(tmp_path / "absent.jsonl")
    assert report["ok"] is False
    assert report["entries"] == 0
