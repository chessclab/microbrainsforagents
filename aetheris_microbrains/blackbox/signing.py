"""Tamper-evident HMAC-SHA256 epoch anchoring for Black Box event logs."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from pydantic import BaseModel

from .events import canonical_json
from .log import ChainError, EventLog

__all__ = [
    "EpochAnchor",
    "generate_key",
    "load_key",
    "sign_epoch",
    "verify_anchor",
    "verify_epochs",
]


class EpochAnchor(BaseModel):
    """A signed checkpoint binding a sequence number and event hash."""

    run_id: str
    seq: int
    event_hash: str
    ts: float
    alg: str = "hmac-sha256"
    key_id: str = "default"
    signature: str


def _sign_body(
    *,
    run_id: str,
    seq: int,
    event_hash: str,
    ts: float,
    alg: str,
    key_id: str,
    secret: bytes,
) -> str:
    body = canonical_json(
        {
            "alg": alg,
            "event_hash": event_hash,
            "key_id": key_id,
            "run_id": run_id,
            "seq": seq,
            "ts": ts,
        }
    )
    return hmac.new(secret, body.encode("utf-8"), hashlib.sha256).hexdigest()


def generate_key(path: Path | str) -> str:
    """Create a 256-bit random hex signing key at ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    key_hex = secrets.token_hex(32)
    target.write_text(key_hex + "\n", encoding="utf-8")
    return key_hex


def load_key(path: Path | str) -> bytes:
    """Load signing key bytes from ``path``."""
    raw = Path(path).read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"empty key file: {path}")
    return raw.encode("utf-8")


def sign_epoch(
    run_dir: Path | str,
    secret: bytes,
    *,
    key_id: str = "default",
) -> EpochAnchor:
    """Verify ``events.jsonl`` and append a signed anchor to ``epochs.jsonl``."""
    root = Path(run_dir)
    log = EventLog(root / "events.jsonl")
    log.verify()
    last = log.last
    if last is None or last.hash is None:
        raise ChainError("cannot sign an empty event log")

    ts = time.time()
    alg = "hmac-sha256"
    signature = _sign_body(
        run_id=last.run_id,
        seq=last.seq,
        event_hash=last.hash,
        ts=ts,
        alg=alg,
        key_id=key_id,
        secret=secret,
    )
    anchor = EpochAnchor(
        run_id=last.run_id,
        seq=last.seq,
        event_hash=last.hash,
        ts=ts,
        alg=alg,
        key_id=key_id,
        signature=signature,
    )
    epochs_path = root / "epochs.jsonl"
    with epochs_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(anchor.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return anchor


def verify_anchor(anchor: EpochAnchor, secret: bytes) -> bool:
    """Verify a standalone EpochAnchor's HMAC-SHA256 signature."""
    if anchor.alg != "hmac-sha256":
        return False
    expected_sig = _sign_body(
        run_id=anchor.run_id,
        seq=anchor.seq,
        event_hash=anchor.event_hash,
        ts=anchor.ts,
        alg=anchor.alg,
        key_id=anchor.key_id,
        secret=secret,
    )
    return hmac.compare_digest(anchor.signature, expected_sig)


def verify_epochs(run_dir: Path | str, secret: bytes) -> int:
    """Verify the event hash chain and every signed anchor in ``epochs.jsonl``."""
    root = Path(run_dir)
    log = EventLog(root / "events.jsonl")
    log.verify()
    by_seq = {event.seq: event for event in log.iter_events()}

    epochs_path = root / "epochs.jsonl"
    if not epochs_path.is_file():
        raise ChainError(f"no epoch anchors found at {epochs_path}")

    verified = 0
    for line_no, raw_line in enumerate(
        epochs_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            anchor = EpochAnchor.model_validate_json(line)
        except ValueError as exc:
            raise ChainError(f"{epochs_path}:{line_no}: invalid epoch anchor") from exc

        if anchor.alg != "hmac-sha256":
            raise ChainError(f"{epochs_path}:{line_no}: unsupported alg {anchor.alg}")

        expected_sig = _sign_body(
            run_id=anchor.run_id,
            seq=anchor.seq,
            event_hash=anchor.event_hash,
            ts=anchor.ts,
            alg=anchor.alg,
            key_id=anchor.key_id,
            secret=secret,
        )
        if not hmac.compare_digest(anchor.signature, expected_sig):
            raise ChainError(f"{epochs_path}:{line_no}: invalid epoch signature")

        event = by_seq.get(anchor.seq)
        if event is None:
            raise ChainError(f"{epochs_path}:{line_no}: anchored seq {anchor.seq} missing")
        if event.run_id != anchor.run_id or event.hash != anchor.event_hash:
            raise ChainError(
                f"{epochs_path}:{line_no}: event mismatch at seq {anchor.seq}"
            )
        verified += 1

    if verified == 0:
        raise ChainError(f"no epoch anchors found in {epochs_path}")
    return verified
