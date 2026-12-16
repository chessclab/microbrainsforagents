"""Token preservation and session economics ledger (stdlib-only).

Tracks avoided context tokens from context-hygiene blocks and local microbrain
offloads, computing estimated cost savings and compact statusline metrics.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .runtime_paths import append_jsonl_bounded, get_state_dir

DEFAULT_CHARS_PER_TOKEN = 2.9
DEFAULT_USD_PER_MTOK = 3.0


def estimate_tokens(
    text_or_bytes: int | str,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> int:
    """Estimate token count from raw text or byte length using a calibrated code/JSON ratio."""
    ratio = float(chars_per_token) if chars_per_token and chars_per_token > 0 else DEFAULT_CHARS_PER_TOKEN
    count = len(text_or_bytes) if isinstance(text_or_bytes, str) else max(0, int(text_or_bytes))
    if count <= 0:
        return 0
    return max(1, round(count / ratio))


def get_default_economics_path() -> Path:
    """Resolve `economics_ledger.jsonl` under the per-user state dir (or `AETHERIS_ECONOMICS_PATH`)."""
    override = str(os.getenv("AETHERIS_ECONOMICS_PATH") or "").strip()
    if override:
        return Path(override).expanduser()
    return get_state_dir() / "economics_ledger.jsonl"


def _resolve_ledger_path(ledger_path: Optional[Path | str] = None) -> Path:
    explicit = str(ledger_path or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return get_default_economics_path()


def record_savings_event(
    event_kind: str,
    avoided_bytes: int,
    *,
    tool: str = "",
    reason_code: str = "",
    target: str = "",
    session_id: str = "",
    usd_per_mtok: float = DEFAULT_USD_PER_MTOK,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    ledger_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Append one bounded token-preservation event to the economics ledger."""
    avoided_b = max(0, int(avoided_bytes))
    tokens = estimate_tokens(avoided_b, chars_per_token=chars_per_token)
    est_usd = round((tokens / 1_000_000.0) * float(usd_per_mtok), 6)
    entry: Dict[str, Any] = {
        "timestamp": round(time.time(), 6),
        "event_kind": str(event_kind or "context_hygiene_block"),
        "tool": str(tool or ""),
        "reason_code": str(reason_code or ""),
        "target": str(target or ""),
        "session_id": str(session_id or ""),
        "avoided_bytes": avoided_b,
        "avoided_tokens": tokens,
        "est_usd_saved": est_usd,
    }
    target_path = _resolve_ledger_path(ledger_path)
    try:
        append_jsonl_bounded(target_path, json.dumps(entry, ensure_ascii=False))
        return {"written": True, "path": str(target_path), "entry": entry, "error": None}
    except Exception as exc:
        return {"written": False, "path": str(target_path), "entry": entry, "error": f"{type(exc).__name__}:{exc}"}


def record_accepted_change(
    tokens_spent: int,
    *,
    files_changed: int = 1,
    session_id: str = "",
    usd_per_mtok: float = DEFAULT_USD_PER_MTOK,
    ledger_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Record one test-validated accepted change for `Cost per Accepted Change` telemetry."""
    tok_spent = max(0, int(tokens_spent))
    est_usd = round((tok_spent / 1_000_000.0) * float(usd_per_mtok), 6)
    entry: Dict[str, Any] = {
        "timestamp": round(time.time(), 6),
        "event_kind": "accepted_change",
        "session_id": str(session_id or ""),
        "tokens_spent": tok_spent,
        "est_usd_spent": est_usd,
        "files_changed": max(1, int(files_changed)),
    }
    target_path = _resolve_ledger_path(ledger_path)
    try:
        append_jsonl_bounded(target_path, json.dumps(entry, ensure_ascii=False))
        return {"written": True, "path": str(target_path), "entry": entry, "error": None}
    except Exception as exc:
        return {"written": False, "path": str(target_path), "entry": entry, "error": f"{type(exc).__name__}:{exc}"}


def record_router_outcome(
    model_id: str,
    host: str = "default",
    *,
    tool_cluster: str = "general",
    narrowed: bool = True,
    abstained: bool = False,
    abstain_reason: Optional[str] = None,
    starved: bool = False,
    retried: bool = False,
    tokens_saved: int = 0,
    latency_ms: float = 0.0,
    session_id: str = "",
    ledger_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Record one empirical routing outcome for per-(model, host) capability twins."""
    entry: Dict[str, Any] = {
        "timestamp": round(time.time(), 6),
        "event_kind": "router_outcome",
        "model_id": str(model_id or "unknown"),
        "host": str(host or "default"),
        "tool_cluster": str(tool_cluster or "general"),
        "narrowed": bool(narrowed),
        "abstained": bool(abstained),
        "abstain_reason": str(abstain_reason) if abstain_reason else None,
        "starved": bool(starved),
        "retried": bool(retried),
        "tokens_saved": int(tokens_saved),
        "latency_ms": round(max(0.0, float(latency_ms)), 4),
        "session_id": str(session_id or ""),
    }
    target_path = _resolve_ledger_path(ledger_path)
    try:
        append_jsonl_bounded(target_path, json.dumps(entry, ensure_ascii=False))
        return {"written": True, "path": str(target_path), "entry": entry, "error": None}
    except Exception as exc:
        return {"written": False, "path": str(target_path), "entry": entry, "error": f"{type(exc).__name__}:{exc}"}


def read_savings_events(
    ledger_path: Optional[Path | str] = None,
    session_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Read economics ledger events, optionally filtered by `session_id`."""
    p = _resolve_ledger_path(ledger_path)
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    try:
        with open(p, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                if session_id and str(rec.get("session_id") or "") != session_id:
                    continue
                out.append(rec)
    except OSError:
        return []
    return out


def summarize_savings(
    ledger_path: Optional[Path | str] = None,
    session_id: Optional[str] = None,
    *, since_timestamp: Optional[float] = None,
) -> Dict[str, Any]:
    """Aggregate avoided bytes, preserved tokens, USD saved, and breakdowns by reason/tool."""
    events = read_savings_events(ledger_path=ledger_path, session_id=session_id)
    total_bytes = 0
    total_tokens = 0
    total_usd = 0.0
    savings_events_count = 0
    accepted_changes = 0
    total_tokens_spent = 0
    total_usd_spent = 0.0
    by_reason: Dict[str, Dict[str, int]] = {}
    by_tool: Dict[str, Dict[str, int]] = {}

    for ev in events:
        if since_timestamp is not None and (not isinstance(ev.get("timestamp"), (float, int)) or ev["timestamp"] < since_timestamp):
            continue
        if ev.get("event_kind") == "router_outcome":
            continue
        if ev.get("event_kind") == "accepted_change":
            accepted_changes += 1
            total_tokens_spent += max(0, int(ev.get("tokens_spent") or 0))
            total_usd_spent += float(ev.get("est_usd_spent") or 0.0)
            continue

        savings_events_count += 1
        b = max(0, int(ev.get("avoided_bytes") or 0))
        t = max(0, int(ev.get("avoided_tokens") or 0))
        u = float(ev.get("est_usd_saved") or 0.0)
        total_bytes += b
        total_tokens += t
        total_usd += u

        rc = str(ev.get("reason_code") or "unknown")
        rc_bucket = by_reason.setdefault(rc, {"events": 0, "tokens": 0, "bytes": 0})
        rc_bucket["events"] += 1
        rc_bucket["tokens"] += t
        rc_bucket["bytes"] += b

        tl = str(ev.get("tool") or "unknown")
        tl_bucket = by_tool.setdefault(tl, {"events": 0, "tokens": 0, "bytes": 0})
        tl_bucket["events"] += 1
        tl_bucket["tokens"] += t
        tl_bucket["bytes"] += b

    cpac_tok = round(total_tokens_spent / float(accepted_changes), 2) if accepted_changes > 0 else None
    cpac_usd = round(total_usd_spent / float(accepted_changes), 6) if accepted_changes > 0 else None
    return {
        "events": savings_events_count,
        "avoided_bytes": total_bytes,
        "tokens_preserved": total_tokens,
        "est_usd_saved": round(total_usd, 4),
        "by_reason": by_reason,
        "by_tool": by_tool,
        "accepted_changes": accepted_changes,
        "total_tokens_spent": total_tokens_spent,
        "cost_per_accepted_change_tokens": cpac_tok,
        "cost_per_accepted_change_usd": cpac_usd,
    }


def summarize_capability_twins(
    ledger_path: Optional[Path | str] = None,
    session_id: Optional[str] = None,
    *,
    min_samples: int = 5,
    max_starvation_rate: float = 0.05,
) -> Dict[str, Any]:
    """Aggregate empirical routing profiles (capability twins) per (model_id, host)."""
    events = read_savings_events(ledger_path=ledger_path, session_id=session_id)
    buckets: Dict[str, Dict[str, Any]] = {}

    for ev in events:
        if ev.get("event_kind") != "router_outcome":
            continue
        model_id = str(ev.get("model_id") or "unknown")
        host = str(ev.get("host") or "default")
        key = f"{model_id}@{host}"
        b = buckets.setdefault(
            key,
            {
                "model_id": model_id,
                "host": host,
                "turns": 0,
                "narrowed_turns": 0,
                "abstention_count": 0,
                "starvation_count": 0,
                "retry_count": 0,
                "tokens_saved": 0,
                "_lat_sum": 0.0,
                "abstain_reasons": {},
            },
        )
        b["turns"] += 1
        if ev.get("narrowed"):
            b["narrowed_turns"] += 1
        if ev.get("abstained"):
            b["abstention_count"] += 1
            reason = str(ev.get("abstain_reason") or "unknown")
            b["abstain_reasons"][reason] = b["abstain_reasons"].get(reason, 0) + 1
        if ev.get("starved"):
            b["starvation_count"] += 1
        if ev.get("retried"):
            b["retry_count"] += 1
        b["tokens_saved"] += int(ev.get("tokens_saved") or 0)
        b["_lat_sum"] += float(ev.get("latency_ms") or 0.0)

    twins: Dict[str, Dict[str, Any]] = {}
    for key, b in sorted(buckets.items()):
        turns = b["turns"]
        starv_rate = round(b["starvation_count"] / turns, 4) if turns > 0 else 0.0
        abst_rate = round(b["abstention_count"] / turns, 4) if turns > 0 else 0.0
        avg_lat = round(b.pop("_lat_sum") / turns, 4) if turns > 0 else 0.0
        if turns < min_samples:
            policy = "insufficient_samples"
        elif starv_rate > float(max_starvation_rate):
            policy = "escalate_full_catalog"
        else:
            policy = "top_k_narrowing"
        b["abstention_rate"] = abst_rate
        b["starvation_rate"] = starv_rate
        b["avg_latency_ms"] = avg_lat
        b["recommended_policy"] = policy
        twins[key] = b

    return {
        "twin_count": len(twins),
        "twins": twins,
    }


def format_statusline(summary: Dict[str, Any], as_json: bool = False) -> str:
    """Format a compact single-line telemetry summary suitable for IDE/CLI status bars."""
    tokens = int(summary.get("tokens_preserved") or 0)
    usd = float(summary.get("est_usd_saved") or 0.0)
    events = int(summary.get("events") or 0)
    if as_json:
        return json.dumps(
            {
                "events": events,
                "tokens_preserved": tokens,
                "est_usd_saved": round(usd, 4),
            },
            ensure_ascii=False,
        )
    tok_label = f"{tokens / 1000.0:.1f}k" if tokens >= 1000 else str(tokens)
    return f"MB saved: {tok_label} tok (${usd:.2f}) | {events} hygiene blocks"


class TokenSavingsLedger:
    """Object wrapper around the economics ledger JSONL path."""

    def __init__(
        self,
        ledger_path: Optional[Path | str] = None,
        *,
        usd_per_mtok: float = DEFAULT_USD_PER_MTOK,
        chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    ) -> None:
        self.path = _resolve_ledger_path(ledger_path)
        self.usd_per_mtok = float(usd_per_mtok)
        self.chars_per_token = float(chars_per_token)

    def record(
        self,
        event_kind: str,
        avoided_bytes: int,
        *,
        tool: str = "",
        reason_code: str = "",
        target: str = "",
        session_id: str = "",
    ) -> Dict[str, Any]:
        return record_savings_event(
            event_kind=event_kind,
            avoided_bytes=avoided_bytes,
            tool=tool,
            reason_code=reason_code,
            target=target,
            session_id=session_id,
            usd_per_mtok=self.usd_per_mtok,
            chars_per_token=self.chars_per_token,
            ledger_path=self.path,
        )

    def summarize(self, session_id: Optional[str] = None) -> Dict[str, Any]:
        return summarize_savings(ledger_path=self.path, session_id=session_id)

    def record_router_outcome(
        self,
        model_id: str,
        host: str = "default",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return record_router_outcome(
            model_id=model_id,
            host=host,
            ledger_path=self.path,
            **kwargs,
        )

    def capability_twins(self, session_id: Optional[str] = None, **kwargs: Any) -> Dict[str, Any]:
        return summarize_capability_twins(ledger_path=self.path, session_id=session_id, **kwargs)

    def statusline(self, session_id: Optional[str] = None, as_json: bool = False) -> str:
        return format_statusline(self.summarize(session_id=session_id), as_json=as_json)
