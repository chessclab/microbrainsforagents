"""Reconcile recorded budget events against an external ledger snapshot.

The recorder forwards budget charges as ``budget.update`` events; the host
system (Aura's energy ledger, a compute broker, a provider invoice) keeps its
own authoritative totals. This module compares the two per unit and fails
closed on any unexplained delta.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .events import Event
from .log import EventLog

__all__ = ["ReconcileReport", "blackbox_totals", "ledger_totals", "reconcile"]


class ReconcileReport(BaseModel):
    run_id: str
    matched: bool
    tolerance: float
    blackbox: dict[str, float] = Field(default_factory=dict)
    ledger: dict[str, float] = Field(default_factory=dict)
    deltas: dict[str, float] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def blackbox_totals(events: list[Event], notes: list[str] | None = None) -> dict[str, float]:
    """Sum ``budget.update`` amounts per unit from a recorded run."""
    totals: dict[str, float] = {}
    for event in events:
        if event.kind.value != "budget.update":
            continue
        payload = event.payload if isinstance(event.payload, dict) else {}
        amount = _number(payload.get("amount"))
        if amount is None:
            if notes is not None:
                notes.append(f"seq {event.seq}: non-numeric budget amount ignored")
            continue
        unit = str(payload.get("unit") or "unit")
        totals[unit] = totals.get(unit, 0.0) + amount
    return totals


def ledger_totals(data: Any, notes: list[str] | None = None) -> dict[str, float]:
    """Extract unit totals from a ledger snapshot.

    Accepted shapes: a flat ``{unit: amount}`` mapping, ``{"balances": {...}}``
    (Aura energy ledger style), ``{"entries": [...]}`` or a bare list of
    ``{"unit": ..., "amount": ...}`` records.
    """
    totals: dict[str, float] = {}

    def add(unit: Any, amount: Any) -> None:
        number = _number(amount)
        if number is None:
            if notes is not None:
                notes.append(f"ledger: non-numeric amount for {unit!r} ignored")
            return
        key = str(unit)
        totals[key] = totals.get(key, 0.0) + number

    if isinstance(data, dict):
        if isinstance(data.get("balances"), dict):
            for unit, amount in data["balances"].items():
                add(unit, amount)
        elif isinstance(data.get("entries"), list):
            for entry in data["entries"]:
                if isinstance(entry, dict):
                    add(entry.get("unit"), entry.get("amount"))
        else:
            for unit, amount in data.items():
                if isinstance(amount, (int, float)) and not isinstance(amount, bool):
                    add(unit, amount)
    elif isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict):
                add(entry.get("unit"), entry.get("amount"))
    return totals


def reconcile(run_dir: Path | str, ledger_path: Path | str, tolerance: float = 1e-6) -> ReconcileReport:
    """Compare a run's recorded budget events with a ledger snapshot.

    Fails closed: no budget events, an empty ledger, or any unit whose delta
    exceeds ``tolerance`` means ``matched=False``.
    """
    notes: list[str] = []
    events = list(EventLog(Path(run_dir) / "events.jsonl").iter_events())
    run_id = events[0].run_id if events else ""
    blackbox = blackbox_totals(events, notes)

    ledger_data = json.loads(Path(ledger_path).read_text(encoding="utf-8-sig"))
    ledger = ledger_totals(ledger_data, notes)

    units = sorted(set(blackbox) | set(ledger))
    deltas = {unit: ledger.get(unit, 0.0) - blackbox.get(unit, 0.0) for unit in units}

    if not blackbox:
        notes.append("no budget events recorded in this run")
    if not ledger:
        notes.append("ledger snapshot contains no numeric totals")
    for unit in units:
        if unit not in blackbox:
            notes.append(f"{unit}: present in ledger but not recorded")
        if unit not in ledger:
            notes.append(f"{unit}: recorded but missing from ledger")

    matched = bool(blackbox) and bool(ledger) and all(
        abs(delta) <= tolerance for delta in deltas.values()
    )
    return ReconcileReport(
        run_id=run_id,
        matched=matched,
        tolerance=tolerance,
        blackbox=blackbox,
        ledger=ledger,
        deltas=deltas,
        notes=notes,
    )
