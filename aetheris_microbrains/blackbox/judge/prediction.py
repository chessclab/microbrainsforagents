"""World-model prediction scoring and calibration reports.

An agent that predicts its own future (next state, tool outcome, reward, ...)
is only trustworthy if those predictions are scored against what actually
happened. This module extracts predicted/observed pairs from a run's event
stream and folds them into a :class:`CalibrationReport`:

- numeric pairs contribute their absolute error,
- probability/bool pairs contribute a Brier component,
- everything else falls back to 0.0 on equality and 1.0 otherwise.

Payloads are matched tolerantly: the predicted side may arrive under
``predicted``/``prediction``/``expected`` and the observed side under
``observed``/``outcome``/``actual``. Scoring is total: odd payload types never
raise, they degrade to equality.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..events import Event
from ..replay import Replayer

__all__ = [
    "OBSERVED_KEYS",
    "PREDICTED_KEYS",
    "CalibrationReport",
    "PredictionPair",
    "calibration_report",
    "extract_predictions",
    "score_run",
]

#: Payload keys carrying the predicted side of a pair, in precedence order.
PREDICTED_KEYS: tuple[str, ...] = ("predicted", "prediction", "expected")
#: Payload keys carrying the observed side of a pair, in precedence order.
OBSERVED_KEYS: tuple[str, ...] = ("observed", "outcome", "actual")

_MISSING = object()
_MAX_NESTING = 8


class PredictionPair(BaseModel):
    """One predicted/observed pair with its error score (lower is better)."""

    seq: int
    kind: str
    predicted: Any
    observed: Any
    score: float


class CalibrationReport(BaseModel):
    """Aggregate calibration of a run's predictions.

    ``mean_error`` averages absolute errors of numeric pairs only; Brier
    components are averaged separately into ``brier`` (``None`` when no
    probability/bool pair exists). ``by_kind`` holds the mean score per event
    kind.
    """

    run_id: str
    pairs: int
    mean_error: float
    brier: float | None
    by_kind: dict[str, float]


@dataclass(frozen=True)
class _Scored:
    """A pair's score plus which aggregate buckets it feeds."""

    score: float
    absolute_error: float | None = None
    brier: float | None = None


# -- value helpers ----------------------------------------------------------


def _kind_value(kind: Any) -> str:
    value = getattr(kind, "value", kind)
    return value if isinstance(value, str) else str(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_probability(value: Any) -> bool:
    # NaN fails the range check, which is what we want.
    return _is_number(value) and 0.0 <= value <= 1.0


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _equal(a: Any, b: Any) -> bool:
    """Best-effort equality that never raises on exotic payload values."""
    try:
        return bool(a == b)
    except Exception:
        try:
            return repr(a) == repr(b)
        except Exception:  # pragma: no cover - repr is near-total
            return a is b


# -- scoring ----------------------------------------------------------------


def _score_value(predicted: Any, observed: Any) -> _Scored:
    """Score one pair, unwrapping ``{"value": ...}`` envelopes when shared."""
    if (
        isinstance(predicted, Mapping)
        and isinstance(observed, Mapping)
        and "value" in predicted
        and "value" in observed
    ):
        return _score_value(predicted["value"], observed["value"])

    if _is_number(predicted) and _is_number(observed):
        if _finite(predicted) and _finite(observed):
            try:
                error = float(abs(predicted - observed))
            except (TypeError, ValueError, OverflowError):
                error = None
            if error is not None and math.isfinite(error):
                return _Scored(score=error, absolute_error=error)
        # NaN/inf or an overflowing difference: equality is the safe fallback.
        return _Scored(score=0.0 if _equal(predicted, observed) else 1.0)

    predicted_prob = _is_probability(predicted)
    observed_prob = _is_probability(observed)
    if (predicted_prob and isinstance(observed, bool)) or (
        observed_prob and isinstance(predicted, bool)
    ):
        probability = float(predicted) if predicted_prob else float(observed)
        truth = 1.0 if (observed if isinstance(observed, bool) else predicted) else 0.0
        component = (probability - truth) ** 2
        return _Scored(score=component, brier=component)

    return _Scored(score=0.0 if _equal(predicted, observed) else 1.0)


# -- extraction -------------------------------------------------------------


def _first(payload: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in payload:
            return payload[key]
    return _MISSING


def _nested_pair(payload: Any, depth: int = 0) -> tuple[Any, Any] | None:
    """Find one nested mapping that carries both sides of a pair."""
    if depth > _MAX_NESTING:
        return None
    if isinstance(payload, Mapping):
        predicted = _first(payload, PREDICTED_KEYS)
        observed = _first(payload, OBSERVED_KEYS)
        if predicted is not _MISSING and observed is not _MISSING:
            return predicted, observed
        for value in payload.values():
            found = _nested_pair(value, depth + 1)
            if found is not None:
                return found
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            found = _nested_pair(item, depth + 1)
            if found is not None:
                return found
    return None


def _pair_of(event: Event) -> tuple[Any, Any] | None:
    payload = getattr(event, "payload", None)
    if not isinstance(payload, Mapping):
        return None
    predicted = _first(payload, PREDICTED_KEYS)
    observed = _first(payload, OBSERVED_KEYS)
    if predicted is not _MISSING and observed is not _MISSING:
        return predicted, observed
    # One side is missing at the top level; only accept a nested mapping that
    # carries both, so values from different levels are never mixed.
    return _nested_pair(payload)


def _collect(
    events: Sequence[Event],
) -> tuple[list[PredictionPair], list[float], list[float]]:
    pairs: list[PredictionPair] = []
    numeric_errors: list[float] = []
    brier_components: list[float] = []
    for event in events:
        values = _pair_of(event)
        if values is None:
            continue
        predicted, observed = values
        scored = _score_value(predicted, observed)
        pairs.append(
            PredictionPair(
                seq=event.seq,
                kind=_kind_value(event.kind),
                predicted=predicted,
                observed=observed,
                score=scored.score,
            )
        )
        if scored.absolute_error is not None:
            numeric_errors.append(scored.absolute_error)
        if scored.brier is not None:
            brier_components.append(scored.brier)
    return pairs, numeric_errors, brier_components


def extract_predictions(events: Sequence[Event]) -> list[PredictionPair]:
    """Extract every scored predicted/observed pair from ``events``.

    Events missing either side are ignored. The pair keeps the original
    payload values; ``score`` is lower-is-better.
    """
    return _collect(events)[0]


# -- reporting --------------------------------------------------------------


def calibration_report(run_id: str, events: Sequence[Event]) -> CalibrationReport:
    """Fold ``events`` into a :class:`CalibrationReport` for ``run_id``."""
    pairs, numeric_errors, brier_components = _collect(events)

    by_kind: dict[str, list[float]] = {}
    for pair in pairs:
        by_kind.setdefault(pair.kind, []).append(pair.score)

    return CalibrationReport(
        run_id=run_id,
        pairs=len(pairs),
        mean_error=(sum(numeric_errors) / len(numeric_errors)) if numeric_errors else 0.0,
        brier=(sum(brier_components) / len(brier_components)) if brier_components else None,
        by_kind={kind: sum(scores) / len(scores) for kind, scores in by_kind.items()},
    )


def score_run(run_dir: Path) -> CalibrationReport:
    """Replay a recorded run directory and calibrate its predictions.

    A directory without an event log is treated as an empty run, matching the
    recorder's fail-open spirit.
    """
    run_dir = Path(run_dir)
    if not (run_dir / "events.jsonl").exists():
        return CalibrationReport(
            run_id="", pairs=0, mean_error=0.0, brier=None, by_kind={}
        )
    events = Replayer(run_dir).load()
    run_id = events[0].run_id if events else ""
    return calibration_report(run_id, events)
