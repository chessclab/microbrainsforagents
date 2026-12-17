"""Workspace-scoped outcome memory. Never persist inputs, arbitrary labels or paths."""

import hashlib
import math
import re
import time
import uuid
from contextlib import contextmanager

from . import sdk
from .model_registry import check_name


def duration(value):
    match = re.fullmatch(r"(\d+)([mhdw])", value)
    if not match:
        raise ValueError("Expected a duration such as 24h or 7d")
    return int(match[1]) * dict(m=60, h=3600, d=86400, w=604800)[match[2]]


@contextmanager
def database(workspace, *, timeout=5.0):
    db = sdk.ledger(workspace, timeout=timeout)
    try:
        with db:
            db.execute("""CREATE TABLE IF NOT EXISTS outcomes(
                event TEXT PRIMARY KEY, ts REAL, model TEXT, revision TEXT,
                task TEXT, correct INTEGER, latency REAL, retries INTEGER,
                estimated INTEGER, measured INTEGER, corrected INTEGER, session TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS outcome_time ON outcomes(ts)")
            db.execute("""CREATE TABLE IF NOT EXISTS experiments(
                id TEXT PRIMARY KEY, ts REAL, report TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS workflows(
                previous TEXT, following TEXT, count INTEGER,
                PRIMARY KEY(previous,following))""")
            db.execute("""CREATE TABLE IF NOT EXISTS shadow_observations(
                event TEXT PRIMARY KEY, ts REAL, session TEXT, revision TEXT,
                architecture TEXT, prediction TEXT, reason TEXT, baseline TEXT,
                latency REAL, truth TEXT, trial_id TEXT NOT NULL DEFAULT '')""")
            cols = {row[1] for row in db.execute("PRAGMA table_info(shadow_observations)")}
            if "trial_id" not in cols:
                db.execute("ALTER TABLE shadow_observations ADD COLUMN trial_id TEXT NOT NULL DEFAULT ''")
            db.execute("""CREATE TABLE IF NOT EXISTS shadow_reviews(
                event TEXT PRIMARY KEY, reviewed_at REAL NOT NULL)""")
            yield db
    finally:
        db.close()


def record(
    model,
    revision,
    outcome,
    task="general",
    latency_ms=0.0,
    avoided_retries=0,
    estimated_tokens=0,
    measured_tokens=0,
    corrected=False,
    workspace=None,
    session="",
    event_id=None,
    *,
    connection=None,
    timestamp=None,
):
    if outcome not in ("confirmed", "wrong", "abstained"):
        raise ValueError("Expected confirmed, wrong or abstained")
    for value in (model, revision, task):
        check_name(value)
        if len(value) > 128:
            raise ValueError("Identifier exceeds 128 characters")
    if not math.isfinite(latency_ms) or latency_ms < 0:
        raise ValueError("Invalid latency")
    for value in (avoided_retries, estimated_tokens, measured_tokens):
        if type(value) is not int or not 0 <= value <= 10**9:
            raise ValueError("Expected a non-negative counter")
    event = uuid.UUID(event_id).hex if event_id else uuid.uuid4().hex
    session_key = hashlib.sha256(session.encode()).hexdigest() if session else ""
    from contextlib import nullcontext
    import sqlite3

    with nullcontext(connection) if connection is not None else database(workspace) as db:
        try:
            db.execute(
                """INSERT INTO outcomes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    event,
                    time.time() if timestamp is None else timestamp,
                    model,
                    revision,
                    task,
                    {"confirmed": 1, "wrong": 0, "abstained": None}[outcome],
                    latency_ms,
                    avoided_retries,
                    estimated_tokens,
                    measured_tokens,
                    int(bool(corrected)),
                    session_key,
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Outcome already recorded") from exc
    return {"event_id": event}


def economics(workspace=None, since="7d"):
    with database(workspace) as db:
        row = db.execute(
            """SELECT count(*),sum(correct),count(*)-count(correct),
            sum(latency),sum(retries),sum(estimated),sum(measured),sum(corrected)
            FROM outcomes WHERE ts>=?""",
            (time.time() - duration(since),),
        ).fetchone()
    result = dict(
        zip(
            (
                "observations",
                "confirmed",
                "abstentions",
                "inference_ms",
                "reported_avoided_retries",
                "estimated_tokens_saved",
                "reported_measured_tokens_saved",
                "corrections",
            ),
            (x or 0 for x in row),
        )
    )

    # The existing hook ledger is global. Never merge its estimates into
    # user-reported counters or expose them through a workspace query.
    if workspace is None:
        from .core.economics_ledger import summarize_savings

        totals = summarize_savings(since_timestamp=time.time() - duration(since))
        result["hook_estimates"] = {
            key: totals[key]
            for key in ("events", "tokens_preserved", "est_usd_saved", "accepted_changes")
        }
    return result


def performance(workspace=None, task=None, session=None, since="30d"):
    with database(workspace) as db:
        rows = db.execute(
            """SELECT model,revision,task,count(*),sum(correct),
            avg(latency),count(*)-count(correct) FROM outcomes WHERE ts>=?
            AND (? IS NULL OR task=?) AND (? IS NULL OR session=?)
            GROUP BY model,revision,task ORDER BY model,revision,task""",
            (time.time() - duration(since), task, task, session, session),
        ).fetchall()
    return [
        dict(
            model=m,
            revision=r,
            task=t,
            samples=n,
            accuracy=(hits or 0) / n,
            reliability=((hits or 0) + 1) / (n + 2),
            latency_ms=ms,
            abstention=a / n,
        )
        for m, r, t, n, hits, ms, a in rows
    ]


def retirement_reviews(workspace=None, minimum=30):
    """Review poor revisions, never disable them automatically."""
    return [
        r
        for r in performance(workspace)
        if r["samples"] >= minimum and (r["accuracy"] < 0.4 or r["abstention"] > 0.8)
    ]


def workflow(previous, following=None, workspace=None):
    """Learn only explicitly confirmed transitions between operation identifiers."""
    check_name(previous)
    with database(workspace) as db:
        if following:
            check_name(following)
            db.execute(
                """INSERT INTO workflows VALUES(?,?,1)
                ON CONFLICT(previous,following) DO UPDATE SET count=count+1""",
                (previous, following),
            )
        return [
            dict(operation=k, count=n)
            for k, n in db.execute(
                "SELECT following,count FROM workflows WHERE previous=? ORDER BY count DESC,following LIMIT 5",
                (previous,),
            )
        ]


def prune(workspace, older_than):
    seconds = duration(older_than)
    if not seconds:
        raise ValueError("Retention must be positive")
    with database(workspace) as db:
        return {
            "shadow_reviews_removed": db.execute(
                "DELETE FROM shadow_reviews WHERE event IN (SELECT event FROM shadow_observations WHERE ts<?)",
                (time.time() - seconds,),
            ).rowcount,
            "shadow_removed": db.execute(
                "DELETE FROM shadow_observations WHERE ts<?", (time.time() - seconds,)
            ).rowcount,
            "removed": db.execute(
                "DELETE FROM outcomes WHERE ts<?", (time.time() - seconds,)
            ).rowcount
        }
