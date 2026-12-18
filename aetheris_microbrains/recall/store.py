"""Disposable workspace projections, explicit review and reversible visibility."""

from contextlib import closing, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from ..core.runtime_paths import file_lock
from . import ranking

MAX_SOURCE = 2000
MAX_WORKSPACE = 50000


def workspace(path):
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("workspace must be a directory")
    folder = root / ".aetheris" / "recall"
    if folder.resolve() != folder:
        raise ValueError("redirected store")
    for name in ("recall.db", "reviews.json", ".recall.db.lock"):
        if (folder / name).is_symlink():
            raise ValueError("redirected file")
    identity = hashlib.sha256(os.fsencode(os.path.normcase(str(root)))).hexdigest()
    return root, folder / "recall.db", identity


@contextmanager
def connection(path, identity, write=False):
    mode = "rwc" if write else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        if write:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS owner(id TEXT PRIMARY KEY)")
            if not db.execute("SELECT id FROM owner").fetchone():
                db.execute("INSERT INTO owner VALUES(?)", (identity,))
        if [r[0] for r in db.execute("SELECT id FROM owner")] != [identity]:
            raise ValueError("foreign recall database")
        if write:
            db.execute(
                "CREATE TABLE IF NOT EXISTS sources(path TEXT PRIMARY KEY, run TEXT UNIQUE, head TEXT)"
            )
            ranking.setup(db)
        else:
            db.execute("BEGIN")
        yield db


def remove(db, source):
    if ranking.has_fts(db):
        db.execute(
            "DELETE FROM words WHERE rowid IN (SELECT rowid FROM items WHERE source=?)",
            (source,),
        )
    db.execute("DELETE FROM items WHERE source=?", (source,))
    db.execute("DELETE FROM sources WHERE path=?", (source,))


def index(workspace_path, run, *, dry_run=False):
    from .evidence import inside, project

    root, path, identity = workspace(workspace_path)
    folder = inside(root, run)
    source = folder.relative_to(root).as_posix()
    stats = dict(
        requested=1,
        verified=0,
        quarantined=0,
        deduplicated=0,
        indexed=0,
        dry_run=dry_run,
    )
    try:
        run_id, head, entries, orphan = project(folder, identity)
    except Exception:
        return dict(stats, quarantined=1, reason="unverified_source")
    stats.update(verified=1, quarantined=orphan, available=len(entries))
    if len(entries) > MAX_SOURCE:
        return dict(stats, reason="source_limit")
    if dry_run:
        return stats
    with file_lock(path), connection(path, identity, True) as db:
        other = db.execute(
            "SELECT path FROM sources WHERE run=? AND path<>?", (run_id, source)
        ).fetchone()
        if other:
            raise ValueError("duplicate run identity")
        old = {
            r[0] for r in db.execute("SELECT id FROM items WHERE source=?", (source,))
        }
        if (
            db.execute("SELECT count(*) FROM items").fetchone()[0]
            - len(old)
            + len(entries)
            > MAX_WORKSPACE
        ):
            raise ValueError("workspace limit")
        remove(db, source)
        if entries:
            db.execute("INSERT INTO sources VALUES(?,?,?)", (source, run_id, head))
        for item in entries:
            ranking.add(
                db,
                item["id"],
                source,
                item["signature"],
                item["created"],
                item["body"],
                json.dumps(item),
            )
            stats["deduplicated" if item["id"] in old else "indexed"] += 1
    return stats


def reviews(path, identity):
    file = path.with_name("reviews.json")
    if not file.exists():
        return []
    data = json.loads(file.read_bytes())
    if data["workspace"] != identity:
        raise ValueError("foreign reviews")
    return data["history"]


def verified(root, identity, source, cache):
    from .evidence import project, inside

    if source not in cache:
        try:
            _, _, entries, _ = project(
                inside(root, source), identity, check_index=False
            )
            cache[source] = {e["id"]: e for e in entries}
        except Exception:
            cache[source] = {}
    return cache[source]


def resolve(row, root, identity, cache, history, now):
    if row is None:
        return None
    item = verified(root, identity, row["source"], cache).get(row["id"])
    if not item or item != json.loads(row["data"]):
        return None
    return reviewed(item, history, now)


def reviewed(item, history, now):
    status = "verified"
    expires = None
    successor = None
    for change in history:
        if change["id"] != item["id"] or change["head"] != item["head"]:
            continue
        if change["action"] == "expire":
            expires = change["until"]
        else:
            status = change["action"]
            successor = change["successor"]
            if status == "verified":
                expires = None
    return dict(
        item,
        status=status,
        expires=expires,
        successor=successor,
        expired=expires is not None and expires <= now,
    )


def search(
    workspace_path,
    query,
    *,
    tokens=400,
    limit=5,
    approved=False,
    scope=None,
    lexical=None,
    signature=None,
):
    return batch_search(
        workspace_path,
        [query],
        tokens=tokens,
        limit=limit,
        approved=approved,
        scope=scope,
        lexical=lexical,
        signature=signature,
    )[0]


def batch_search(
    workspace_path,
    queries,
    *,
    tokens=400,
    limit=5,
    approved=False,
    scope=None,
    lexical=None,
    signature=None,
):
    """One offline read transaction. Pin each complete verified source on first use."""
    if not isinstance(queries, (tuple, list)) or not 1 <= len(queries) <= 64:
        raise ValueError("expected 1..64 queries")
    root, path, identity = workspace(workspace_path)
    with connection(path, identity) as db:
        history = reviews(path, identity)
        now = time.time()
        cache = {}

        def lookup(query):
            counts = dict(invalid=0, hidden=0)
            if lexical not in (None, "substring", "fts"):
                raise ValueError("invalid backend")
            if lexical == "fts" and not ranking.has_fts(db):
                raise ValueError("missing FTS5")
            fallback_backend = (
                lexical or ("fts" if ranking.has_fts(db) else "substring")
            )
            sig_query = signature or query
            exact = db.execute(
                "SELECT 1 FROM items WHERE signature=?", (sig_query,)
            ).fetchone()

            seen_bad = set()

            def visible(item_id, source, data):
                if item_id in seen_bad:
                    return 0
                raw = json.loads(data)
                item = reviewed(raw, history, now)
                if (
                    item["expired"]
                    or item["status"] in ("revoked", "superseded")
                    or (approved and item["status"] != "approved")
                    or (
                        scope
                        and any(item["scope"].get(k) != v for k, v in scope.items())
                    )
                ):
                    seen_bad.add(item_id)
                    counts["hidden"] += 1
                    return 0
                live = verified(root, identity, source, cache).get(item_id)
                if not live or live != raw:
                    seen_bad.add(item_id)
                    counts["invalid"] += 1
                    return 0
                return 1

            def run_backend(search_query, backend_name):
                def candidates():
                    for row in ranking.ranked(
                        db, search_query, backend_name, visible=visible
                    ):
                        item = resolve(row, root, identity, cache, history, now)
                        if not item:
                            continue
                        yield dict(item, matched_by=backend_name)

                return ranking.pack(candidates(), tokens, limit)

            if exact:
                packed = run_backend(sig_query, "signature")
                if packed["hits"]:
                    return dict(packed, backend="signature", **counts)
            packed = run_backend(query, fallback_backend)
            return dict(packed, backend=fallback_backend, **counts)

        return [lookup(q) for q in queries]


def explain(workspace_path, key):
    root, path, identity = workspace(workspace_path)
    with connection(path, identity) as db:
        row = db.execute("SELECT * FROM items WHERE id=?", (key,)).fetchone()
        history = reviews(path, identity)
        item = resolve(row, root, identity, {}, history, time.time())
        if not item:
            raise ValueError("missing or invalid evidence")
        cache = {}
        links = [
            r["id"]
            for r in db.execute(
                "SELECT * FROM items WHERE signature=? ORDER BY id LIMIT 128",
                (item["signature"],),
            )
            if resolve(r, root, identity, cache, history, time.time())
        ]
        return dict(
            item, reviews=[r for r in history if r["id"] == key], related_ids=links
        )


def review(workspace_path, key, action, *, until=None, successor=None):
    root, path, identity = workspace(workspace_path)
    if action not in ("approved", "revoked", "verified", "superseded", "expire"):
        raise ValueError("invalid review")
    if action == "expire" and (
        type(until) not in (int, float) or not math.isfinite(until)
    ):
        raise ValueError("invalid expiry")
    with file_lock(path):
        item = explain(root, key)
        if action == "superseded":
            other = explain(root, successor)
            if (
                not item["revision"]
                or key == successor
                or other["expired"]
                or other["status"] != "approved"
                or other["created"] <= item["created"]
                or any(
                    item[k] != other[k]
                    for k in ("kind", "subject", "revision", "scope", "split")
                )
            ):
                raise ValueError("incompatible replacement")
        change = dict(
            id=key,
            head=item["head"],
            action=action,
            ts=time.time(),
            until=until if action == "expire" else None,
            successor=successor if action == "superseded" else None,
        )
        data = dict(workspace=identity, history=reviews(path, identity) + [change])
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            stage = Path(temp) / "reviews"
            stage.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
            os.replace(stage, path.with_name("reviews.json"))
        return change


def maintain(workspace_path, *, apply=False):
    root, path, identity = workspace(workspace_path)

    def inspect(db):
        stale = []
        expired = 0
        history = reviews(path, identity)
        for source in db.execute("SELECT * FROM sources").fetchall():
            rows = list(
                db.execute("SELECT * FROM items WHERE source=?", (source["path"],))
            )
            cache = {}
            items = [
                resolve(r, root, identity, cache, history, time.time()) for r in rows
            ]
            expired += sum(bool(x and x["expired"]) for x in items)
            if not all(items) or (
                not rows and not verified(root, identity, source["path"], cache)
            ):
                stale.append(source["path"])
        if apply:
            for source in stale:
                remove(db, source)
        return dict(
            stale_sources=len(stale),
            expired=expired,
            removed=len(stale) if apply else 0,
        )

    if apply:
        with file_lock(path), connection(path, identity, True) as db:
            return inspect(db)
    with connection(path, identity) as db:
        return inspect(db)
