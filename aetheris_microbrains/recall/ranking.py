"""SQLite candidate selection and estimated budgets. No ML dependencies."""

import re
import sqlite3
import unicodedata

from ..core.context_provenance import frame_tool_text

LIMIT = 128


def terms(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).casefold()
    return list(dict.fromkeys(re.findall(r"[^\W_]+", text)))[:32]


def setup(db):
    db.create_function("recall_visible", 3, lambda _id, _src, _data: 1)
    db.execute("""CREATE TABLE IF NOT EXISTS items(
      id TEXT PRIMARY KEY, source TEXT, signature TEXT, created REAL, body TEXT, data TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS by_source ON items(source)")
    db.execute("CREATE INDEX IF NOT EXISTS by_signature ON items(signature)")
    existed = has_fts(db)
    try:
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(body, tokenize='porter unicode61')"
        )
        if not existed:
            for rowid, body in db.execute("SELECT rowid,body FROM items"):
                db.execute(
                    "INSERT INTO words(rowid,body) VALUES(?,?)",
                    (rowid, " ".join(terms(body))),
                )
    except sqlite3.OperationalError as exc:
        if "no such module" not in str(exc):
            raise


def has_fts(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='words'").fetchone())


def add(db, key, source, signature, created, body, data):
    row = db.execute(
        "INSERT INTO items VALUES(?,?,?,?,?,?)",
        (key, source, signature, created, body, data),
    )
    if has_fts(db):
        db.execute(
            "INSERT INTO words(rowid,body) VALUES(?,?)",
            (row.lastrowid, " ".join(terms(body))),
        )


def ranked(db, query, method="fts", *, visible=None):
    if visible is not None:
        db.create_function("recall_visible", 3, visible)
    query = query.strip()
    if not query or len(query) > 512:
        raise ValueError("invalid query")
    if method == "signature":
        return db.execute(
            "SELECT * FROM items WHERE signature=? AND recall_visible(id, source, data) ORDER BY created DESC,id LIMIT ?",
            (query, LIMIT),
        )
    if method == "substring":
        return db.execute(
            "SELECT * FROM items WHERE instr(lower(body),lower(?))>0 AND recall_visible(id, source, data) ORDER BY created DESC,id LIMIT ?",
            (query, LIMIT),
        )
    tokens = terms(query)
    if not tokens:
        return ()
    match = " OR ".join('"' + t + '"' for t in tokens)
    return db.execute(
        """SELECT items.* FROM words JOIN items ON items.rowid=words.rowid
       WHERE words MATCH ? AND bm25(words)<0 AND recall_visible(items.id, items.source, items.data) ORDER BY bm25(words),created DESC,id LIMIT ?""",
        (match, LIMIT),
    )


def pack(candidates, budget, limit=5):
    """Charge the full framed text including citations. Skip oversized results."""
    if not 0 < budget <= 65536 or not 0 < limit <= LIMIT:
        raise ValueError("invalid budget")
    selected, lines, seen = [], [], set()
    rendered = ""
    for hit in candidates:
        identity = (hit["signature"], hit["body"])
        if identity in seen:
            continue
        line = f"[{hit['id']} {hit['status']}] {hit['body']}"
        trial = frame_tool_text("\n".join(lines + [line]))
        if (len(trial.encode("utf8")) + 3) // 4 > budget:
            continue
        rendered = trial
        selected.append(hit)
        lines.append(line)
        seen.add(identity)
        if len(selected) >= limit:
            break
    return dict(
        hits=selected,
        context=rendered,
        estimated_tokens=(len(rendered.encode("utf8")) + 3) // 4,
    )
