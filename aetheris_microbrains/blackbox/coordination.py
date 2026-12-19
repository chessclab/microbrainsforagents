"""Local multi-process admission. Only the host supplies bounds and measurements."""

from contextlib import contextmanager
import json
import time
from pathlib import Path
from ..core.runtime_paths import file_lock
from ..evidence_snapshot import canonical_json, sha256_text
from .store import Index
from .budget import BudgetLedger
from .budget_guard import BudgetGuard, BudgetPolicy

UNITS = {"calls", "tokens", "microusd", "worker_ms"}


def amounts(values, units):
    if (
        not isinstance(values, dict)
        or not values
        or set(values) != units
        or any(type(n) is not int or not 0 <= n <= 2**52 for n in values.values())
    ):
        raise ValueError("all configured units need bounded nonnegative integer values")
    return dict(values)


def identity(value):
    if not isinstance(value, str) or not 0 < len(value) <= 128:
        raise ValueError("invalid identity")
    return value


class Coordinator:
    """One dedicated SQLite ledger per run. Outstanding holds survive process exit."""

    def __init__(self, path, run, parent, agents):
        self.path = Path(path).absolute()
        self.run = identity(run)
        if not isinstance(parent, dict) or not set(parent) <= UNITS or not agents:
            raise ValueError("invalid policy")
        self.units = set(parent)
        self.parent = amounts(parent, self.units)
        self.agents = {identity(k): amounts(v, self.units) for k, v in agents.items()}
        self.policy = canonical_json([self.run, self.parent, self.agents])
        with self.transaction(create=True):
            pass

    @contextmanager
    def transaction(self, create=False):
        with file_lock(self.path):
            if not create and not self.path.is_file():
                raise ValueError("missing reservation ledger")
            with Index(self.path) as index:
                db = index.connection
                ledger = BudgetLedger(index)
                ledger._ensure_schema()
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS hv_policy (id INTEGER PRIMARY KEY, policy TEXT NOT NULL)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS hv_requests (key TEXT PRIMARY KEY, agent TEXT, intent TEXT, bound TEXT, actual TEXT)"
                    )
                    if create:
                        db.execute(
                            "INSERT OR IGNORE INTO hv_policy VALUES(1,?)",
                            (self.policy,),
                        )
                    if (
                        db.execute(
                            "SELECT policy FROM hv_policy WHERE id=1"
                        ).fetchone()[0]
                        != self.policy
                    ):
                        raise ValueError("run or policy changed")
                    yield db, ledger

    def _key(self, agent, generation, request):
        if agent not in self.agents:
            raise ValueError("unknown agent")
        return sha256_text(
            canonical_json([self.run, agent, identity(generation), identity(request)])
        )

    def _usage(self, db, agent):
        parent = dict.fromkeys(self.units, 0)
        own = parent.copy()
        holds = 0
        for who, bound, actual in db.execute(
            "SELECT agent,bound,actual FROM hv_requests"
        ):
            holds += int(actual is None)
            for k, n in amounts(json.loads(actual or bound), self.units).items():
                parent[k] += n
                if who == agent:
                    own[k] += n
        return dict(parent=parent, agent=own, outstanding=holds)

    def status(self, agent):
        if agent not in self.agents:
            raise ValueError("unknown agent")
        with self.transaction() as (db, _):
            return self._usage(db, agent)

    def reserve(self, agent, generation, request, intent, bound):
        """True alone permits dispatch. Identical retries never dispatch again."""
        key = self._key(agent, generation, request)
        fingerprint = sha256_text(canonical_json(intent))
        cost = amounts(bound, self.units)
        if "calls" in cost and cost["calls"] != 1:
            raise ValueError("reserve one call")
        with self.transaction() as (db, ledger):
            row = db.execute(
                "SELECT intent,bound FROM hv_requests WHERE key=?", (key,)
            ).fetchone()
            encoded = canonical_json(cost)
            if row:
                if tuple(row) != (fingerprint, encoded):
                    raise ValueError("request conflict")
                return False
            usage = self._usage(db, agent)
            for scope, cap in [("parent", self.parent), ("agent", self.agents[agent])]:
                if any(usage[scope][k] + n > cap[k] for k, n in cost.items()):
                    raise PermissionError(scope + " budget exhausted")
            guard = BudgetGuard(
                ledger, BudgetPolicy(max_tokens=self.parent.get("tokens"))
            )
            if not guard.check(self.run, next_tokens=cost.get("tokens", 0)).allowed:
                raise PermissionError("ledger cap exceeded")
            db.execute(
                "INSERT INTO hv_requests VALUES(?,?,?,?,NULL)",
                (key, agent, fingerprint, encoded),
            )
            return True

    def settle(self, agent, generation, request, measured):
        """Record even an overrun. Never silently release a missing receipt."""
        key = self._key(agent, generation, request)
        actual = amounts(measured, self.units)
        encoded = canonical_json(actual)
        with self.transaction() as (db, _):
            row = db.execute(
                "SELECT bound,actual FROM hv_requests WHERE key=?", (key,)
            ).fetchone()
            if not row or row[1] not in (None, encoded):
                raise ValueError("unknown or conflicting settlement")
            if row[1] is None:
                db.execute(
                    "UPDATE hv_requests SET actual=? WHERE key=?", (encoded, key)
                )
                # BudgetLedger._insert commits per entry. Keep all units and the receipt atomic.
                for unit, n in actual.items():
                    db.execute(
                        "INSERT INTO budget_entries(run_id,kind,amount,unit,ts,source,meta) VALUES(?,?,?,?,?,?,?)",
                        (
                            self.run,
                            "host",
                            n,
                            unit,
                            time.time(),
                            key,
                            canonical_json({"agent_id": agent}),
                        ),
                    )
            limit = json.loads(row[0])
            return dict(
                new=row[1] is None, overrun=any(n > limit[k] for k, n in actual.items())
            )
