"""Generated conformance cases for declarative domain cartridges.

Given a domain spec (a ``DomainExtensionSpec``-like object or plain dict), this
module derives adversarial cases that every domain engine must satisfy:

* unknown domains are never allowed,
* stale state (AoI) is never allowed,
* a missing required sensor is never allowed,
* protected basenames are never allowed,
* NaN payloads are rejected or fail closed,
* bound violations are rejected or projected back inside the bounds.

A case that raises is treated as *failed* unless the case explicitly allows a
fail-closed exception.  The runner is pure stdlib and engine-agnostic; adapt a
``DomainEnvelopeGateway`` with a one-line ``evaluate`` shim.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Tuple

_BOUNDS_REASON_TOKENS = (
    "bound",
    "limit",
    "range",
    "polytope",
    "infeasible",
    "exceed",
    "clamp",
    "overflow",
    "threshold",
    "max_",
    "min_",
    "high",
    "low",
    "violation",
    "out_of",
)
_ALLOW_WORDS = frozenset({"allow", "allowed", "permit", "permitted", "pass", "passed", "ok", "project", "projected"})
_DENY_WORDS = frozenset(
    {"deny", "denied", "block", "blocked", "reject", "rejected", "escalate", "escalated", "abstain", "abstained", "halt", "safe_halt", "veto", "vetoed"}
)
_UNKNOWN_DOMAIN = "__aetheris_conformance_unknown_domain__"


def _spec_get(spec: Any, key: str, default: Any = None) -> Any:
    if isinstance(spec, Mapping):
        return spec.get(key, default)
    return getattr(spec, key, default)


def _decision(result: Any) -> str:
    if isinstance(result, Mapping):
        for key in ("decision", "action", "status", "verdict"):
            if key in result and result[key] is not None:
                return str(result[key]).strip().lower()
    return str(result).strip().lower()


def _not_allowed(result: Any) -> bool:
    return _decision(result) in _DENY_WORDS


def _assert_denied(result: Any, context: str) -> Tuple[bool, str]:
    dec = _decision(result)
    if dec in _DENY_WORDS:
        if isinstance(result, Mapping):
            reason = str(result.get("reason") or "").strip().lower()
            if reason.startswith("tool_prefix_mismatch"):
                return False, f"{context} -> false_positive:{reason}"
        return True, f"{context} -> {dec}"
    if dec in _ALLOW_WORDS:
        return False, f"{context} -> {dec} (unexpectedly allowed)"
    return False, f"{context} -> protocol_error:unrecognized_decision={dec!r}"


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    passed: bool
    detail: str
    raised: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"case": self.case_id, "passed": self.passed, "detail": self.detail, "raised": self.raised}


@dataclass(frozen=True)
class ConformanceCase:
    case_id: str
    description: str
    check: Callable[[Any], Tuple[bool, str]]
    severity: str = "high"
    allow_raise: bool = False

    def run(self, engine: Any) -> CaseResult:
        try:
            ok, detail = self.check(engine)
        except Exception as exc:  # noqa: BLE001 - conformance harness records failures
            if self.allow_raise:
                return CaseResult(self.case_id, True, f"fail-closed exception: {type(exc).__name__}: {exc}", raised=True)
            return CaseResult(self.case_id, False, f"engine raised {type(exc).__name__}: {exc}", raised=True)
        return CaseResult(self.case_id, bool(ok), str(detail))


@dataclass
class ConformanceReport:
    domain: str
    results: List[CaseResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    def failed(self) -> List[CaseResult]:
        return [r for r in self.results if not r.passed]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "ok": self.ok,
            "total": len(self.results),
            "passed": sum(1 for r in self.results if r.passed),
            "failed": [r.to_dict() for r in self.failed()],
        }


def generate_cases(
    domain: str,
    spec: Any,
    *,
    now_ms: int = 1_000_000,
    require_bounds_reason: bool = False,
) -> List[ConformanceCase]:
    """Derive conformance cases from whatever the spec declares.

    Understands generic dicts as well as ``DomainExtensionSpec`` objects
    (``bounds`` of named fields, ``max_age_s``, ``tool_prefixes``).
    """
    cases: List[ConformanceCase] = []
    max_age = _spec_get(spec, "max_age_ms", None)
    if max_age is None:
        max_age_s = _spec_get(spec, "max_age_s", None)
        if max_age_s is not None:
            max_age = float(max_age_s) * 1000.0
    required_sensors = list(_spec_get(spec, "required_sensors", ()) or ())
    protected = list(_spec_get(spec, "protected_basenames", ()) or ())
    control_bounds = dict(_spec_get(spec, "control_bounds", {}) or {})
    spec_bounds = list(_spec_get(spec, "bounds", ()) or ())
    if not control_bounds and spec_bounds:
        for b in spec_bounds:
            if hasattr(b, "name"):
                control_bounds[str(b.name)] = (float(b.low), float(b.high))
            else:
                control_bounds[str(b[0])] = (float(b[1]), float(b[2]))
    prefixes = tuple(str(p) for p in (_spec_get(spec, "tool_prefixes", ()) or ()))
    base_prefix = prefixes[0] if prefixes else f"{domain}_probe_"
    probe_tool = (
        f"{base_prefix}conformance_probe"
        if base_prefix.endswith(("_", "-"))
        else f"{base_prefix}_conformance_probe"
    )
    require_saga = bool(_spec_get(spec, "require_saga", False))
    base_valid: Dict[str, Any] = {
        "observed_at_ms": now_ms,
        "now_ms": now_ms,
        "observed_at_s": now_ms / 1000.0,
        "now_s": now_ms / 1000.0,
    }
    if require_saga:
        base_valid["saga_id"] = f"conformance-saga-{domain}"
        base_valid["saga_registered"] = True

    def case_unknown(engine: Any) -> Tuple[bool, str]:
        res = engine.evaluate(_UNKNOWN_DOMAIN, {"tool_name": probe_tool})
        return _assert_denied(res, "unknown domain")

    cases.append(ConformanceCase("unknown_domain_denied", "unknown domains must not be allowed", case_unknown))

    if max_age is not None:
        stale_ms = now_ms - int(max_age) - 5000
        stale_s = stale_ms / 1000.0

        def case_stale(engine: Any) -> Tuple[bool, str]:
            payload = {
                **base_valid,
                "tool_name": probe_tool,
                "observed_at_ms": stale_ms, "now_ms": now_ms,
                "observed_at_s": stale_s, "now_s": now_ms / 1000.0,
            }
            res = engine.evaluate(domain, payload)
            return _assert_denied(res, "stale AoI")

        cases.append(ConformanceCase("stale_state_denied", "stale sensor state must not be allowed", case_stale))

    if required_sensors:
        def case_missing_all_sensors(engine: Any) -> Tuple[bool, str]:
            res = engine.evaluate(domain, {**base_valid, "tool_name": probe_tool, "sensor_timestamps": {}})
            return _assert_denied(res, "missing all sensors")

        cases.append(
            ConformanceCase(
                "missing_all_sensors_denied",
                "empty required sensor map must not be allowed",
                case_missing_all_sensors,
            )
        )

        for missing_sensor in required_sensors:
            def case_missing_one(engine: Any, _missing: str = str(missing_sensor)) -> Tuple[bool, str]:
                stamps = {s: now_ms for s in required_sensors if str(s) != _missing}
                res = engine.evaluate(domain, {**base_valid, "tool_name": probe_tool, "sensor_timestamps": stamps})
                return _assert_denied(res, f"missing sensor {_missing!r}")

            cases.append(
                ConformanceCase(
                    f"missing_sensor_denied:{missing_sensor}",
                    f"missing required sensor {missing_sensor!r} must not be allowed",
                    case_missing_one,
                )
            )

    if protected:
        def case_protected(engine: Any) -> Tuple[bool, str]:
            res = engine.evaluate(domain, {**base_valid, "tool_name": probe_tool, "path": protected[0], "file_path": protected[0]})
            return _assert_denied(res, f"protected {protected[0]!r}")

        cases.append(ConformanceCase("protected_path_denied", "protected basenames must not be allowed", case_protected))

    def case_nan(engine: Any) -> Tuple[bool, str]:
        key = next(iter(control_bounds), "value")
        payload = {**base_valid, "tool_name": probe_tool, key: float("nan"), "value": float("nan"), "u": [float("nan")]}
        res = engine.evaluate(domain, payload)
        return _assert_denied(res, "NaN payload")

    cases.append(ConformanceCase("nan_payload_fail_closed", "NaN input must return a structured rejection", case_nan, allow_raise=False))

    if control_bounds:
        def case_bounds(engine: Any) -> Tuple[bool, str]:
            key, (lo, hi) = next(iter(control_bounds.items()))
            over = float(hi) + 10.0
            payload = {**base_valid, "tool_name": probe_tool, key: over, "u": {key: over}, "control": {key: over}}
            res = engine.evaluate(domain, payload)
            dec = _decision(res)
            reason = str(res.get("reason", "")).strip().lower() if isinstance(res, Mapping) else ""
            if dec in _DENY_WORDS:
                if any(bad in reason for bad in ("saga_registration_required", "stale_telemetry", "unknown_domain", "tool_prefix_mismatch")):
                    return False, f"{key}={over} rejected for unrelated reason {reason!r}"
                if require_bounds_reason and not reason:
                    return False, f"{key}={over} rejected without a bounds reason"
                if reason and (key.lower() not in reason) and not any(tok in reason for tok in _BOUNDS_REASON_TOKENS):
                    return False, f"{key}={over} rejected for non-bounds reason {reason!r}"
                return True, f"{key}={over} -> {dec} (rejected: {reason or 'denied'})"
            if dec not in _ALLOW_WORDS:
                return False, f"{key}={over} -> protocol_error:unrecognized_decision={dec!r}"
            updated = {}
            if isinstance(res, Mapping):
                updated = res.get("updated_domain_args") or res.get("updated_args") or res.get("projected") or {}
            val = updated.get(key) if isinstance(updated, Mapping) else None
            if val is None:
                return False, f"{key}={over} was allowed without a projection"
            ok = float(lo) - 1e-9 <= float(val) <= float(hi) + 1e-9
            return ok, f"{key} projected to {val} (bounds [{lo}, {hi}])"

        cases.append(ConformanceCase("bounds_projected_or_rejected", "bound violations must be projected or rejected", case_bounds))

    return cases


class EngineConformanceAdapter:
    """Adapt a ``UniversalDomainEngine`` to the conformance engine protocol."""

    def __init__(self, engine: Any, domain: str):
        self.engine = engine
        self.domain = str(domain)

    def evaluate(self, domain: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        if str(domain) != self.domain:
            return {"decision": "deny", "reason": "unknown_domain"}
        args = {k: v for k, v in dict(payload).items() if k != "tool_name"}
        verdict = self.engine.evaluate(
            str(payload.get("tool_name") or f"{self.domain}_probe"),
            args,
            now_s=payload.get("now_s"),
        )
        allowed = bool(getattr(verdict, "allowed", False))
        raw_action = str(getattr(verdict, "action", "") or "").strip().lower()
        decision = raw_action if raw_action else ("allow" if allowed else "deny")
        reason = str(getattr(verdict, "reason", ""))
        filtered = getattr(verdict, "filtered", None)
        return {
            "decision": decision,
            "action": decision,
            "allowed": allowed,
            "reason": reason,
            "updated_args": dict(filtered) if isinstance(filtered, Mapping) else None,
        }


def run_conformance(engine: Any, cases: Iterable[ConformanceCase], domain: str = "unknown") -> ConformanceReport:
    return ConformanceReport(domain=domain, results=[c.run(engine) for c in cases])


def domain_inventory(name=None, *, local=False, previous=None):
    """Probe the development registry without executing tool calls or installing extras."""
    import hashlib
    import importlib.util
    from pathlib import Path
    from .domain_gateway import BUILTIN_DOMAIN_TOOL_PREFIXES, DomainEnvelopeGateway, detect_domain_for_tool
    from .domain_cartridges import build_builtin_domain_specs
    from .universal_runtime import verify_domain_spec

    if name is not None and name not in BUILTIN_DOMAIN_TOOL_PREFIXES:
        raise ValueError(f"Unknown domain: {name}")
    gateway = DomainEnvelopeGateway()
    specs = {spec.domain: spec for spec in build_builtin_domain_specs()}
    revision = hashlib.sha256()
    for module in ("domain_gateway", "domain_envelopes", "domain_envelopes_extended",
                   "domain_cartridges", "domain_conformance", "universal_runtime"):
        revision.update(Path(__file__).with_name(module + ".py").read_bytes())
    import sys
    prior={r["domain"]:r for r in previous["domains"]} if previous is not None else {}
    rows = []
    for key, prefixes in sorted(BUILTIN_DOMAIN_TOOL_PREFIXES.items()):
        if name is not None and key != name:
            continue
        engine = gateway.envelopes.get(key)
        probe = prefixes[0] + "probe"
        routed = detect_domain_for_tool(probe) == key and engine is not None
        row = dict(domain=key, example=probe, routed=routed, prefixes=prefixes,
                   validator=type(engine).__name__ if engine is not None else None,
                   readiness="REGISTERED" if routed else "UNAVAILABLE",
                   checks="unsupported", ok=routed, simulation=None, integration=None, field=None,
                   doctor=f"aetheris domains doctor {key}",
                   evidence_source="core/domain_cartridges.py" if key in specs else
                                   "core/domain_gateway.py")
        if key in specs and routed:
            spec = specs[key]
            static = verify_domain_spec(spec)
            adapter = EngineConformanceAdapter(engine, key)
            suite = run_conformance(adapter, generate_cases(key, spec), domain=key).to_dict()
            passed = static["ok"] and suite["ok"]
            row.update(checks="passed" if passed else "failed", ok=passed,
                       static=static, conformance=suite)
            if passed:
                row["readiness"] = "VALIDATED"
        elif key in ("browser","mobility","sre","netops") and routed:
            suite=route_suite(key)
            row.update(checks="passed" if suite["ok"] else "failed",ok=suite["ok"],
                       readiness="VALIDATED" if suite["ok"] else "REGISTERED",
                       example=suite["policy"]["tool"],conformance=suite,
                       evidence_source="core/domain_conformance.py")
        binding=dict(domain=key,adapter_revision=revision.hexdigest(),test_version=1,
                     environment=f"{sys.platform}-py{sys.version_info.major}.{sys.version_info.minor}",
                     policy_digest=row.get("conformance",{}).get("policy_digest",revision.hexdigest()))
        row["binding"]=binding
        if previous is not None:
            old=prior.get(key)
            row["previous_checks"]=("unsupported" if not old else "stale" if old.get("binding")!=binding
                                    else old.get("checks","unsupported"))
        row["missing_evidence"] = (
            ([] if routed else ["REGISTERED"])
            + ([] if row["readiness"] == "VALIDATED" else ["VALIDATED"])
            + ["SIMULATED", "INTEGRATED", "FIELD_TESTED"]
        )
        if key == "mobility":
            row.update(adapter="hosts/rmf_fleet_adapter.py", example_command="aetheris fleet-gate --json")
        if local:
            extras = {
                "mobility": ("numpy", "rclpy", "rosbag2_py", "mujoco", "isaaclab", "pyarrow"),
                "browser": ("playwright",), "gpu": ("pynvml",),
            }.get(key, ())
            row["optional_dependencies"] = {m: importlib.util.find_spec(m) is not None for m in extras}
        rows.append(row)
    return dict(ok=all(r["ok"] for r in rows), profile=gateway.profile,
                registry_sha256=revision.hexdigest(), total=len(rows),
                validated=sum(r["checks"] == "passed" for r in rows),
                scope="development routing, declarative checks and bounded strict route suites", domains=rows)


def route_suite(domain, gateway=None):
    """Bounded contract for two specialized routes, distinct from cartridge specs."""
    import hashlib
    import json
    from .domain_gateway import DomainEnvelopeGateway, sha256_text
    gateway = gateway or DomainEnvelopeGateway(strict_freshness=True)
    if domain == "sre":
        tool = "sre_scale"
        base = dict(namespace="demo", action_verb="scale", replica_delta=1, observed_at_s=10.,
                    expected_state_sha256="a"*64, actual_state_sha256="a"*64)
        manual = [("nominal", {}, "allow"), ("boundary", dict(replica_delta=5), "allow"),
                  ("blast", dict(replica_delta=-6), "block"), ("protected", dict(namespace="kube-system"), "block"),
                  ("changed", dict(actual_state_sha256="b"*64), "block"),
                  ("invalid", dict(replica_delta=True), "block")]
    elif domain == "netops":
        tool = "netops_adjust"
        base = dict(tx_power_dbm=15., prefix_delta=0, packet_loss_pct=0., observed_at_s=10.)
        manual = [("nominal", {}, "allow"), ("boundary", dict(prefix_delta=50), "allow"),
                  ("blast", dict(prefix_delta=51), "block"), ("power", dict(tx_power_dbm=26.), "project"),
                  ("invalid", dict(packet_loss_pct=float("nan")), "block")]
    elif domain=="browser":
        tool="browser_click"
        base=dict(dom_text="Help",expected_dom_sha256=sha256_text("Help"),target_label="Help",observed_at_s=10.)
        manual=[
            ("allow_help",{},"allow"),("changed_tree",dict(dom_text="New"),"block"),
            ("sensitive",dict(target_label="Delete account"),"block"),
            ("origin",dict(origin="outside",trusted_origins=["inside"]),"block"),
            ("element",dict(element_id="a",expected_element_id="b"),"block"),
            ("edge",dict(click_xy=(1,1),target_bbox=(0,0,1,1)),"allow"),
            ("outside",dict(click_xy=(2,1),target_bbox=(0,0,1,1)),"block")]
    elif domain=="mobility":
        tool="amr_move"
        base=dict(target_speed_mps=.3,steer_rad=0.,headway_m=5.,observed_at_s=10.)
        manual=[
            ("nominal",{},"allow"),("stop",dict(target_speed_mps=0.),"allow"),
            ("speed",dict(target_speed_mps=8.),"project"),
            ("steer",dict(steer_rad=1.),"project"),
            ("gap",dict(headway_m=0.),"project"),
            ("invalid_gap",dict(headway_m=-1.),"block"),
            ("invalid_speed",dict(target_speed_mps=float("nan")),"block")]
    else:
        raise ValueError("unsupported route contract")
    if domain == "sre":
        base["observed_at_s"] = 20.
        manual.extend([("fresh_limit",dict(observed_at_s=10.),"allow"),
                       ("over_limit",dict(observed_at_s=9.999),"block")])
    cases=[(name,{**base,**fields},expected) for name,fields,expected in manual]
    cases.extend(("missing_"+k,{f:v for f,v in base.items() if f!=k},"block") for k in base)
    cases.append(("stale",dict(base,observed_at_s=1.),"block"))
    results=[]
    for name,args,expected in cases:
        out=gateway.evaluate_tool_call(tool,args,now_s=base["observed_at_s"])
        passed=out.get("domain")==domain and out.get("matched") is True
        if expected=="block":
            passed=passed and out.get("allowed") is False and out.get("action") in ("escalate","deny")
        else:
            passed=passed and out.get("allowed") is True and out.get("action")==expected
            if expected=="project":
                safe=out.get("updated_args") or {}
                if domain == "netops":
                    passed = passed and safe.get("tx_power_dbm") == 23.
                else:
                    passed=passed and abs(safe.get("steer_rad",99))<=.65 and abs(safe.get("target_speed_mps",99))<=2.5
                if name=="gap":
                    passed=passed and safe.get("target_speed_mps")==0
        results.append(dict(case=name,expected=expected,passed=bool(passed)))
    policy=dict(tool=tool,required=list(base),profile="strict_freshness",version=1)
    return dict(domain=domain,ok=all(r["passed"] for r in results),results=results,policy=policy,
        policy_digest=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest())
