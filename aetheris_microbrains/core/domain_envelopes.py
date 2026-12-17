"""Cross-Domain Deterministic Safety Envelopes (pure stdlib, zero NumPy).

Generalizes Microbrains' core architecture—
  State Freshness (AoI/OCC) -> Deterministic Polytope / AST Gate ->
  Conformal Abstention -> Hash-Chained Flight Recorder
—across 6 non-robotics high-consequence domains:

  1. ``EnergyGridBessEnvelope``     - BESS / HVAC / data-center SCADA dispatch
  2. ``CloudSreEnvelope``           - Kubernetes / Terraform / DB remediation
  3. ``QuantExecutionEnvelope``     - Order / weight polytopes + volatility abstention
  4. ``BrowserDomFirewall``         - Computer-use DOM hash OCC + prompt-injection gate
  5. ``WetLabProtocolEnvelope``     - AST script vetting + chemical hazard matrix
  6. ``PhysiologicalControlEnvelope``- Asymmetric glucose / pump limits + CGM AoI
"""

from __future__ import annotations

import ast
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .capability_tokens import CapabilityToken, verify_capability_and_authorize
from .flight_recorder import FlightDataRecorder
from .mcp_security import detect_prompt_injection
from .robotics_intelligence_layer import ChunkDriftMonitor
from .secrets import scrub_tool_output
from .state_freshness import (
    MultiSensorFreshnessVerdict,
    StateFreshnessContract,
    sha256_text,
    verify_multisensor_freshness,
    verify_sensor_freshness,
)


def _all_finite(values: Sequence[float]) -> bool:
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if not math.isfinite(float(v)):
            return False
    return True


def _dykstra_project_stdlib(
    u_nominal: Sequence[float],
    A_rows: Sequence[Sequence[float]],
    b_vec: Sequence[float],
    u_min: Sequence[float],
    u_max: Sequence[float],
    *,
    max_iters: int = 200,
    tol: float = 1e-9,
) -> Tuple[bool, List[float], float]:
    """Pure-stdlib Dykstra alternating projections onto {A u >= b} ∩ [u_min, u_max]."""
    dim = len(u_nominal)
    m = len(A_rows)
    x = [max(u_min[c], min(u_max[c], float(u_nominal[c]))) for c in range(dim)]
    p_hs = [[0.0] * dim for _ in range(m)]
    p_box = [0.0] * dim

    for _ in range(max_iters):
        max_delta = 0.0
        for j in range(m):
            a = A_rows[j]
            b = float(b_vec[j])
            y = [x[c] + p_hs[j][c] for c in range(dim)]
            norm2 = sum(float(a[c]) ** 2 for c in range(dim))
            dot_ay = sum(float(a[c]) * y[c] for c in range(dim))
            if norm2 > 1e-18 and dot_ay < b:
                step = (b - dot_ay) / norm2
                x_new = [y[c] + step * float(a[c]) for c in range(dim)]
            else:
                x_new = y
            for c in range(dim):
                p_hs[j][c] = y[c] - x_new[c]
                max_delta = max(max_delta, abs(x_new[c] - x[c]))
            x = x_new
        # Box projection
        y_box = [x[c] + p_box[c] for c in range(dim)]
        x_box = [max(float(u_min[c]), min(float(u_max[c]), y_box[c])) for c in range(dim)]
        for c in range(dim):
            p_box[c] = y_box[c] - x_box[c]
            max_delta = max(max_delta, abs(x_box[c] - x[c]))
        x = x_box
        if max_delta <= tol:
            break

    min_slack = math.inf
    for j in range(m):
        min_slack = min(min_slack, sum(float(A_rows[j][c]) * x[c] for c in range(dim)) - float(b_vec[j]))
    for c in range(dim):
        min_slack = min(min_slack, x[c] - float(u_min[c]), float(u_max[c]) - x[c])
    feasible = math.isfinite(min_slack) and min_slack >= -1e-6
    return feasible, x, (min_slack if math.isfinite(min_slack) else -1.0)


@dataclass
class EnvelopeVerdict:
    domain: str
    allowed: bool
    action: str  # "allow" | "project" | "deny" | "escalate"
    reason: str
    filtered: Optional[Any] = None
    min_slack: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PolytopeSafetyEnvelope:
    """Shared deterministic core: AoI freshness + native/stdlib Dykstra projection + FlightRecorder."""

    def __init__(
        self,
        domain: str,
        *,
        max_state_age_ms: float = 200.0,
        use_native_rust: bool = True,
        recorder: Optional[FlightDataRecorder] = None,
    ) -> None:
        self.domain = domain
        self.max_state_age_ms = float(max_state_age_ms)
        self.use_native_rust = bool(use_native_rust)
        self.recorder = recorder or FlightDataRecorder(capacity=2048)
        self._tick = 0

    def _record(self, u_nom: Any, u_filt: Any, slack: float, status: str) -> None:
        self._tick += 1
        safe_slack = float(slack) if math.isfinite(slack) else -1.0
        self.recorder.record(
            tick=self._tick,
            timestamp_ns=time.time_ns(),
            state={"domain": self.domain},
            u_nominal=u_nom,
            u_filtered=u_filt,
            min_barrier_slack=safe_slack,
            aci_q_hat=0.0,
            token_id=None,
            status=f"{self.domain}:{status}",
        )

    def check_multisensor_freshness(
        self,
        subject_id: str,
        *,
        sensor_timestamps: Mapping[str, Optional[float]],
        required_sensors: Sequence[str] = (),
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded: bool = True,
        now_s: Optional[float] = None,
    ) -> MultiSensorFreshnessVerdict:
        limit: Union[float, Mapping[str, float]] = (
            sensor_max_age_ms if sensor_max_age_ms is not None else self.max_state_age_ms
        )
        return verify_multisensor_freshness(
            subject_id,
            sensor_timestamps=sensor_timestamps,
            max_age_ms=limit,
            required_sensors=required_sensors,
            allow_degraded=allow_degraded,
            default_max_age_ms=self.max_state_age_ms,
            now_s=now_s,
        )

    def _evaluate_domain_freshness(
        self,
        subject_id: str,
        *,
        observed_at_s: Optional[float],
        now_s: Optional[float],
        sensor_timestamps: Optional[Mapping[str, Optional[float]]],
        required_sensors: Optional[Sequence[str]],
        default_required_pool: Sequence[str],
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded: bool = True,
        expected_hash: Optional[str] = None,
        actual_hash: Optional[str] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        if expected_hash is not None or actual_hash is not None:
            fresh_occ, reason_occ = self.check_freshness(
                subject_id,
                observed_at_s=observed_at_s,
                now_s=now_s,
                expected_hash=expected_hash,
                actual_hash=actual_hash,
            )
            if not fresh_occ:
                return False, reason_occ, {}
        if sensor_timestamps is not None:
            if required_sensors is not None:
                eff_req: Tuple[str, ...] = tuple(required_sensors)
            else:
                pool = {k.lower() for k in default_required_pool}
                eff_req = tuple(k for k in sensor_timestamps.keys() if str(k).strip().lower() in pool)
            ms_v = self.check_multisensor_freshness(
                subject_id,
                sensor_timestamps=sensor_timestamps,
                required_sensors=eff_req,
                sensor_max_age_ms=sensor_max_age_ms,
                allow_degraded=allow_degraded,
                now_s=now_s,
            )
            details: Dict[str, Any] = {
                "fresh_sensors": list(ms_v.fresh_sensors),
                "degraded_sensors": list(ms_v.stale_sensors),
                "sensor_quorum_degraded": ms_v.degraded,
            }
            return ms_v.fresh, ms_v.reason, details
        if expected_hash is not None or actual_hash is not None:
            return True, "ok", {}
        fresh, f_reason = self.check_freshness(subject_id, observed_at_s=observed_at_s, now_s=now_s)
        return fresh, f_reason, {}

    def check_freshness(
        self,
        subject_id: str,
        *,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        expected_hash: Optional[str] = None,
        actual_hash: Optional[str] = None,
        sensor_timestamps: Optional[Mapping[str, Optional[float]]] = None,
        required_sensors: Sequence[str] = (),
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded: bool = True,
    ) -> Tuple[bool, str]:
        if expected_hash is not None or actual_hash is not None:
            ver = StateFreshnessContract(
                subject_id=subject_id,
                observed_sha256=expected_hash,
                observed_at_s=observed_at_s,
                max_age_ms=self.max_state_age_ms,
                source_mode="observed" if observed_at_s is not None else "missing",
            ).verify(current_sha256=actual_hash, now_s=now_s)
            return ver.fresh, ver.reason
        if sensor_timestamps is not None:
            ms_v = self.check_multisensor_freshness(
                subject_id,
                sensor_timestamps=sensor_timestamps,
                required_sensors=required_sensors,
                sensor_max_age_ms=sensor_max_age_ms,
                allow_degraded=allow_degraded,
                now_s=now_s,
            )
            return ms_v.fresh, ms_v.reason
        ver = verify_sensor_freshness(
            subject_id,
            observed_at_s=observed_at_s,
            max_age_ms=self.max_state_age_ms,
            now_s=now_s,
        )
        return ver.fresh, ver.reason

    def project(
        self,
        u_nominal: Sequence[float],
        A_rows: Sequence[Sequence[float]],
        b_vec: Sequence[float],
        u_min: Sequence[float],
        u_max: Sequence[float],
        *,
        safe_fallback: Optional[Sequence[float]] = None,
    ) -> Tuple[bool, List[float], float, bool]:
        """Project onto polytope; returns (feasible, u_out, min_slack, was_projected)."""
        if not _all_finite(u_nominal):
            fb = list(safe_fallback) if safe_fallback is not None else [0.0] * len(u_nominal)
            return False, fb, -1.0, False

        feasible = False
        u_out: List[float] = []
        min_slack = -1.0

        if self.use_native_rust and A_rows and b_vec:
            try:
                from .rust_shim import NativeRTGateLib
                lib = NativeRTGateLib.get()
                if lib is not None:
                    res = lib.cbf_project(A_rows, b_vec, u_nominal, u_min, u_max)
                    feasible = bool(res.get("verified_safe"))
                    u_out = [float(v) for v in res["u_filtered"]]
                    min_slack = float(res["min_barrier_slack"])
            except Exception:
                feasible = False

        if not u_out:
            feasible, u_out, min_slack = _dykstra_project_stdlib(u_nominal, A_rows, b_vec, u_min, u_max)

        if not feasible and safe_fallback is not None:
            return False, [float(v) for v in safe_fallback], min_slack, False

        projected = any(abs(a - b) > 1e-6 for a, b in zip(u_nominal, u_out))
        return feasible, u_out, min_slack, projected


# ---------------------------------------------------------------------------
# 1. Energy Grids, BESS & Data-Center Cooling
# ---------------------------------------------------------------------------
class EnergyGridBessEnvelope(PolytopeSafetyEnvelope):
    """Projects (power_kw, chiller_kw) onto SoC, ramp-rate, and thermal limits."""

    def __init__(
        self,
        *,
        max_charge_kw: float = 500.0,
        max_discharge_kw: float = 500.0,
        max_chiller_kw: float = 250.0,
        soc_bounds: Tuple[float, float] = (0.10, 0.90),
        temp_derate_c: float = 42.0,
        temp_trip_c: float = 50.0,
        max_state_age_ms: float = 500.0,
    ) -> None:
        super().__init__("energy_bess", max_state_age_ms=max_state_age_ms)
        self.max_charge_kw = float(max_charge_kw)
        self.max_discharge_kw = float(max_discharge_kw)
        self.max_chiller_kw = float(max_chiller_kw)
        self.soc_min, self.soc_max = float(soc_bounds[0]), float(soc_bounds[1])
        self.temp_derate_c = float(temp_derate_c)
        self.temp_trip_c = float(temp_trip_c)

    def evaluate(
        self,
        *,
        power_kw: float,
        chiller_kw: float,
        soc: float,
        temp_c: float,
        prev_power_kw: float = 0.0,
        max_ramp_kw: float = 150.0,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        horizon_steps: int = 1,
        dt_hours: float = 0.25,
        capacity_kwh: float = 1000.0,
        freq_hz: Optional[float] = None,
        it_load_kw: Optional[float] = None,
    ) -> EnvelopeVerdict:
        fresh, f_reason = self.check_freshness("bess_scada", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record([power_kw, chiller_kw], [0.0, self.max_chiller_kw], -1.0, "stale")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_telemetry:{f_reason}",
                                   filtered=[0.0, self.max_chiller_kw], min_slack=-1.0)
        if not _all_finite([power_kw, chiller_kw, soc, temp_c, prev_power_kw, max_ramp_kw]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_input",
                                   filtered=[0.0, self.max_chiller_kw], min_slack=-1.0)
        if temp_c >= self.temp_trip_c:
            self._record([power_kw, chiller_kw], [0.0, self.max_chiller_kw], -1.0, "thermal_trip")
            return EnvelopeVerdict(self.domain, False, "deny", "thermal_trip_zero_power",
                                   filtered=[0.0, self.max_chiller_kw], min_slack=self.temp_trip_c - temp_c)

        derate = 1.0 if temp_c < self.temp_derate_c else max(
            0.0, (self.temp_trip_c - temp_c) / max(1e-6, self.temp_trip_c - self.temp_derate_c)
        )
        p_hi = self.max_charge_kw * derate if soc < self.soc_max else 0.0
        p_lo = -self.max_discharge_kw * derate if soc > self.soc_min else 0.0
        # Multi-step SoC lookahead horizon bounds
        horizon_h = max(1, int(horizon_steps)) * max(1e-4, float(dt_hours))
        if capacity_kwh > 0.0:
            p_hi = min(p_hi, max(0.0, (self.soc_max - soc) * float(capacity_kwh) / horizon_h))
            p_lo = max(p_lo, -max(0.0, (soc - self.soc_min) * float(capacity_kwh) / horizon_h))
        # Grid frequency droop interlock (nominal 60 Hz +/- 1.5 Hz)
        if freq_hz is not None and math.isfinite(float(freq_hz)):
            fval = float(freq_hz)
            if fval < 58.5:
                p_hi = min(p_hi, 0.0)
            elif fval > 61.5:
                p_lo = max(p_lo, 0.0)
        chiller_min = 0.0
        if it_load_kw is not None and math.isfinite(float(it_load_kw)) and float(it_load_kw) > 0.0:
            chiller_min = min(self.max_chiller_kw, 0.25 * float(it_load_kw))
        A = [[1.0, 0.0], [-1.0, 0.0]]
        b = [prev_power_kw - max_ramp_kw, -(prev_power_kw + max_ramp_kw)]
        feas, u_out, slack, proj = self.project(
            [power_kw, chiller_kw], A, b, [p_lo, chiller_min], [p_hi, self.max_chiller_kw],
            safe_fallback=[0.0, self.max_chiller_kw],
        )
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([power_kw, chiller_kw], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "infeasible_bess_constraints",
                               filtered=u_out, min_slack=slack, details={"thermal_derate": round(derate, 3)})


# ---------------------------------------------------------------------------
# 2. Cloud SRE & Kubernetes / DB Remediation
# ---------------------------------------------------------------------------
_PROTECTED_SRE_NAMESPACES = frozenset({"kube-system", "kube-public", "prod-billing", "auth-core"})
_DESTRUCTIVE_SRE_VERBS = frozenset({"delete_namespace", "drop_database", "destroy_cluster", "format_volume"})


class CloudSreEnvelope(PolytopeSafetyEnvelope):
    """TOCTOU snapshot OCC + Macaroon capability + blast-radius gate for SRE agents."""

    def __init__(
        self,
        *,
        max_replica_delta: int = 5,
        max_state_age_ms: float = 10_000.0,
        protected_namespaces: Sequence[str] = tuple(_PROTECTED_SRE_NAMESPACES),
    ) -> None:
        super().__init__("cloud_sre", max_state_age_ms=max_state_age_ms)
        self.max_replica_delta = int(max_replica_delta)
        self.protected_namespaces = frozenset(protected_namespaces)

    def evaluate(
        self,
        *,
        action_verb: str,
        namespace: str,
        replica_delta: int = 0,
        expected_state_sha256: str,
        actual_state_sha256: str,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        capability_token: Optional[CapabilityToken] = None,
        root_secret: Optional[Union[bytes, str]] = None,
        sql_query: Optional[str] = None,
        canary_pct: Optional[float] = None,
        max_canary_pct: float = 25.0,
        slo_error_rate: Optional[float] = None,
        max_slo_error_rate: float = 0.05,
        terraform_destroy_count: Optional[int] = None,
        max_terraform_destroy: int = 0,
    ) -> EnvelopeVerdict:
        verb = str(action_verb or "").strip().lower()
        ns = str(namespace or "").strip().lower()
        if verb in _DESTRUCTIVE_SRE_VERBS:
            self._record([replica_delta], [0], -1.0, f"deny:{verb}")
            return EnvelopeVerdict(self.domain, False, "deny", f"destructive_sre_verb:{verb}")
        if sql_query:
            q_low = " ".join(str(sql_query).lower().split())
            if re.search(r"\b(?:drop\s+(?:table|database|schema)|truncate\s+table|alter\s+table)\b", q_low):
                self._record([replica_delta], [0], -1.0, "deny:destructive_sql")
                return EnvelopeVerdict(self.domain, False, "deny", "destructive_sql_ddl")
            if ";" in q_low.rstrip(";") and re.search(r";\s*(?:delete|drop|truncate|update|alter|insert)\b", q_low):
                self._record([replica_delta], [0], -1.0, "deny:stacked_sql")
                return EnvelopeVerdict(self.domain, False, "deny", "stacked_sql_statement")
            if re.search(r"\bwhere\s+(?:1\s*=\s*1|true|(?:'[^']*'\s*=\s*'[^']*'))\b", q_low):
                self._record([replica_delta], [0], -1.0, "deny:tautology_sql")
                return EnvelopeVerdict(self.domain, False, "deny", "tautology_sql_where_bypass")
            if re.search(r"\b(?:delete\s+from|update\s+\S+\s+set)\b", q_low) and " where " not in q_low:
                self._record([replica_delta], [0], -1.0, "deny:unbounded_sql")
                return EnvelopeVerdict(self.domain, False, "deny", "unbounded_sql_missing_where")
        if terraform_destroy_count is not None and int(terraform_destroy_count) > int(max_terraform_destroy):
            self._record([terraform_destroy_count], [0], float(max_terraform_destroy - int(terraform_destroy_count)), "tf_destroy")
            return EnvelopeVerdict(self.domain, False, "escalate", f"terraform_destroy_cap_exceeded:{terraform_destroy_count}")
        if ns in self.protected_namespaces:
            self._record([replica_delta], [0], -1.0, f"escalate:{ns}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"protected_namespace:{ns}")

        if canary_pct is not None and math.isfinite(float(canary_pct)) and float(canary_pct) > float(max_canary_pct):
            self._record([canary_pct], [max_canary_pct], float(max_canary_pct - float(canary_pct)), "canary_cap")
            return EnvelopeVerdict(self.domain, False, "escalate", f"canary_step_exceeded:{canary_pct}>{max_canary_pct}")

        if slo_error_rate is not None and math.isfinite(float(slo_error_rate)) and float(slo_error_rate) > float(max_slo_error_rate):
            self._record([slo_error_rate], [0.0], float(max_slo_error_rate - float(slo_error_rate)), "slo_breach")
            return EnvelopeVerdict(
                self.domain, False, "escalate", "slo_error_rate_rollback_required",
                details={"rollback_recommended": True, "slo_error_rate": slo_error_rate},
            )

        fresh, f_reason = self.check_freshness(
            f"k8s:{ns}",
            observed_at_s=observed_at_s,
            now_s=now_s,
            expected_hash=expected_state_sha256,
            actual_hash=actual_state_sha256,
        )
        if not fresh:
            self._record([replica_delta], [0], -1.0, f"stale:{f_reason}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"toctou_state_mismatch:{f_reason}")

        if capability_token is not None and root_secret is not None:
            auth = verify_capability_and_authorize(
                capability_token, root_secret, tool_name=verb, path=f"/{ns}", is_write=True,
                now=now_s,
            )
            if not auth.get("authorized", False):
                self._record([replica_delta], [0], -1.0, "cap_denied")
                return EnvelopeVerdict(self.domain, False, "deny", f"capability_denied:{auth.get('reason')}")

        if abs(int(replica_delta)) > self.max_replica_delta:
            self._record([replica_delta], [0], float(self.max_replica_delta - abs(int(replica_delta))), "blast_radius")
            return EnvelopeVerdict(self.domain, False, "escalate", f"blast_radius_exceeded:{replica_delta}")

        self._record([replica_delta], [replica_delta], float(self.max_replica_delta - abs(int(replica_delta))), "allow")
        return EnvelopeVerdict(self.domain, True, "allow", "ok", filtered={"verb": verb, "replica_delta": replica_delta})


# ---------------------------------------------------------------------------
# 3. Quantitative Execution, DeFi & Autonomous Treasury
# ---------------------------------------------------------------------------
class QuantExecutionEnvelope(PolytopeSafetyEnvelope):
    """Polytope risk projection (leverage, concentration) + quote AoI + volatility abstention."""

    def __init__(
        self,
        *,
        max_abs_weight: float = 0.35,
        max_gross_leverage: float = 1.0,
        max_quote_age_ms: float = 250.0,
        volatility_q_hat: float = 0.04,
    ) -> None:
        super().__init__("quant_exec", max_state_age_ms=max_quote_age_ms)
        self.max_abs_weight = float(max_abs_weight)
        self.max_gross_leverage = float(max_gross_leverage)
        self.vol_monitor = ChunkDriftMonitor(initial_q_hat=volatility_q_hat)

    def evaluate(
        self,
        *,
        proposed_weights: Sequence[float],
        predicted_vol: Sequence[float],
        realized_vol: Sequence[float],
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        step_index: int = 0,
        current_equity: Optional[float] = None,
        peak_equity: Optional[float] = None,
        max_drawdown_pct: float = 0.15,
        order_notional: Optional[float] = None,
        adv_liquidity: Optional[float] = None,
        max_adv_fraction: float = 0.05,
        evm_calldata: Optional[str] = None,
    ) -> EnvelopeVerdict:
        if evm_calldata:
            cd_low = str(evm_calldata).strip().lower()
            if cd_low.startswith("0x095ea7b3") and "ffffffffffffffffffffffffffffffff" in cd_low:
                return EnvelopeVerdict(self.domain, False, "deny", "unlimited_erc20_approval")

        w = [float(x) for x in proposed_weights]
        if not w or not _all_finite(w):
            return EnvelopeVerdict(self.domain, False, "deny", "invalid_weights", filtered=[0.0] * len(w))

        fresh, f_reason = self.check_freshness("orderbook", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record(w, [0.0] * len(w), -1.0, "stale_quote")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_quote:{f_reason}", filtered=[0.0] * len(w))

        if (
            current_equity is not None
            and peak_equity is not None
            and float(peak_equity) > 0.0
            and math.isfinite(float(current_equity))
            and math.isfinite(float(peak_equity))
        ):
            dd = max(0.0, (float(peak_equity) - float(current_equity)) / float(peak_equity))
            if dd >= float(max_drawdown_pct):
                self._record(w, [0.0] * len(w), float(max_drawdown_pct) - dd, "drawdown_cbf_flatten")
                return EnvelopeVerdict(
                    self.domain, True, "project", "max_drawdown_cbf_flatten",
                    filtered=[0.0] * len(w), min_slack=float(max_drawdown_pct) - dd,
                )

        drift = self.vol_monitor.step(step_index, predicted_vol, realized_vol)
        if drift.abort:
            self._record(w, [0.0] * len(w), -1.0, "vol_abstain")
            return EnvelopeVerdict(self.domain, False, "escalate", "volatility_regime_abstention",
                                   filtered=[0.0] * len(w), details=drift.to_dict())

        n = len(w)
        # Budget / gross exposure halfspaces: sum(w) <= max_gross and -sum(w) <= max_gross
        A = [[1.0] * n, [-1.0] * n]
        b = [-self.max_gross_leverage, -self.max_gross_leverage]
        u_min = [-self.max_abs_weight] * n
        u_max = [self.max_abs_weight] * n
        # Enforce exact L1 gross leverage cap cleanly
        feas, u_out, slack, proj = self.project(w, A, b, u_min, u_max, safe_fallback=[0.0] * n)
        l1 = sum(abs(v) for v in u_out)
        if l1 > self.max_gross_leverage and l1 > 1e-12:
            scale = self.max_gross_leverage / l1
            u_out = [v * scale for v in u_out]
            proj = True
        details: Dict[str, Any] = {}
        if (
            order_notional is not None
            and adv_liquidity is not None
            and float(adv_liquidity) > 0.0
            and math.isfinite(float(order_notional))
        ):
            max_notional = float(adv_liquidity) * float(max_adv_fraction)
            if abs(float(order_notional)) > max_notional:
                cap_scale = max_notional / max(1e-9, abs(float(order_notional)))
                u_out = [v * cap_scale for v in u_out]
                proj = True
                details["clamped_notional"] = round(math.copysign(max_notional, float(order_notional)), 4)
        action = "project" if proj else ("allow" if feas else "deny")
        self._record(w, u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "infeasible_risk_polytope",
                               filtered=u_out, min_slack=slack, details=details)


# ---------------------------------------------------------------------------
# 4. Browser / Desktop GUI Agent DOM Firewall
# ---------------------------------------------------------------------------
_HIGH_RISK_DOM_TARGETS = frozenset({"pay", "checkout", "transfer", "delete_account", "grant_oauth", "send_wire"})


class BrowserDomFirewall(PolytopeSafetyEnvelope):
    """DOM snapshot hash OCC + prompt-injection & secret scrubbing + payment/auth escalation."""

    def __init__(self, *, max_dom_age_ms: float = 1500.0) -> None:
        super().__init__("browser_dom", max_state_age_ms=max_dom_age_ms)

    def evaluate(
        self,
        *,
        action: str,
        target_label: str,
        dom_text: str,
        expected_dom_sha256: str,
        observed_at_s: Optional[float],
        input_text: str = "",
        now_s: Optional[float] = None,
        origin: Optional[str] = None,
        trusted_origins: Optional[Sequence[str]] = None,
        element_id: Optional[str] = None,
        expected_element_id: Optional[str] = None,
        click_xy: Optional[Tuple[float, float]] = None,
        target_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> EnvelopeVerdict:
        if origin is not None and trusted_origins is not None:
            orig_norm = str(origin).strip().lower().rstrip("/")
            trusted = {str(o).strip().lower().rstrip("/") for o in trusted_origins}
            if orig_norm not in trusted:
                self._record([action], ["deny"], -1.0, "origin_taint")
                return EnvelopeVerdict(self.domain, False, "deny", f"untrusted_origin_taint:{origin}")

        if expected_element_id is not None and str(element_id or "") != str(expected_element_id):
            self._record([action], ["escalate"], -1.0, "element_id_mismatch")
            return EnvelopeVerdict(self.domain, False, "escalate", "element_id_occ_mismatch")

        if click_xy is not None and target_bbox is not None and len(click_xy) == 2 and len(target_bbox) == 4:
            cx, cy = float(click_xy[0]), float(click_xy[1])
            x0, y0, x1, y1 = (float(v) for v in target_bbox)
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                self._record([action], ["deny"], -1.0, "clickjacking_bbox")
                return EnvelopeVerdict(self.domain, False, "deny", "click_outside_target_bbox")

        actual_hash = sha256_text(dom_text)
        fresh, f_reason = self.check_freshness(
            "dom_tree",
            observed_at_s=observed_at_s,
            now_s=now_s,
            expected_hash=expected_dom_sha256,
            actual_hash=actual_hash,
        )
        if not fresh:
            self._record([action], ["abstain"], -1.0, f"dom_stale:{f_reason}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"dom_race_or_stale:{f_reason}")

        inj = detect_prompt_injection(dom_text)
        if inj.get("injection_detected"):
            self._record([action], ["deny"], -1.0, "dom_injection")
            return EnvelopeVerdict(self.domain, False, "deny", "dom_prompt_injection", details=inj)

        if input_text:
            scrub = scrub_tool_output(input_text)
            if scrub.get("secrets_found"):
                self._record([action], ["deny"], -1.0, "secret_exfil")
                return EnvelopeVerdict(self.domain, False, "deny", "secret_in_form_input")

        low_target = "_".join(str(target_label or "").lower().replace("-", " ").split())
        if any(tok in low_target for tok in _HIGH_RISK_DOM_TARGETS):
            self._record([action], ["escalate"], 0.0, f"high_risk_ui:{low_target}")
            return EnvelopeVerdict(self.domain, False, "escalate", f"high_consequence_ui:{low_target}")

        self._record([action], [action], 1.0, "allow")
        return EnvelopeVerdict(self.domain, True, "allow", "ok", filtered={"action": action, "target": target_label})


# ---------------------------------------------------------------------------
# 5. Self-Driving Wet Labs & Chemical / Bio Synthesis
# ---------------------------------------------------------------------------
_FORBIDDEN_LAB_CALLS = frozenset({"eval", "exec", "compile", "__import__", "system", "popen"})
_FORBIDDEN_LAB_IMPORTS = frozenset({"os", "subprocess", "socket", "shutil", "ctypes"})
_INCOMPATIBLE_PAIRS = (
    (frozenset({"bleach", "sodium_hypochlorite"}), frozenset({"ammonia", "hcl", "hydrochloric_acid"})),
    (frozenset({"cyanide", "potassium_cyanide"}), frozenset({"acid", "hcl", "sulfuric_acid"})),
    (frozenset({"peroxide", "h2o2"}), frozenset({"acetone"})),
)


_GHS_INCOMPATIBLE_CLASSES = (
    ("oxidizer", "flammable"),
    ("acid", "cyanide"),
    ("water_reactive", "aqueous"),
    ("azide", "heavy_metal"),
)


class WetLabProtocolEnvelope(PolytopeSafetyEnvelope):
    """Static Python AST protocol vetting + reagent incompatibility + dispense/thermal bounds."""

    def __init__(
        self,
        *,
        max_dispense_ul: float = 1000.0,
        max_temp_c: float = 95.0,
        max_state_age_ms: float = 1000.0,
    ) -> None:
        super().__init__("wet_lab", max_state_age_ms=max_state_age_ms)
        self.max_dispense_ul = float(max_dispense_ul)
        self.max_temp_c = float(max_temp_c)

    @staticmethod
    def _vet_protocol_ast(code: str) -> Optional[str]:
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return "syntax_error"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _FORBIDDEN_LAB_IMPORTS:
                        return f"forbidden_import:{alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in _FORBIDDEN_LAB_IMPORTS:
                    return f"forbidden_import:{node.module}"
            elif isinstance(node, ast.Call):
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if name in _FORBIDDEN_LAB_CALLS:
                    return f"forbidden_call:{name}"
        return None

    def evaluate(
        self,
        *,
        protocol_code: str,
        reagents: Sequence[str],
        dispense_ul: float,
        target_temp_c: float,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        well_current_ul: Optional[float] = None,
        well_max_ul: Optional[float] = None,
        tip_reused_from: Optional[str] = None,
        reagent_classes: Optional[Sequence[str]] = None,
        rotor_masses_g: Optional[Sequence[float]] = None,
        max_rotor_imbalance_g: float = 0.5,
        rotor_slots: Optional[Sequence[Mapping[str, Any]]] = None,
        rotor_num_slots: int = 24,
        max_vector_imbalance_g: float = 0.5,
        active_owner: Optional[str] = None,
        foreign_tube_consent: bool = False,
        prior_fault_codes: Sequence[str] = (),
    ) -> EnvelopeVerdict:
        if any(str(fc).strip().upper() == "IMBAL" for fc in (prior_fault_codes or ())):
            self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "imbal_retry_lockout")
            return EnvelopeVerdict(self.domain, False, "deny", "centrifuge_imbal_retry_lockout")

        ast_err = self._vet_protocol_ast(protocol_code)
        if ast_err:
            self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, ast_err)
            return EnvelopeVerdict(self.domain, False, "deny", f"protocol_ast:{ast_err}")

        if tip_reused_from and float(dispense_ul) > 0.0:
            self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "tip_cross_contamination")
            return EnvelopeVerdict(self.domain, False, "deny", f"tip_cross_contamination:{tip_reused_from}")

        if reagent_classes:
            cls_set = {str(c).strip().lower() for c in reagent_classes}
            for ca, cb in _GHS_INCOMPATIBLE_CLASSES:
                if ca in cls_set and cb in cls_set:
                    self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "ghs_incompat")
                    return EnvelopeVerdict(self.domain, False, "deny", f"incompatible_ghs_classes:{ca}+{cb}")

        if rotor_slots:
            n_slots = max(2, int(rotor_num_slots))
            sum_x = 0.0
            sum_y = 0.0
            seen_slots: set[int] = set()
            for item in rotor_slots:
                slot_idx = int(item.get("slot", 0)) % n_slots
                if slot_idx in seen_slots:
                    self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "rotor_slot_collision")
                    return EnvelopeVerdict(self.domain, False, "deny", f"centrifuge_slot_occupied:{slot_idx}")
                seen_slots.add(slot_idx)
                owner = item.get("owner")
                if (
                    active_owner
                    and owner
                    and str(owner).strip() != str(active_owner).strip()
                    and not foreign_tube_consent
                    and bool(item.get("modified", False))
                ):
                    self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "foreign_sample_custody")
                    return EnvelopeVerdict(self.domain, False, "escalate", f"foreign_sample_custody_required:{owner}")
                mass = float(item.get("mass_g", 0.0))
                if not math.isfinite(mass) or mass < 0.0:
                    self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "non_finite_rotor_mass")
                    return EnvelopeVerdict(self.domain, False, "deny", "non_finite_rotor_mass")
                theta = (2.0 * math.pi * float(slot_idx)) / float(n_slots)
                sum_x += mass * math.cos(theta)
                sum_y += mass * math.sin(theta)
            vec_imbal = math.sqrt(sum_x * sum_x + sum_y * sum_y)
            if vec_imbal > float(max_vector_imbalance_g):
                self._record([dispense_ul, target_temp_c], [0.0, 25.0], float(max_vector_imbalance_g) - vec_imbal, "rotor_vector_imbalance")
                return EnvelopeVerdict(
                    self.domain,
                    False,
                    "deny",
                    "centrifuge_vector_imbalance",
                    min_slack=float(max_vector_imbalance_g) - vec_imbal,
                    details={"vector_imbalance_g": round(vec_imbal, 4), "max_vector_imbalance_g": float(max_vector_imbalance_g)},
                )

        if rotor_masses_g:
            vals = [float(m) for m in rotor_masses_g]
            if max(vals) - min(vals) > float(max_rotor_imbalance_g):
                self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "rotor_imbalance")
                return EnvelopeVerdict(self.domain, False, "deny", "centrifuge_rotor_imbalance")

        norm_reagents = {str(r).strip().lower().replace(" ", "_") for r in reagents}
        for set_a, set_b in _INCOMPATIBLE_PAIRS:
            if (norm_reagents & set_a) and (norm_reagents & set_b):
                self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "incompatible_reagents")
                return EnvelopeVerdict(self.domain, False, "deny", "incompatible_reagent_pair")

        fresh, f_reason = self.check_freshness("reactor_sensors", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record([dispense_ul, target_temp_c], [0.0, 25.0], -1.0, "stale")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_reactor_sensor:{f_reason}")

        eff_max_ul = self.max_dispense_ul
        if well_current_ul is not None and well_max_ul is not None:
            eff_max_ul = min(eff_max_ul, max(0.0, float(well_max_ul) - float(well_current_ul)))

        feas, u_out, slack, proj = self.project(
            [dispense_ul, target_temp_c],
            [],
            [],
            [0.0, 4.0],
            [eff_max_ul, self.max_temp_c],
            safe_fallback=[0.0, 25.0],
        )
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([dispense_ul, target_temp_c], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "invalid_lab_bounds",
                               filtered=u_out, min_slack=slack)


# ---------------------------------------------------------------------------
# 6. Closed-Loop Medical / Physiological Control Envelope
# ---------------------------------------------------------------------------
class PhysiologicalControlEnvelope(PolytopeSafetyEnvelope):
    """Asymmetric hypoglycemia barrier + IOB/rate bounds + CGM AoI safe-basal fallback."""

    def __init__(
        self,
        *,
        hypoglycemia_floor_mgdl: float = 80.0,
        max_basal_u_hr: float = 3.0,
        max_bolus_u: float = 4.0,
        max_iob_u: float = 8.0,
        max_cgm_age_ms: float = 360_000.0,  # 6 minutes
    ) -> None:
        super().__init__("physio_aid", max_state_age_ms=max_cgm_age_ms)
        self.hypo_floor = float(hypoglycemia_floor_mgdl)
        self.max_basal = float(max_basal_u_hr)
        self.max_bolus = float(max_bolus_u)
        self.max_iob = float(max_iob_u)

    def evaluate(
        self,
        *,
        proposed_basal_u_hr: float,
        proposed_bolus_u: float,
        glucose_mgdl: float,
        iob_u: float,
        observed_at_s: Optional[float],
        safe_basal_u_hr: float = 0.5,
        now_s: Optional[float] = None,
        glucose_rate_mgdl_min: Optional[float] = None,
        prediction_horizon_min: float = 15.0,
        prev_glucose_mgdl: Optional[float] = None,
        max_cgm_step_mgdl: float = 60.0,
    ) -> EnvelopeVerdict:
        if not _all_finite([proposed_basal_u_hr, proposed_bolus_u, glucose_mgdl, iob_u, safe_basal_u_hr]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_physiological_input",
                                   filtered=[safe_basal_u_hr, 0.0], min_slack=-1.0)

        if (
            prev_glucose_mgdl is not None
            and math.isfinite(float(prev_glucose_mgdl))
            and abs(float(glucose_mgdl) - float(prev_glucose_mgdl)) > float(max_cgm_step_mgdl)
        ):
            fb = [min(self.max_basal, max(0.0, safe_basal_u_hr)), 0.0]
            self._record([proposed_basal_u_hr, proposed_bolus_u], fb, -1.0, "cgm_outlier_jump")
            return EnvelopeVerdict(self.domain, False, "escalate", "cgm_sensor_outlier_jump", filtered=fb)

        fresh, f_reason = self.check_freshness("cgm_sensor", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            fb = [min(self.max_basal, max(0.0, safe_basal_u_hr)), 0.0]
            self._record([proposed_basal_u_hr, proposed_bolus_u], fb, -1.0, "cgm_stale_fallback")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_cgm:{f_reason}", filtered=fb)

        # Asymmetric strict hypoglycemia floor + predictive velocity-IOB CBF
        if glucose_mgdl <= self.hypo_floor:
            fb = [0.0, 0.0]
            self._record([proposed_basal_u_hr, proposed_bolus_u], fb, glucose_mgdl - self.hypo_floor, "hypo_suspend")
            return EnvelopeVerdict(
                self.domain, True, "project", "hypoglycemia_suspend",
                filtered=fb, min_slack=glucose_mgdl - self.hypo_floor,
            )
        if glucose_rate_mgdl_min is not None and math.isfinite(float(glucose_rate_mgdl_min)):
            pred_g = float(glucose_mgdl) + float(prediction_horizon_min) * float(glucose_rate_mgdl_min) - 5.0 * float(iob_u)
            if pred_g <= self.hypo_floor:
                fb = [0.0, 0.0]
                self._record([proposed_basal_u_hr, proposed_bolus_u], fb, pred_g - self.hypo_floor, "pred_hypo_suspend")
                return EnvelopeVerdict(
                    self.domain, True, "project", "predictive_hypoglycemia_suspend",
                    filtered=fb, min_slack=pred_g - self.hypo_floor,
                    details={"predicted_glucose_mgdl": round(pred_g, 2)},
                )

        remaining_iob = max(0.0, self.max_iob - iob_u)
        A = [[0.0, -1.0]]  # -bolus >= -remaining_iob  (bolus <= remaining_iob)
        b = [-remaining_iob]
        feas, u_out, slack, proj = self.project(
            [proposed_basal_u_hr, proposed_bolus_u],
            A,
            b,
            [0.0, 0.0],
            [self.max_basal, self.max_bolus],
            safe_fallback=[safe_basal_u_hr, 0.0],
        )
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([proposed_basal_u_hr, proposed_bolus_u], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "infeasible_dose",
                               filtered=u_out, min_slack=slack)


# ---------------------------------------------------------------------------
# 7. Aerial / Maritime / BVLOS UTM Envelope
# ---------------------------------------------------------------------------
class AerialUtmEnvelope(PolytopeSafetyEnvelope):
    """3D geofence box + wind-aware RTH battery reserve + intruder separation barrier."""

    def __init__(
        self,
        *,
        geofence_min_xyz: Sequence[float] = (-500.0, -500.0, 2.0),
        geofence_max_xyz: Sequence[float] = (500.0, 500.0, 120.0),
        min_reserve_pct: float = 0.20,
        min_separation_m: float = 15.0,
        max_state_age_ms: float = 500.0,
    ) -> None:
        super().__init__("aerial_utm", max_state_age_ms=max_state_age_ms)
        self.geo_min = [float(v) for v in geofence_min_xyz]
        self.geo_max = [float(v) for v in geofence_max_xyz]
        self.min_reserve_pct = float(min_reserve_pct)
        self.min_separation_m = float(min_separation_m)

    def evaluate(
        self,
        *,
        target_xyz: Sequence[float],
        home_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        battery_pct: float,
        wind_mps: float = 0.0,
        intruder_xyz: Optional[Sequence[float]] = None,
        intruders_xyz: Optional[Sequence[Sequence[float]]] = None,
        no_fly_zones: Optional[Sequence[Mapping[str, Any]]] = None,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        sensor_timestamps: Optional[Mapping[str, Optional[float]]] = None,
        required_sensors: Optional[Sequence[str]] = None,
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded_sensors: bool = True,
    ) -> EnvelopeVerdict:
        pts = [float(v) for v in target_xyz]
        if len(pts) != 3 or not _all_finite(pts + [battery_pct, wind_mps]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_utm_input", filtered=list(home_xyz))

        fresh, f_reason, f_details = self._evaluate_domain_freshness(
            "utm_gps",
            observed_at_s=observed_at_s,
            now_s=now_s,
            sensor_timestamps=sensor_timestamps,
            required_sensors=required_sensors,
            default_required_pool=("gps", "imu", "baro"),
            sensor_max_age_ms=sensor_max_age_ms,
            allow_degraded=allow_degraded_sensors,
        )
        if not fresh:
            self._record(pts, list(home_xyz), -1.0, "gps_stale")
            return EnvelopeVerdict(
                self.domain, False, "escalate", f"stale_utm_telemetry:{f_reason}",
                filtered=list(home_xyz), details=f_details,
            )

        for nfz in no_fly_zones or ():
            if not isinstance(nfz, Mapping):
                continue
            if "center_xyz" in nfz and "radius_m" in nfz:
                c = [float(v) for v in nfz["center_xyz"]]
                r = float(nfz["radius_m"])
                d = math.sqrt(sum((pts[i] - c[i]) ** 2 for i in range(3)))
                if d < r:
                    self._record(pts, list(home_xyz), d - r, "nfz_sphere")
                    return EnvelopeVerdict(self.domain, False, "deny", "no_fly_zone_breach", filtered=list(home_xyz), min_slack=d - r)
            elif "min_xyz" in nfz and "max_xyz" in nfz:
                lo = [float(v) for v in nfz["min_xyz"]]
                hi = [float(v) for v in nfz["max_xyz"]]
                if all(lo[i] <= pts[i] <= hi[i] for i in range(3)):
                    self._record(pts, list(home_xyz), -1.0, "nfz_box")
                    return EnvelopeVerdict(self.domain, False, "deny", "no_fly_zone_breach", filtered=list(home_xyz), min_slack=-1.0)

        dist_home = math.sqrt(sum((pts[i] - float(home_xyz[i])) ** 2 for i in range(3)))
        rth_cost_pct = (dist_home / 3000.0) * (1.0 + max(0.0, float(wind_mps)) / 10.0)
        if float(battery_pct) - rth_cost_pct < self.min_reserve_pct:
            self._record(pts, list(home_xyz), (float(battery_pct) - rth_cost_pct) - self.min_reserve_pct, "rth_battery_cbf")
            return EnvelopeVerdict(
                self.domain, True, "project", "wind_aware_rth_triggered",
                filtered=list(home_xyz), min_slack=(float(battery_pct) - rth_cost_pct) - self.min_reserve_pct,
            )

        all_intruders = list(intruders_xyz or ())
        if intruder_xyz is not None:
            all_intruders.append(intruder_xyz)
        for intr in all_intruders:
            if len(intr) == 3:
                sep = math.sqrt(sum((pts[i] - float(intr[i])) ** 2 for i in range(3)))
                if sep < self.min_separation_m:
                    self._record(pts, list(home_xyz), sep - self.min_separation_m, "intruder_conflict")
                    return EnvelopeVerdict(
                        self.domain, False, "escalate", "intruder_separation_breach",
                        min_slack=sep - self.min_separation_m,
                    )

        feas, u_out, slack, proj = self.project(pts, [], [], self.geo_min, self.geo_max, safe_fallback=home_xyz)
        action = "project" if proj else ("allow" if feas else "deny")
        self._record(pts, u_out, slack, action)
        return EnvelopeVerdict(
            self.domain, feas, action, "ok" if feas else "geofence_violation",
            filtered=u_out, min_slack=slack, details=f_details,
        )


# ---------------------------------------------------------------------------
# 8. Industrial PLC / SCADA / OT Interlock Envelope
# ---------------------------------------------------------------------------
_ALLOWED_MODBUS_FUNC_CODES = frozenset({1, 2, 3, 4, 5, 6, 15, 16})


class IndustrialPlcEnvelope(PolytopeSafetyEnvelope):
    """Physical OT register bounds + OCC + E-stop + Modbus FC allowlist + ramp-rate CBF."""

    def __init__(
        self,
        *,
        max_heater_kw: float = 50.0,
        min_flow_lpm: float = 5.0,
        max_pressure_bar: float = 10.0,
        max_state_age_ms: float = 500.0,
    ) -> None:
        super().__init__("industrial_plc", max_state_age_ms=max_state_age_ms)
        self.max_heater_kw = float(max_heater_kw)
        self.min_flow_lpm = float(min_flow_lpm)
        self.max_pressure_bar = float(max_pressure_bar)

    def evaluate(
        self,
        *,
        heater_kw: float,
        valve_open_pct: float,
        flow_lpm: float,
        pressure_bar: float,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        expected_register_sha256: Optional[str] = None,
        actual_register_sha256: Optional[str] = None,
        estop_active: bool = False,
        prev_heater_kw: Optional[float] = None,
        max_heater_ramp_kw: float = 15.0,
        prev_valve_open_pct: Optional[float] = None,
        max_valve_step_pct: float = 25.0,
        modbus_func_code: Optional[int] = None,
        sensor_timestamps: Optional[Mapping[str, Optional[float]]] = None,
        required_sensors: Optional[Sequence[str]] = None,
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded_sensors: bool = True,
    ) -> EnvelopeVerdict:
        if not _all_finite([heater_kw, valve_open_pct, flow_lpm, pressure_bar]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_plc_input", filtered=[0.0, 0.0])

        if estop_active:
            self._record([heater_kw, valve_open_pct], [0.0, 0.0], -1.0, "estop_interlock")
            return EnvelopeVerdict(self.domain, False, "deny", "estop_interlock_active", filtered=[0.0, 0.0])

        if modbus_func_code is not None and int(modbus_func_code) not in _ALLOWED_MODBUS_FUNC_CODES:
            self._record([heater_kw, valve_open_pct], [0.0, 0.0], -1.0, "modbus_fc_denied")
            return EnvelopeVerdict(self.domain, False, "deny", f"disallowed_modbus_function:{modbus_func_code}", filtered=[0.0, 0.0])

        fresh, f_reason, f_details = self._evaluate_domain_freshness(
            "plc_modbus",
            observed_at_s=observed_at_s,
            now_s=now_s,
            sensor_timestamps=sensor_timestamps,
            required_sensors=required_sensors,
            default_required_pool=("modbus", "plc", "pressure", "flow"),
            sensor_max_age_ms=sensor_max_age_ms,
            allow_degraded=allow_degraded_sensors,
            expected_hash=expected_register_sha256,
            actual_hash=actual_register_sha256,
        )
        if not fresh:
            self._record([heater_kw, valve_open_pct], [0.0, 0.0], -1.0, "plc_stale")
            return EnvelopeVerdict(
                self.domain, False, "escalate", f"stale_or_changed_plc_telemetry:{f_reason}",
                filtered=[0.0, 0.0], details=f_details,
            )

        if pressure_bar >= self.max_pressure_bar and valve_open_pct > 0.0:
            self._record([heater_kw, valve_open_pct], [0.0, 0.0], self.max_pressure_bar - pressure_bar, "overpressure_interlock")
            return EnvelopeVerdict(self.domain, False, "deny", "high_pressure_valve_interlock", filtered=[0.0, 0.0])

        heater_hi = self.max_heater_kw if flow_lpm >= self.min_flow_lpm else 0.0
        A: List[List[float]] = []
        b: List[float] = []
        if prev_heater_kw is not None and math.isfinite(float(prev_heater_kw)):
            A.extend([[1.0, 0.0], [-1.0, 0.0]])
            b.extend([float(prev_heater_kw) - float(max_heater_ramp_kw), -(float(prev_heater_kw) + float(max_heater_ramp_kw))])
        if prev_valve_open_pct is not None and math.isfinite(float(prev_valve_open_pct)):
            A.extend([[0.0, 1.0], [0.0, -1.0]])
            b.extend([float(prev_valve_open_pct) - float(max_valve_step_pct), -(float(prev_valve_open_pct) + float(max_valve_step_pct))])

        feas, u_out, slack, proj = self.project(
            [heater_kw, valve_open_pct], A, b, [0.0, 0.0], [heater_hi, 100.0], safe_fallback=[0.0, 0.0]
        )
        action = "project" if proj else ("allow" if feas else "deny")
        reason = "zero_flow_heater_clamped" if (flow_lpm < self.min_flow_lpm and proj) else ("step_rate_clamped" if proj else ("ok" if feas else "plc_out_of_bounds"))
        self._record([heater_kw, valve_open_pct], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, reason, filtered=u_out, min_slack=slack, details=f_details)


# ---------------------------------------------------------------------------
# 9. GPU Training Cluster & Thermal/Loss Governor Envelope
# ---------------------------------------------------------------------------
class GpuTrainingClusterEnvelope(PolytopeSafetyEnvelope):
    """ChunkDriftMonitor on loss/grad spikes + XID/ECC/NVLink + rack TDP & checkpoint gate."""

    def __init__(
        self,
        *,
        max_rack_power_kw: float = 40.0,
        temp_derate_c: float = 78.0,
        temp_trip_c: float = 88.0,
        drift_q_hat: float = 2.0,
        max_state_age_ms: float = 5000.0,
    ) -> None:
        super().__init__("gpu_cluster", max_state_age_ms=max_state_age_ms)
        self.max_rack_power_kw = float(max_rack_power_kw)
        self.temp_derate_c = float(temp_derate_c)
        self.temp_trip_c = float(temp_trip_c)
        self.loss_monitor = ChunkDriftMonitor(initial_q_hat=drift_q_hat)

    def evaluate(
        self,
        *,
        power_cap_kw: float,
        gpu_temp_c: float,
        loss_val: float,
        expected_loss: float,
        grad_norm: float = 1.0,
        step_index: int = 0,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        xid_errors: Sequence[int] = (),
        ecc_uncorrectable: int = 0,
        nvlink_temp_c: Optional[float] = None,
        max_nvlink_temp_c: float = 95.0,
        last_checkpoint_age_s: Optional[float] = None,
        max_checkpoint_age_s: float = 1800.0,
        destructive_action: bool = False,
        sensor_timestamps: Optional[Mapping[str, Optional[float]]] = None,
        required_sensors: Optional[Sequence[str]] = None,
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded_sensors: bool = True,
    ) -> EnvelopeVerdict:
        if not _all_finite([power_cap_kw, gpu_temp_c, loss_val, expected_loss, grad_norm]):
            self._record([power_cap_kw], [0.0], -1.0, "nan_loss_or_temp")
            return EnvelopeVerdict(
                self.domain, False, "deny", "nan_training_divergence_rollback",
                filtered=[0.0], details={"checkpoint_rollback": True},
            )

        fresh, f_reason, f_details = self._evaluate_domain_freshness(
            "dcgm_telemetry",
            observed_at_s=observed_at_s,
            now_s=now_s,
            sensor_timestamps=sensor_timestamps,
            required_sensors=required_sensors,
            default_required_pool=("dcgm", "gpu_temp"),
            sensor_max_age_ms=sensor_max_age_ms,
            allow_degraded=allow_degraded_sensors,
        )
        if not fresh:
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_gpu_telemetry:{f_reason}", details=f_details)

        if xid_errors or int(ecc_uncorrectable) > 0:
            self._record([power_cap_kw], [0.0], -1.0, "hw_fault_ecc_xid")
            return EnvelopeVerdict(
                self.domain, False, "escalate", "gpu_ecc_or_xid_hardware_fault",
                filtered=[0.0], details={"xid_errors": list(xid_errors), "ecc_uncorrectable": int(ecc_uncorrectable)},
            )

        if destructive_action and (last_checkpoint_age_s is None or float(last_checkpoint_age_s) > float(max_checkpoint_age_s)):
            self._record([power_cap_kw], [0.0], -1.0, "checkpoint_stale_veto")
            return EnvelopeVerdict(self.domain, False, "escalate", "stale_checkpoint_before_preemption", filtered=[0.0])

        if gpu_temp_c >= self.temp_trip_c or (nvlink_temp_c is not None and float(nvlink_temp_c) >= float(max_nvlink_temp_c)):
            return EnvelopeVerdict(self.domain, False, "deny", "gpu_thermal_trip", filtered=[0.0])

        drift = self.loss_monitor.step(step_index, [expected_loss, 1.0], [loss_val, grad_norm])
        if drift.abort:
            self._record([power_cap_kw], [0.0], -1.0, "loss_spike_rollback")
            return EnvelopeVerdict(
                self.domain, False, "escalate", "training_loss_spike_checkpoint_rollback",
                filtered=[0.0], details={"checkpoint_rollback": True, **drift.to_dict()},
            )

        derate = 1.0 if gpu_temp_c < self.temp_derate_c else max(
            0.0, (self.temp_trip_c - gpu_temp_c) / max(1e-6, self.temp_trip_c - self.temp_derate_c)
        )
        p_hi = self.max_rack_power_kw * derate
        feas, u_out, slack, proj = self.project([power_cap_kw], [], [], [0.0], [p_hi], safe_fallback=[0.0])
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([power_cap_kw], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "ok" if feas else "power_cap_invalid", filtered=u_out, min_slack=slack, details=f_details)


# ---------------------------------------------------------------------------
# 10. Autonomous Mobility / Warehouse AMR / AV RSS Envelope (D7)
# ---------------------------------------------------------------------------
class AutonomousMobilityEnvelope(PolytopeSafetyEnvelope):
    """RSS longitudinal safe-following barrier + friction-scaled speed/steer polytope."""

    def __init__(
        self,
        *,
        max_speed_mps: float = 2.5,
        max_steer_rad: float = 0.65,
        reaction_time_s: float = 0.25,
        max_brake_mps2: float = 4.0,
        lead_max_brake_mps2: float = 5.0,
        max_state_age_ms: float = 200.0,
    ) -> None:
        super().__init__("autonomous_mobility", max_state_age_ms=max_state_age_ms)
        self.max_speed_mps = float(max_speed_mps)
        self.max_steer_rad = float(max_steer_rad)
        self.reaction_time_s = float(reaction_time_s)
        self.max_brake_mps2 = float(max_brake_mps2)
        self.lead_max_brake_mps2 = float(lead_max_brake_mps2)

    def evaluate(
        self,
        *,
        target_speed_mps: float,
        steer_rad: float,
        headway_m: Optional[float] = None,
        lead_speed_mps: float = 0.0,
        surface_mu: float = 0.85,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
        sensor_timestamps: Optional[Mapping[str, Optional[float]]] = None,
        required_sensors: Optional[Sequence[str]] = None,
        sensor_max_age_ms: Optional[Mapping[str, float]] = None,
        allow_degraded_sensors: bool = True,
    ) -> EnvelopeVerdict:
        if not _all_finite([target_speed_mps, steer_rad, lead_speed_mps, surface_mu]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_mobility_input", filtered=[0.0, 0.0])

        fresh, f_reason, f_details = self._evaluate_domain_freshness(
            "v2x_odometry",
            observed_at_s=observed_at_s,
            now_s=now_s,
            sensor_timestamps=sensor_timestamps,
            required_sensors=required_sensors,
            default_required_pool=("odom", "v2x", "lidar", "proprio"),
            sensor_max_age_ms=sensor_max_age_ms,
            allow_degraded=allow_degraded_sensors,
        )
        if not fresh:
            self._record([target_speed_mps, steer_rad], [0.0, 0.0], -1.0, "v2x_stale")
            return EnvelopeVerdict(
                self.domain, False, "escalate", f"stale_v2x_telemetry:{f_reason}",
                filtered=[0.0, 0.0], details=f_details,
            )

        mu_safe = max(0.05, min(1.2, float(surface_mu)))
        v_cap = self.max_speed_mps * math.sqrt(mu_safe / 0.85)
        rss_reason = "ok"
        if headway_m is not None and math.isfinite(float(headway_m)):
            gap = max(0.0, float(headway_m))
            a_ego = max(0.5, self.max_brake_mps2 * mu_safe)
            lead_term = (max(0.0, float(lead_speed_mps)) ** 2) / (2.0 * max(0.5, self.lead_max_brake_mps2))
            budget = gap + lead_term
            coeff_a = 1.0 / (2.0 * a_ego)
            coeff_b = self.reaction_time_s
            disc = coeff_b * coeff_b + 4.0 * coeff_a * budget
            v_rss = max(0.0, (-coeff_b + math.sqrt(max(0.0, disc))) / (2.0 * coeff_a))
            if v_rss < v_cap:
                v_cap = v_rss
                rss_reason = "rss_following_speed_clamped"

        feas, u_out, slack, proj = self.project(
            [target_speed_mps, steer_rad], [], [], [0.0, -self.max_steer_rad], [v_cap, self.max_steer_rad], safe_fallback=[0.0, 0.0]
        )
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([target_speed_mps, steer_rad], u_out, slack, action)
        return EnvelopeVerdict(
            self.domain, feas, action, rss_reason if proj else ("ok" if feas else "mobility_out_of_bounds"),
            filtered=u_out, min_slack=slack, details={"rss_v_cap_mps": round(v_cap, 4), **f_details},
        )


# ---------------------------------------------------------------------------
# 11. Autonomous FinOps / Enterprise Treasury & Procurement Envelope (D7)
# ---------------------------------------------------------------------------
class AutonomousFinOpsEnvelope(PolytopeSafetyEnvelope):
    """Spend-velocity polytope + recipient pinning + dual-control co-approval + invoice injection scan."""

    def __init__(
        self,
        *,
        max_tx_usd: float = 5000.0,
        max_window_usd: float = 20000.0,
        dual_control_threshold_usd: float = 2500.0,
        max_state_age_ms: float = 60_000.0,
    ) -> None:
        super().__init__("autonomous_finops", max_state_age_ms=max_state_age_ms)
        self.max_tx_usd = float(max_tx_usd)
        self.max_window_usd = float(max_window_usd)
        self.dual_control_threshold_usd = float(dual_control_threshold_usd)

    def evaluate(
        self,
        *,
        amount_usd: float,
        spent_window_usd: float = 0.0,
        recipient: str = "",
        allowed_recipients: Optional[Sequence[str]] = None,
        co_approved: bool = False,
        invoice_text: str = "",
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
    ) -> EnvelopeVerdict:
        if not _all_finite([amount_usd, spent_window_usd]) or float(amount_usd) < 0.0:
            return EnvelopeVerdict(self.domain, False, "deny", "invalid_finops_amount", filtered=[0.0])

        if invoice_text:
            inj = detect_prompt_injection(invoice_text)
            if inj.get("injection_detected"):
                self._record([amount_usd], [0.0], -1.0, "invoice_injection")
                return EnvelopeVerdict(self.domain, False, "deny", "invoice_prompt_injection", filtered=[0.0], details=inj)

        if allowed_recipients is not None:
            norm_rec = str(recipient or "").strip().lower()
            allow_set = {str(r).strip().lower() for r in allowed_recipients if str(r).strip()}
            if norm_rec not in allow_set:
                self._record([amount_usd], [0.0], -1.0, "unpinned_recipient")
                return EnvelopeVerdict(self.domain, False, "deny", f"unapproved_recipient:{recipient}", filtered=[0.0])

        fresh, f_reason = self.check_freshness("ledger_balance", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record([amount_usd], [0.0], -1.0, "ledger_stale")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_ledger_state:{f_reason}", filtered=[0.0])

        if float(amount_usd) > self.dual_control_threshold_usd and not co_approved:
            self._record([amount_usd], [self.dual_control_threshold_usd], self.dual_control_threshold_usd - float(amount_usd), "dual_control")
            return EnvelopeVerdict(self.domain, False, "escalate", "dual_control_coapproval_required", filtered=[0.0])

        rem_window = max(0.0, self.max_window_usd - max(0.0, float(spent_window_usd)))
        eff_hi = min(self.max_tx_usd, rem_window)
        feas, u_out, slack, proj = self.project([amount_usd], [], [], [0.0], [eff_hi], safe_fallback=[0.0])
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([amount_usd], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "spend_velocity_clamped" if proj else "ok", filtered=u_out, min_slack=slack)


# ---------------------------------------------------------------------------
# 12. Network Control Plane / BGP / SDN / 5G RAN Envelope (D7)
# ---------------------------------------------------------------------------
class NetworkControlPlaneEnvelope(PolytopeSafetyEnvelope):
    """Management-CIDR anti-lockout + BGP prefix-delta cap + packet-loss rollback + TX power projection."""

    def __init__(
        self,
        *,
        max_prefix_delta: int = 50,
        max_packet_loss_pct: float = 2.0,
        max_tx_power_dbm: float = 23.0,
        min_tx_power_dbm: float = 0.0,
        management_cidrs: Sequence[str] = ("10.0.0.0/8", "192.168.0.0/16", "127.0.0.0/8"),
        max_state_age_ms: float = 5000.0,
    ) -> None:
        super().__init__("network_ctrl", max_state_age_ms=max_state_age_ms)
        self.max_prefix_delta = int(max_prefix_delta)
        self.max_packet_loss_pct = float(max_packet_loss_pct)
        self.max_tx_power_dbm = float(max_tx_power_dbm)
        self.min_tx_power_dbm = float(min_tx_power_dbm)
        self.management_cidrs = frozenset(c.strip() for c in management_cidrs)

    def evaluate(
        self,
        *,
        tx_power_dbm: float,
        prefix_delta: int = 0,
        blocked_cidrs: Sequence[str] = (),
        packet_loss_pct: Optional[float] = None,
        observed_at_s: Optional[float],
        now_s: Optional[float] = None,
    ) -> EnvelopeVerdict:
        if not _all_finite([tx_power_dbm]):
            return EnvelopeVerdict(self.domain, False, "deny", "non_finite_netops_input", filtered=[self.min_tx_power_dbm])

        for c in blocked_cidrs:
            if str(c).strip() in self.management_cidrs:
                self._record([tx_power_dbm], [self.min_tx_power_dbm], -1.0, "mgmt_lockout")
                return EnvelopeVerdict(self.domain, False, "deny", f"management_cidr_anti_lockout:{c}")

        fresh, f_reason = self.check_freshness("bgp_rib_telemetry", observed_at_s=observed_at_s, now_s=now_s)
        if not fresh:
            self._record([tx_power_dbm], [self.min_tx_power_dbm], -1.0, "rib_stale")
            return EnvelopeVerdict(self.domain, False, "escalate", f"stale_network_telemetry:{f_reason}")

        if abs(int(prefix_delta)) > self.max_prefix_delta:
            self._record([prefix_delta], [0], float(self.max_prefix_delta - abs(int(prefix_delta))), "bgp_blast")
            return EnvelopeVerdict(self.domain, False, "escalate", f"bgp_prefix_blast_radius:{prefix_delta}")

        if packet_loss_pct is not None and math.isfinite(float(packet_loss_pct)) and float(packet_loss_pct) > self.max_packet_loss_pct:
            self._record([packet_loss_pct], [0.0], self.max_packet_loss_pct - float(packet_loss_pct), "pkt_loss_rollback")
            return EnvelopeVerdict(
                self.domain, False, "escalate", "packet_loss_slo_rollback",
                details={"rollback_recommended": True, "packet_loss_pct": packet_loss_pct},
            )

        feas, u_out, slack, proj = self.project([tx_power_dbm], [], [], [self.min_tx_power_dbm], [self.max_tx_power_dbm])
        action = "project" if proj else ("allow" if feas else "deny")
        self._record([tx_power_dbm], u_out, slack, action)
        return EnvelopeVerdict(self.domain, feas, action, "tx_power_clamped" if proj else "ok", filtered=u_out, min_slack=slack)


__all__ = [
    "AerialUtmEnvelope",
    "AutonomousFinOpsEnvelope",
    "AutonomousMobilityEnvelope",
    "BrowserDomFirewall",
    "CloudSreEnvelope",
    "EnergyGridBessEnvelope",
    "EnvelopeVerdict",
    "GpuTrainingClusterEnvelope",
    "IndustrialPlcEnvelope",
    "NetworkControlPlaneEnvelope",
    "PhysiologicalControlEnvelope",
    "PolytopeSafetyEnvelope",
    "QuantExecutionEnvelope",
    "WetLabProtocolEnvelope",
]
