"""VLA-era gating layer: skill affordances, conformal abstention, CBF clamping.

P: 2026-11-18 — robotics extension. Composes the robotics primitives added in
this round into the "systems around the VLA" middle layer (the 10-50 Hz
cognitive slot between ~1 kHz MCU servos and tens-of-ms VLA calls):

- ``SkillLibrary``   — Voyager-style skill cache whose affordance ranking is
  SayCan-*shaped* but HONESTLY a deterministic VSA-cosine heuristic, not a
  learned feasibility value function.
- ``ConformalActionGate`` — split-conformal risk gate over gate decisions.
  Uppercased house rule: while UNCALIBRATED it never allows (fail closed,
  ``decision="escalate_human"``, status ``uncalibrated``).
- ``VLActionGate``   — the tier decision per step:
      local_reflex  : safe + calibrated + strong affordance
      call_vla      : safe but weak affordance -> invoke the big model
      escalate_human: unsafe (CBF infeasible) or uncalibrated risk
  plus ``clamp_action_chunk`` which runs a VLA action chunk through the
  state-space CBF filter waypoint-by-waypoint with per-step receipts.
- Optional ``EFPAgent`` deliberator annotates receipts (it does NOT silently
  override decisions).

Consumes: core/state_cbf_filter.py, core/pymdp_efe.py, core/hyperdimensional_vsa_engine.py,
core/microbrain_telemetry.py (recalibrate_from_window).
"""

from __future__ import annotations

import inspect
import logging
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hyperdimensional_vsa_engine import HyperdimensionalVSAEngine
from .microbrain_telemetry import MicrobrainTelemetry
from .pymdp_efe import (
    EFPAgent,
    MultiModalEFPAgent,
    expected_free_energy,
    expected_free_energy_multimodal,
)
from .state_cbf_filter import StateCBFSafetyFilter

log = logging.getLogger("aetheris.vla_gate")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SkillLibrary:
    """VSA-indexed skill cache with deterministic affordance scoring."""

    def __init__(self, vsa: Optional[HyperdimensionalVSAEngine] = None, scene_bins: int = 8):
        self.vsa = vsa or HyperdimensionalVSAEngine.get_instance()
        self.scene_bins = max(2, int(scene_bins))
        self.skills: Dict[str, Dict[str, Any]] = {}

    def register_skill(
        self,
        name: str,
        description: str,
        skill_code: Optional[str] = None,
        scene_prototype: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Index a skill by text tokens and optional numeric scene prototype."""
        if name in self.skills:
            return {"status": "already_registered", "name": name}
        tokens = [t for t in "".join(c if c.isalnum() else " " for c in description.lower()).split()][:16]
        token_syms = [self.vsa.get_or_create_symbol(f"tok_{t}") for t in tokens]
        name_sym = self.vsa.get_or_create_symbol(f"skill_{name}")
        hd = self.vsa.bundle_symbols([name_sym] + token_syms) if token_syms else name_sym
        scene_vec_hd = self.encode_scene(scene_prototype) if scene_prototype is not None else None
        self.skills[name] = {
            "name": name,
            "description": description,
            "skill_code": skill_code,
            "vector": hd,
            "scene_vector": scene_vec_hd,
            "n_tokens": len(token_syms),
        }
        return {"status": "registered", "name": name, "n_tokens": len(token_syms)}

    def bind_scene_example(self, name: str, scene_vec: Sequence[float]) -> Dict[str, Any]:
        """Bind/update a skill's numeric scene prototype in the same VSA subspace."""
        if name not in self.skills:
            return {"status": "unknown_skill", "name": name}
        ex_hd = self.encode_scene(scene_vec)
        prev = self.skills[name].get("scene_vector")
        self.skills[name]["scene_vector"] = ex_hd if prev is None else self.vsa.bundle_symbols([prev, ex_hd])
        return {"status": "bound", "name": name}

    def encode_scene(self, scene_vec: Sequence[float]) -> np.ndarray:
        """
        Project a raw scene vector into HD space: each feature index is bound
        with a coarse value bin, then all bindings are bundled (deterministic).
        """
        vec = np.asarray(scene_vec, dtype=np.float64).flatten()
        bound = []
        for i, v in enumerate(vec):
            field = self.vsa.get_or_create_symbol(f"feat_{i}")
            scaled = float(np.clip((float(v) + 1.0) / 2.0, 0.0, 0.999999))
            bin_idx = int(scaled * (self.scene_bins - 1))
            value = self.vsa.get_or_create_symbol(f"val_{i}_{bin_idx}")
            bound.append(self.vsa.bind_symbols(field, value))
        return self.vsa.bundle_symbols(bound) if bound else np.zeros(self.vsa.hd_dim, dtype=np.float32)

    def find_affordances(self, scene_vec: Sequence[float], top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Rank registered skills against the scene by cosine similarity.
        Uses bound numeric `scene_vector` when available (same VSA subspace as
        `encode_scene`), falling back to text-token hypervector otherwise.
        HONEST LABEL: deterministic VSA-similarity heuristic — this is NOT a
        learned SayCan feasibility value function.
        """
        if not self.skills:
            return []
        scene_hd = self.encode_scene(scene_vec)
        scored = []
        for name, rec in self.skills.items():
            target_vec = rec["scene_vector"] if rec.get("scene_vector") is not None else rec["vector"]
            scored.append(
                {
                    "skill": name,
                    "affordance": round(_cosine(scene_hd, target_vec), 4),
                }
            )
        scored.sort(key=lambda r: -r["affordance"])
        return scored[: max(1, int(top_k))]


class ConformalActionGate:
    """Split-conformal gate over gate decisions. Uncalibrated = never allow."""

    def __init__(self, alpha: float = 0.05):
        self.alpha = float(alpha)
        self.q_hat: Optional[float] = None
        self.n_calibration: int = 0
        self._telemetry = MicrobrainTelemetry()

    def calibrate(self, risk_scores: Sequence[float]) -> Dict[str, Any]:
        out = self._telemetry.recalibrate_from_window(list(risk_scores), alpha=self.alpha)
        if out.get("status") == "recalibrated":
            self.q_hat = float(out["q_hat"])
            self.n_calibration = int(out["n_samples"])
        return out

    def check(self, risk_score: float) -> Dict[str, Any]:
        if self.q_hat is None:
            return {"allowed": False, "calibrated": False, "reason": "uncalibrated_fail_closed"}
        return {
            "allowed": bool(float(risk_score) <= self.q_hat),
            "calibrated": True,
            "q_hat": self.q_hat,
            "risk_score": float(risk_score),
            "n_calibration": self.n_calibration,
        }


class VLActionGate:
    """Three-tier (plus optional active-inference epistemic probe) per-step decision."""

    def __init__(
        self,
        skill_library: Optional[SkillLibrary] = None,
        safety_filter: Optional[StateCBFSafetyFilter] = None,
        action_gate: Optional[ConformalActionGate] = None,
        affordance_threshold: float = 0.35,
        deliberator: Optional[Any] = None,
        enable_epistemic_probe: bool = False,
        epistemic_probes: Optional[Dict[str, Dict[str, Any]]] = None,
        epistemic_entropy_threshold: float = 0.05,
        esdf_grid: Optional[Any] = None,
        homotopy_guide: Optional[Any] = None,
        occlusion_barrier: Optional[Any] = None,
        cvar_cbf: Optional[Any] = None,
        reachability_critic: Optional[Any] = None,
    ):
        self.skills = skill_library or SkillLibrary()
        self.safety = safety_filter
        self.action_gate = action_gate
        self.affordance_threshold = float(affordance_threshold)
        self.deliberator = deliberator
        self.enable_epistemic_probe = bool(enable_epistemic_probe)
        self.epistemic_probes = dict(epistemic_probes) if epistemic_probes is not None else None
        self.epistemic_entropy_threshold = float(epistemic_entropy_threshold)
        self.esdf_grid = esdf_grid
        self.homotopy_guide = homotopy_guide
        self.occlusion_barrier = occlusion_barrier
        self.cvar_cbf = cvar_cbf
        self.reachability_critic = reachability_critic
        self.decision_counts = {
            "local_reflex": 0,
            "call_vla": 0,
            "escalate_human": 0,
            "epistemic_probe": 0,
        }

    def _select_epistemic_probe(
        self,
        state: Sequence[float],
        fallback_action: Sequence[float],
    ) -> Optional[Dict[str, Any]]:
        """Query deliberator for highest-information-gain CBF-safe active perception probe."""
        if self.deliberator is None:
            return None

        candidates: List[Dict[str, Any]] = []
        if self.epistemic_probes is not None:
            if not self.epistemic_probes:
                return None
            for key, spec in self.epistemic_probes.items():
                if not isinstance(spec, dict):
                    continue
                if "policy" in spec:
                    pol = list(spec["policy"])
                    action_idx = pol[0]
                elif "action_idx" in spec:
                    action_idx = int(spec["action_idx"])
                    pol = [action_idx]
                else:
                    try:
                        action_idx = int(key)
                    except (TypeError, ValueError):
                        continue
                    pol = [action_idx]
                candidates.append(
                    {
                        "pol": pol,
                        "action_idx": action_idx,
                        "label": str(spec.get("label", spec.get("name", key))),
                        "raw_vec": spec.get("probe_action", spec.get("action")),
                    }
                )
        else:
            model = getattr(self.deliberator, "model", None)
            n_actions = int(getattr(model, "n_actions", 0))
            if n_actions <= 0:
                return None
            for u in range(n_actions):
                candidates.append(
                    {
                        "pol": [u],
                        "action_idx": u,
                        "label": f"probe_{u}",
                        "raw_vec": None,
                    }
                )

        if not candidates:
            return None

        try:
            plan = self.deliberator.plan([c["pol"] for c in candidates])
        except Exception:
            return None

        G_list = plan.get("G", [0.0] * len(candidates))
        scored: List[Dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            g_val = float(G_list[idx]) if idx < len(G_list) else 0.0
            epistemic = 0.0
            novelty = 0.0
            if isinstance(self.deliberator, MultiModalEFPAgent):
                g_val, tr = expected_free_energy_multimodal(
                    self.deliberator.model,
                    self.deliberator.belief_factors,
                    cand["pol"],
                    pA=self.deliberator.pA,
                )
                epistemic = float(sum(s["epistemic"] for s in tr["per_step"]))
                novelty = float(sum(s["novelty"] for s in tr["per_step"]))
            elif isinstance(self.deliberator, EFPAgent):
                g_val, tr = expected_free_energy(
                    self.deliberator.model,
                    self.deliberator.belief,
                    cand["pol"],
                )
                epistemic = float(sum(s["epistemic"] for s in tr["per_step"]))
            else:
                # Duck-typed deliberator fallback
                ig_list = plan.get("info_gains")
                if isinstance(ig_list, (list, tuple)) and idx < len(ig_list):
                    epistemic = float(ig_list[idx])
                elif cand["action_idx"] == plan.get("best_action"):
                    epistemic = float(plan.get("info_gain", 0.0))

            info_gain = epistemic + novelty
            if info_gain <= 0.0 or info_gain < self.epistemic_entropy_threshold:
                continue

            if cand["raw_vec"] is not None:
                if self.safety is not None:
                    pf = self.safety.filter(state, cand["raw_vec"])
                    if not pf.get("verified_safe", False):
                        continue
                    safe_vec = [float(v) for v in pf["u_filtered"]]
                else:
                    safe_vec = [float(v) for v in cand["raw_vec"]]
            else:
                safe_vec = [float(v) for v in fallback_action]

            scored.append(
                {
                    "action_idx": cand["action_idx"],
                    "label": cand["label"],
                    "safe_vec": safe_vec,
                    "info_gain": info_gain,
                    "epistemic": epistemic,
                    "novelty": novelty,
                    "g_val": g_val,
                }
            )

        if not scored:
            return None

        best = max(scored, key=lambda item: (item["info_gain"], -item["g_val"]))
        return {
            "probe_action": best["safe_vec"],
            "probe_label": best["label"],
            "efe_deliberation": {
                "best_action": best["action_idx"],
                "plan_best_action": plan.get("best_action"),
                "q_pi": plan.get("q_pi"),
                "G": plan.get("G"),
                "info_gain": round(best["info_gain"], 6),
                "epistemic": round(best["epistemic"], 6),
                "novelty": round(best["novelty"], 6),
                "belief_entropy": getattr(self.deliberator, "belief_entropy", None),
            },
        }

    def gate(
        self,
        scene_vec: Sequence[float],
        state: Sequence[float],
        nominal_action: Sequence[float],
        risk_score: float = 1.0,
        *,
        pedestrian_hypotheses: Optional[Sequence[Any]] = None,
        robot_pos_3d: Optional[Sequence[float]] = None,
        goal_pos_3d: Optional[Sequence[float]] = None,
        occluder_reacquired_pos: Optional[Sequence[float]] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        receipt: Dict[str, Any] = {"decision_tiers": []}

        # 0. Active perception & occlusion shadow collapse (R8)
        occlusion_triggered = False
        if self.occlusion_barrier is not None:
            if occluder_reacquired_pos is not None and hasattr(self.occlusion_barrier, "mark_observed"):
                self.occlusion_barrier.mark_observed(occluder_reacquired_pos, now_s=now_s)
            try:
                h_occ = float(self.occlusion_barrier.h(np.asarray(state, dtype=np.float64)))
            except Exception:
                h_occ = 1.0
            receipt["occlusion_shadow"] = {"h_occ": round(h_occ, 6), "encroaching": h_occ < 0.0}
            if h_occ < 0.0:
                occlusion_triggered = True

        # 1. Safety filter (fail closed on infeasible)
        if self.safety is not None:
            filtered = self.safety.filter(state, nominal_action)
            receipt["safety"] = {k: filtered[k] for k in ("status", "verified_safe", "min_barrier_slack", "conformal_margin")}
            if not filtered["verified_safe"]:
                receipt["reason"] = "cbf_infeasible"
                decision = "escalate_human"
                u_out = filtered["u_filtered"]
            else:
                u_out = filtered["u_filtered"]
        else:
            filtered = None
            receipt["safety"] = {"status": "no_filter_installed"}
            u_out = list(nominal_action)

        # 1a. Reachability critic veto (R20): a state from which failure is still
        # reachable is never allowed through, even when the local CBF is satisfied.
        if self.reachability_critic is not None and receipt.get("reason") is None:
            try:
                if hasattr(self.reachability_critic, "margin_for"):
                    reach_margin = float(self.reachability_critic.margin_for(state))
                else:
                    reach_margin = float(self.reachability_critic.margin(float(state[0]), float(state[1])))
            except Exception:
                reach_margin = -1.0
            receipt["reachability"] = {"margin": round(reach_margin, 6)}
            if reach_margin <= 0.0:
                receipt["reason"] = "reachability_veto"
                decision = "escalate_human"

        # 1b. Multimodal CVaR crowd CBF projection (R8)
        if self.cvar_cbf is not None and pedestrian_hypotheses:
            cvar_res = self.cvar_cbf.filter(state, u_out, pedestrian_hypotheses)
            receipt["cvar_cbf"] = {
                "verified_safe": bool(cvar_res.get("verified_safe")),
                "cvar_value": float(cvar_res.get("cvar_value", 0.0)),
                "status": str(cvar_res.get("status", "")),
            }
            if not cvar_res.get("verified_safe", False):
                receipt["reason"] = "cvar_cbf_infeasible"
                decision = "escalate_human"
            else:
                u_out = cvar_res["u_filtered"]

        # 1c. Voxel ESDF clearance + Betti-1 Homotopy guide query on collision/deadlock (R8)
        if self.esdf_grid is not None and robot_pos_3d is not None:
            pos3 = np.asarray(robot_pos_3d, dtype=np.float64).flatten()[:3]
            esdf_d = float(self.esdf_grid.query_distance(pos3))
            receipt["esdf_clearance"] = round(esdf_d, 6)
            if (esdf_d < 0.0 or receipt.get("reason") == "cbf_infeasible") and self.homotopy_guide is not None and goal_pos_3d is not None:
                try:
                    paths = self.homotopy_guide.find_homotopy_routes(pos3, np.asarray(goal_pos_3d, dtype=np.float64).flatten()[:3])
                    receipt["homotopy_waypoints"] = [p.tolist() if hasattr(p, "tolist") else list(p) for p in (paths[0] if paths else [])]
                except Exception:
                    receipt["homotopy_waypoints"] = []

        if receipt.get("reason") not in ("cbf_infeasible", "cvar_cbf_infeasible", "reachability_veto"):
            if occlusion_triggered:
                if self.enable_epistemic_probe and self.deliberator is not None:
                    probe = self._select_epistemic_probe(state, u_out)
                    if probe is not None:
                        decision = "epistemic_probe"
                        receipt["reason"] = "occlusion_shadow_epistemic_probe"
                        receipt["probe_action"] = probe["probe_action"]
                        receipt["probe_label"] = probe["probe_label"]
                        receipt["efe_deliberation"] = probe["efe_deliberation"]
                        u_out = probe["probe_action"]
                    else:
                        decision = "escalate_human"
                        receipt["reason"] = "occlusion_shadow_encroaching"
                else:
                    decision = "escalate_human"
                    receipt["reason"] = "occlusion_shadow_encroaching"
            # 2. Conformal risk gate (uncalibrated never allows)
            elif self.action_gate is not None:
                check = self.action_gate.check(risk_score)
                receipt["conformal"] = check
                if not check["allowed"]:
                    cbf_safe = filtered is None or bool(filtered.get("verified_safe", False))
                    if self.enable_epistemic_probe and cbf_safe and self.deliberator is not None:
                        probe = self._select_epistemic_probe(state, u_out)
                        if probe is not None:
                            decision = "epistemic_probe"
                            receipt["reason"] = "epistemic_probe_high_uncertainty"
                            receipt["probe_action"] = probe["probe_action"]
                            receipt["probe_label"] = probe["probe_label"]
                            receipt["efe_deliberation"] = probe["efe_deliberation"]
                            u_out = probe["probe_action"]
                        else:
                            receipt["reason"] = check.get("reason", "risk_exceeds_q_hat")
                            decision = "escalate_human"
                    else:
                        receipt["reason"] = check.get("reason", "risk_exceeds_q_hat")
                        decision = "escalate_human"
                else:
                    decision = None
            else:
                receipt["conformal"] = {"calibrated": False, "reason": "no_gate_installed"}
                decision = None

            # 3. Affordance tier
            if decision is None:
                affs = self.skills.find_affordances(scene_vec, top_k=3)
                receipt["affordances"] = affs
                top_aff = affs[0]["affordance"] if affs else 0.0
                if top_aff >= self.affordance_threshold:
                    decision = "local_reflex"
                    receipt["reason"] = "affordance_hit"
                else:
                    decision = "call_vla"
                    receipt["reason"] = "low_affordance"

        if self.deliberator is not None and decision == "call_vla":
            try:
                n_actions = self.deliberator.model.n_actions
                plan = self.deliberator.plan([[u] for u in range(n_actions)])
                receipt["efe_deliberation"] = {
                    "best_action": plan.get("best_action"),
                    "q_pi": plan.get("q_pi"),
                }
            except Exception as exc:
                receipt["efe_deliberation"] = {"error": str(exc)}

        self.decision_counts[decision] = self.decision_counts.get(decision, 0) + 1
        receipt.update(
            {
                "decision": decision,
                "action_out": [float(v) for v in u_out],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            }
        )
        return receipt

    def clamp_action_chunk(
        self,
        state: Sequence[float],
        actions: Sequence[Sequence[float]],
        dt: float = 0.05,
    ) -> Dict[str, Any]:
        """Run a VLA action chunk through the CBF filter with per-step receipts."""
        if self.safety is None:
            return {"status": "no_filter_installed", "actions_filtered": [list(a) for a in actions], "all_verified_safe": False}
        out = self.safety.filter_trajectory(np.asarray(state, dtype=np.float64), actions, dt=dt)
        out["status"] = "chunk_clamped" if out["all_verified_safe"] else "chunk_unsafe_steps_present"
        return out

    def smooth_action_chunk(
        self,
        state: Sequence[float],
        actions: Sequence[Sequence[float]],
        dt: float = 0.05,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Smooth and safety-filter an action chunk via ActionChunkSmoother with clamp fallback."""
        try:
            from .action_chunk_smoother import ActionChunkSmoother
        except ImportError:
            ActionChunkSmoother = None  # type: ignore[assignment]

        if ActionChunkSmoother is not None:
            try:
                init_sig = inspect.signature(ActionChunkSmoother.__init__)
                init_params = init_sig.parameters
                accepts_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values()
                )
                init_kwargs: Dict[str, Any] = {}
                if "safety_filter" in init_params or accepts_var_kw:
                    init_kwargs["safety_filter"] = self.safety
                for k, v in kwargs.items():
                    if k in init_params or accepts_var_kw:
                        init_kwargs[k] = v
                smoother = ActionChunkSmoother(**init_kwargs)

                for method_name in ("smooth", "smooth_chunk", "filter_and_smooth"):
                    method = getattr(smoother, method_name, None)
                    if callable(method):
                        m_sig = inspect.signature(method)
                        m_params = m_sig.parameters
                        m_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in m_params.values()
                        )
                        call_kwargs: Dict[str, Any] = {}
                        if "dt" in m_params or m_var_kw:
                            call_kwargs["dt"] = dt
                        for k, v in kwargs.items():
                            if (k in m_params or m_var_kw) and k not in init_kwargs:
                                call_kwargs[k] = v
                        return method(state, actions, **call_kwargs)
            except (ImportError, OSError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
                log.debug("Optional chunk smoother fallback to clamp_action_chunk: %s", exc)

        out = self.clamp_action_chunk(state, actions, dt=dt)
        out.setdefault("fallback", "clamp_action_chunk")
        return out

    def certify_action_chunk_prefix(
        self,
        x0: Sequence[float],
        action_chunk: Sequence[Sequence[float]],
        *,
        dt: float = 0.05,
        uncertainty_growth: float = 0.0,
        backup_controller: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Certify the longest safe prefix of a VLA action chunk under uncertainty growth."""
        if self.safety is None:
            return {
                "safe_prefix": [],
                "certified_steps": 0,
                "total_steps": len(action_chunk),
                "truncated": len(action_chunk) > 0,
                "fallback_engaged": False,
                "fallback_action": None,
                "receipts": [],
                "reason": "no_filter_installed",
            }
        dt_val = float(dt)
        growth = max(0.0, float(uncertainty_growth)) if math.isfinite(float(uncertainty_growth)) else 0.0
        if not (math.isfinite(dt_val) and dt_val > 0.0):
            raise ValueError("dt must be positive and finite")
        x_curr = np.asarray(x0, dtype=np.float64).flatten()
        base_margin = float(getattr(self.safety, "conformal_margin", 0.0))
        safe_prefix: List[List[float]] = []
        receipts: List[Dict[str, Any]] = []
        fallback_engaged = False
        fallback_action: Optional[List[float]] = None
        truncated = False

        dyn = getattr(self.safety, "dynamics", None)
        barriers = list(getattr(self.safety, "barriers", ()))

        for k, raw_act in enumerate(action_chunk):
            u_nom = np.asarray(raw_act, dtype=np.float64).flatten()
            if not (np.all(np.isfinite(x_curr)) and np.all(np.isfinite(u_nom))):
                truncated = True
                receipts.append({"step": k, "verified_safe": False, "status": "nonfinite_state_or_action"})
                break
            eff_margin = base_margin + k * growth
            step_filter = StateCBFSafetyFilter(
                dyn,
                barriers,
                getattr(self.safety, "u_min", None),
                getattr(self.safety, "u_max", None),
                conformal_margin=eff_margin,
                max_iters=int(getattr(self.safety, "max_iters", 200)),
                tol=float(getattr(self.safety, "tol", 1e-8)),
            )
            res = step_filter.filter(x_curr, u_nom)
            step_ok = bool(res.get("verified_safe"))
            receipts.append({
                "step": k,
                "verified_safe": step_ok,
                "status": str(res.get("status", "")),
                "conformal_margin": eff_margin,
                "min_barrier_slack": res.get("min_barrier_slack"),
            })
            if not step_ok:
                truncated = True
                if backup_controller is not None and hasattr(backup_controller, "compute_safe_action"):
                    try:
                        bk = np.asarray(backup_controller.compute_safe_action(x_curr), dtype=np.float64).flatten()
                        if np.all(np.isfinite(bk)):
                            fallback_engaged = True
                            fallback_action = [float(v) for v in bk]
                    except Exception:
                        fallback_engaged = False
                break
            u_safe = np.asarray(res["u_filtered"], dtype=np.float64).flatten()
            safe_prefix.append([float(v) for v in u_safe])
            if dyn is not None:
                xdot = np.asarray(dyn.f(x_curr), dtype=np.float64).flatten() + np.asarray(
                    dyn.g(x_curr), dtype=np.float64
                ) @ u_safe
                x_curr = x_curr + dt_val * xdot

        return {
            "safe_prefix": safe_prefix,
            "certified_steps": len(safe_prefix),
            "total_steps": len(action_chunk),
            "truncated": truncated,
            "fallback_engaged": fallback_engaged,
            "fallback_action": fallback_action,
            "receipts": receipts,
        }

    def verify_action_chunk(
        self,
        x0: Sequence[float],
        action_chunk: Sequence[Sequence[float]],
        *,
        dt: float = 0.02,
        inference_latency_s: float = 0.0,
        prev_action: Optional[Sequence[float]] = None,
        chunk_variance: Optional[Sequence[float]] = None,
        dynamics: Optional[Any] = None,
        backup_controller: Optional[Any] = None,
        verifier: Optional[ActionChunkVerifier] = None,
    ) -> Dict[str, Any]:
        """Verify, latency-compensate, smooth, and CBF-project an incoming VLA action chunk."""
        chk = verifier or ActionChunkVerifier()
        eff_dyn = dynamics if dynamics is not None else getattr(self.safety, "dynamics", None)
        return chk.verify_chunk(
            x0,
            action_chunk,
            dt=dt,
            inference_latency_s=inference_latency_s,
            prev_action=prev_action,
            chunk_variance=chunk_variance,
            dynamics=eff_dyn,
            safety_filter=self.safety,
            backup_controller=backup_controller,
        )


class ActionChunkVerifier:
    """Latency-compensated, continuity-checked, variance-scaled verifier for chunked VLAs."""

    def __init__(
        self,
        *,
        max_step_delta: float = 0.5,
        max_accel_delta: float = 1.0,
        crossfade_steps: int = 4,
        variance_scale_threshold: float = 0.25,
        max_variance_abort: float = 1.0,
    ) -> None:
        if not (math.isfinite(max_step_delta) and max_step_delta > 0.0):
            raise ValueError("max_step_delta must be finite and positive")
        if not (math.isfinite(max_accel_delta) and max_accel_delta > 0.0):
            raise ValueError("max_accel_delta must be finite and positive")
        if int(crossfade_steps) < 0:
            raise ValueError("crossfade_steps must be >= 0")
        if not (math.isfinite(variance_scale_threshold) and variance_scale_threshold >= 0.0):
            raise ValueError("variance_scale_threshold must be finite and non-negative")
        if not (math.isfinite(max_variance_abort) and max_variance_abort >= variance_scale_threshold):
            raise ValueError("max_variance_abort must be >= variance_scale_threshold")
        self.max_step_delta = float(max_step_delta)
        self.max_accel_delta = float(max_accel_delta)
        self.crossfade_steps = int(crossfade_steps)
        self.variance_scale_threshold = float(variance_scale_threshold)
        self.max_variance_abort = float(max_variance_abort)

    def verify_chunk(
        self,
        x0: Sequence[float],
        action_chunk: Sequence[Sequence[float]],
        *,
        dt: float = 0.02,
        inference_latency_s: float = 0.0,
        prev_action: Optional[Sequence[float]] = None,
        chunk_variance: Optional[Sequence[float]] = None,
        dynamics: Optional[Any] = None,
        safety_filter: Optional[Any] = None,
        backup_controller: Optional[Any] = None,
    ) -> Dict[str, Any]:
        dt_val = float(dt)
        lat_val = float(inference_latency_s)
        if not (math.isfinite(dt_val) and dt_val > 0.0 and math.isfinite(lat_val) and lat_val >= 0.0):
            raise ValueError("dt must be positive and inference_latency_s non-negative")

        x_init = np.asarray(x0, dtype=np.float64).flatten()
        if x_init.size == 0 or not np.all(np.isfinite(x_init)):
            return {
                "verified_safe": False,
                "aborted": True,
                "reason": "nonfinite_state",
                "compensated_x0": [],
                "speed_scale": 0.0,
                "clamped_steps": 0,
                "crossfade_applied": False,
                "verified_chunk": [],
                "fallback_engaged": False,
                "fallback_action": None,
            }

        raw_chunk = [np.asarray(step, dtype=np.float64).flatten() for step in action_chunk]
        if not raw_chunk or any(s.size == 0 or s.shape != raw_chunk[0].shape or not np.all(np.isfinite(s)) for s in raw_chunk):
            return {
                "verified_safe": False,
                "aborted": True,
                "reason": "invalid_or_nonfinite_action_chunk",
                "compensated_x0": [float(v) for v in x_init],
                "speed_scale": 0.0,
                "clamped_steps": 0,
                "crossfade_applied": False,
                "verified_chunk": [],
                "fallback_engaged": False,
                "fallback_action": None,
            }

        dim = raw_chunk[0].shape[0]
        if prev_action is not None:
            u_prev = np.asarray(prev_action, dtype=np.float64).flatten()
            if u_prev.shape != (dim,) or not np.all(np.isfinite(u_prev)):
                return {
                    "verified_safe": False,
                    "aborted": True,
                    "reason": "invalid_prev_action",
                    "compensated_x0": [float(v) for v in x_init],
                    "speed_scale": 0.0,
                    "clamped_steps": 0,
                    "crossfade_applied": False,
                    "verified_chunk": [],
                    "fallback_engaged": False,
                    "fallback_action": None,
                }
        else:
            u_prev = np.zeros(dim, dtype=np.float64)

        # 1. Latency compensation: forward-integrate state over VLA inference delay.
        x_exec = x_init.copy()
        if lat_val > 0.0 and dynamics is not None:
            n_sub = max(1, int(math.ceil(lat_val / dt_val)))
            sub_dt = lat_val / float(n_sub)
            for _ in range(n_sub):
                xdot = np.asarray(dynamics.f(x_exec), dtype=np.float64).flatten() + np.asarray(
                    dynamics.g(x_exec), dtype=np.float64
                ) @ u_prev
                x_exec = x_exec + sub_dt * xdot
            if not np.all(np.isfinite(x_exec)):
                return {
                    "verified_safe": False,
                    "aborted": True,
                    "reason": "latency_compensation_nonfinite",
                    "compensated_x0": [],
                    "speed_scale": 0.0,
                    "clamped_steps": 0,
                    "crossfade_applied": False,
                    "verified_chunk": [],
                    "fallback_engaged": False,
                    "fallback_action": None,
                }

        # 2. Uncertainty-aware speed scaling / OOD variance abort.
        speed_scale = 1.0
        if chunk_variance is not None:
            var_arr = np.asarray(chunk_variance, dtype=np.float64).flatten()
            if var_arr.size == 0 or not np.all(np.isfinite(var_arr)) or np.any(var_arr < 0.0):
                return {
                    "verified_safe": False,
                    "aborted": True,
                    "reason": "nonfinite_chunk_variance",
                    "compensated_x0": [float(v) for v in x_exec],
                    "speed_scale": 0.0,
                    "clamped_steps": 0,
                    "crossfade_applied": False,
                    "verified_chunk": [],
                    "fallback_engaged": False,
                    "fallback_action": None,
                }
            max_var = float(np.max(var_arr))
            if max_var > self.max_variance_abort:
                fb_act = None
                fb_ok = False
                if backup_controller is not None and hasattr(backup_controller, "compute_safe_action"):
                    try:
                        bk = np.asarray(backup_controller.compute_safe_action(x_exec), dtype=np.float64).flatten()
                        if np.all(np.isfinite(bk)):
                            fb_act = [float(v) for v in bk]
                            fb_ok = True
                    except Exception:
                        fb_ok = False
                return {
                    "verified_safe": False,
                    "aborted": True,
                    "reason": "vla_variance_abort",
                    "compensated_x0": [float(v) for v in x_exec],
                    "speed_scale": 0.0,
                    "clamped_steps": 0,
                    "crossfade_applied": False,
                    "verified_chunk": [],
                    "fallback_engaged": fb_ok,
                    "fallback_action": fb_act,
                }
            if max_var > self.variance_scale_threshold and self.max_variance_abort > self.variance_scale_threshold:
                ratio = (max_var - self.variance_scale_threshold) / (
                    self.max_variance_abort - self.variance_scale_threshold
                )
                speed_scale = max(0.25, min(1.0, 1.0 - 0.75 * ratio))

        anchor = u_prev if prev_action is not None else np.zeros(dim, dtype=np.float64)
        scaled_chunk = [anchor + speed_scale * (u_k - anchor) for u_k in raw_chunk]

        # 3. Chunk-boundary raised-cosine crossfade.
        crossfade_applied = False
        if prev_action is not None and self.crossfade_steps > 0:
            n_blend = min(self.crossfade_steps, len(scaled_chunk))
            for k in range(n_blend):
                w = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / float(n_blend + 1)))
                scaled_chunk[k] = (1.0 - w) * u_prev + w * scaled_chunk[k]
            crossfade_applied = n_blend > 0

        # 4. Kinematic continuity: velocity (first-diff) and accel/jerk (second-diff) clamping.
        clamped_steps = 0
        cont_chunk: List[np.ndarray] = []
        prev_u = u_prev if prev_action is not None else scaled_chunk[0]
        prev_du = np.zeros(dim, dtype=np.float64)
        for k, u_k in enumerate(scaled_chunk):
            if k == 0 and prev_action is None:
                cont_chunk.append(u_k.copy())
                prev_u = u_k
                continue
            du = u_k - prev_u
            du_norm = float(np.linalg.norm(du))
            clamped = False
            if du_norm > self.max_step_delta:
                du = du * (self.max_step_delta / du_norm)
                clamped = True
            if k > 0 or prev_action is not None:
                ddu = du - prev_du
                ddu_norm = float(np.linalg.norm(ddu))
                if ddu_norm > self.max_accel_delta:
                    du = prev_du + ddu * (self.max_accel_delta / ddu_norm)
                    clamped = True
            u_next = prev_u + du
            if clamped:
                clamped_steps += 1
            cont_chunk.append(u_next)
            prev_du = u_next - prev_u
            prev_u = u_next

        # 5. Optional per-step CBF safety projection over latency-compensated trajectory.
        verified_chunk: List[List[float]] = []
        x_curr = x_exec.copy()
        dyn = dynamics if dynamics is not None else getattr(safety_filter, "dynamics", None)
        if safety_filter is not None:
            for u_k in cont_chunk:
                res = safety_filter.filter(x_curr, u_k)
                if not res.get("verified_safe"):
                    fb_act = None
                    fb_ok = False
                    if backup_controller is not None and hasattr(backup_controller, "compute_safe_action"):
                        try:
                            bk = np.asarray(backup_controller.compute_safe_action(x_curr), dtype=np.float64).flatten()
                            if np.all(np.isfinite(bk)):
                                fb_act = [float(v) for v in bk]
                                fb_ok = True
                        except Exception:
                            fb_ok = False
                    return {
                        "verified_safe": False,
                        "aborted": True,
                        "reason": str(res.get("status") or "cbf_chunk_infeasible"),
                        "compensated_x0": [float(v) for v in x_exec],
                        "speed_scale": speed_scale,
                        "clamped_steps": clamped_steps,
                        "crossfade_applied": crossfade_applied,
                        "verified_chunk": verified_chunk,
                        "fallback_engaged": fb_ok,
                        "fallback_action": fb_act,
                    }
                u_safe = np.asarray(res["u_filtered"], dtype=np.float64).flatten()
                verified_chunk.append([float(v) for v in u_safe])
                if dyn is not None:
                    xdot = np.asarray(dyn.f(x_curr), dtype=np.float64).flatten() + np.asarray(
                        dyn.g(x_curr), dtype=np.float64
                    ) @ u_safe
                    x_curr = x_curr + dt_val * xdot
        else:
            verified_chunk = [[float(v) for v in u_k] for u_k in cont_chunk]

        return {
            "verified_safe": True,
            "aborted": False,
            "reason": "verified",
            "compensated_x0": [float(v) for v in x_exec],
            "speed_scale": speed_scale,
            "clamped_steps": clamped_steps,
            "crossfade_applied": crossfade_applied,
            "verified_chunk": verified_chunk,
            "fallback_engaged": False,
            "fallback_action": None,
        }


def lse_barrier_gradient(
    x: Sequence[float],
    u: Sequence[float],
    dynamics: Any,
    barriers: Sequence[Any],
    *,
    beta: float = 8.0,
) -> Tuple[float, np.ndarray]:
    """Compute smooth Log-Sum-Exponential aggregate barrier value and control gradient w.r.t. ``u``."""
    beta_val = float(beta)
    if not (math.isfinite(beta_val) and beta_val > 0.0):
        raise ValueError("beta must be finite and positive")
    x_arr = np.asarray(x, dtype=np.float64).flatten()
    u_arr = np.asarray(u, dtype=np.float64).flatten()
    if not barriers:
        return 0.0, np.zeros_like(u_arr)

    fx = np.asarray(dynamics.f(x_arr), dtype=np.float64).flatten()
    gx = np.asarray(dynamics.g(x_arr), dtype=np.float64)
    vals: List[float] = []
    grads_u: List[np.ndarray] = []
    for b in barriers:
        grad_x = np.asarray(b.grad_h(x_arr), dtype=np.float64).flatten()
        lf_h = float(np.dot(grad_x, fx))
        lg_h = grad_x @ gx
        cbf_val = lf_h + float(np.dot(lg_h, u_arr)) + float(getattr(b, "alpha", 0.5)) * float(b.h(x_arr))
        vals.append(cbf_val)
        grads_u.append(lg_h)

    scaled = np.asarray([-beta_val * v for v in vals], dtype=np.float64)
    m = float(np.max(scaled))
    exps = np.exp(scaled - m)
    sum_exp = float(np.sum(exps))
    lse_agg = -(m + math.log(max(sum_exp, 1e-300))) / beta_val
    weights = exps / max(sum_exp, 1e-300)
    grad_u = np.zeros_like(u_arr, dtype=np.float64)
    for w, gu in zip(weights, grads_u):
        grad_u = grad_u + float(w) * np.asarray(gu, dtype=np.float64).flatten()
    return float(lse_agg), grad_u
