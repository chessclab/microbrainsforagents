"""Core vs. Lab Package Boundary Manifest & Isolation Verifier (stdlib-only).

Separates the zero-NumPy production security core (`aetheris-core` surface)
from experimental neuromorphic / robotics / tensor lab modules (`aetheris-lab`)
so security engineers can audit the minimal production surface cleanly.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Tuple

CORE_SECURITY_MODULES: Tuple[str, ...] = (
    "__init__",
    "hook",
    "hook_daemon",
    "audit",
    "doctor",
    "verify",
    "mcp_proxy",
    "pr_gate",
    "cli",
    "hosts/installers",
    "manus_auth",
    "install_antigravity",
    "install_dsh",
    "install_openclaw",
    "install_openhands",
    "install_zcode",
    "openhands_analyzer",
    "ouroboros_gate",
    "prime_gate",
    "hosts/__init__",
    "hosts/base",
    "hosts/cline",
    "hosts/grok",
    "hosts/devin",
    "hosts/hermes_config",
    "hosts/mcode",
    "hosts/ouroboros",
    "hosts/prime",
    "hosts/registry",
    "hosts/specs",
    "core/__init__",
    "core/ast_cache",
    "core/ast_inspector",
    "core/atomic",
    "core/audit_ui",
    "core/benchmark_harness",
    "core/capability_tokens",
    "core/context_hygiene",
    "core/deferred_exec_guard",
    "core/directive_vault",
    "core/domain_envelopes",
    "core/domain_gateway",
    "core/economics_ledger",
    "core/envelope_parser",
    "core/fleet_bundle",
    "core/hil_robotics_bench",
    "core/hypervisor",
    "core/ifc_journal",
    "core/kernel_enforcer",
    "core/layered_decision_engine",
    "core/lde_code_analyzer",
    "core/lde_policy_paths",
    "core/lde_shell_analyzer",
    "core/l0_policy",
    "core/lifecycle_engine",
    "core/mcp_security",
    "core/mcp_tiers",
    "core/meta_compute_router",
    "core/meta_proxy",
    "core/microkernel_client",
    "core/multilang_ast",
    "core/os_sandbox",
    "core/otel_exporter",
    "core/output_compressor",
    "core/packaging_manifest",
    "core/policy_as_code",
    "core/policy_governance",
    "core/policy_ir",
    "core/policy_paths",
    "core/repair_hints",
    "core/replay_bench",
    "core/repo_context",
    "core/resource_governor",
    "core/runtime_paths",
    "core/rust_shim",
    "core/secret_broker",
    "core/secrets",
    "core/session_rollup",
    "core/shell_inspector",
    "core/state_freshness",
    "core/tier_ladder",
    "core/trace_replay",
    "core/trajectory_engine",
    "core/workspace_fs",
    "core/workspace_tx",
    "core/workspace_vfs",
    "core/capability_enforcer",
    "core/hook_checkpoints",
    "hosts/isaac_adapter",
    "hosts/isaac_groot_mimic",
    "hosts/ros2_adapter",
    "hosts/ros2_lifecycle_node",
    "core/embodied_ast",
    "core/embodied_hhh_bench",
    "core/embodied_hhh_guard",
    "core/embodied_threat_guard",
    "core/flight_recorder",
    "core/robotics_intelligence_layer",
    "core/shm_sensorimotor_bus",
    "core/robotics_policy_synthesizer",
    "core/syscall_ring_shm",
    "core/minios_runtime",
    "core/domain_envelopes_extended",
    "core/universal_runtime",
    "core/cross_domain_federation",
    "core/domain_cartridges",
    "core/robotics_iso15066_and_horizon",
    "core/minios_supervisor",
    "core/security_hardening",
    "core/ed25519_and_uri_guard",
    "core/embodied_bundle_verifier",
    "core/actuator_bus_power_cbf",
    "core/mode_crossfade_supervisor",
    "core/safety_arbiter",
    "core/stop_latency_certificate",
    "core/supply_chain",
    "core/canopen_transport",
    "core/ethercat_transport",
    "core/compliance_evidence",
    "core/domain_conformance",
    "core/external_benchmark_adapters",
    "hosts/ros2_security",
    "hosts/zenoh_bridge",
    "hosts/rmf_fleet_adapter",
    "hosts/fleet_coordinator",
    "hosts/node_attestation",
    "core/conformal_safety",
    "core/fieldbus_transport",
    "core/component_contract",
    "core/safety_protocols",
    "core/evidence_dashboard",
    "core/agent_identity",
    "core/durable_execution",
    "core/assurance_case",
    "core/decision_golden",
    "core/ebpf_policy_compiler",
    "core/isolation_provider",
    "core/policy_ir_schema",
    "core/cognitive_task_graph",
    "core/cisa",
    "core/epistemic_lifecycle",
    "core/context_provenance",
    "core/dual_channel_planner",
    "core/flight_data_pack",
    "core/script_analyzer",
    "core/project_scanner",
)

LAB_RESEARCH_MODULES: Tuple[str, ...] = (
    "experience",
    "text_lab",
    "r30",
    "r30_shadow",
    "r31",
    "r31_stats",
    "r32_bench",
    "r33",
    "r34",
    "fleet_cli",
    "model_registry",
    "sdk",
    "core/active_inference",
    "core/analytical_micro_transformer",
    "core/autotelic_void_explorer",
    "core/bitnet_ternary_engine",
    "core/brain_cellular_fission",
    "core/brain_merger",
    "core/brain_moe_orchestrator",
    "core/brain_nursery",
    "core/brain_plasticity_updater",
    "core/brain_speculative_drafter",
    "core/cascade_ensemble",
    "core/causal_world_model",
    "core/cbf_spectral_barrier",
    "core/continual_learning_pipeline",
    "core/counterfactual_reasoner",
    "core/counterfactual_simulation_pipeline",
    "core/critical_ensemble_abstention",
    "core/dendritic_tree_microbrain",
    "core/evolution_surrogate_prefilter",
    "core/hardware_router",
    "core/hierarchical_moe_cortex",
    "core/hyperdimensional_vsa_engine",
    "core/intent_persistence_tracker",
    "core/kolmogorov_arnold_microbrain",
    "core/linear_state_space_microbrain",
    "core/liquid_state_reservoir",
    "core/metacognitive_calibrator",
    "core/microbrain_hypernetwork",
    "core/mixture_of_depths_router",
    "core/mone_fast_weight_memory",
    "core/morphogenetic_synaptogenesis",
    "core/nir_export",
    "core/online_hebbian_adaptor",
    "core/opencl_microbrain_accelerator",
    "core/plasticity_cycle",
    "core/predictive_coding_engine",
    "core/pymdp_efe",
    "core/sensorimotor_loop",
    "core/skill_lifecycle_manager",
    "core/state_cbf_filter",
    "core/ternary_edge_runtime",
    "core/tool_routing_moe",
    "core/topological_persistence_merger",
    "core/vla_gating",
    "core/whole_body_barriers",
    "core/whole_body_safety_pipeline",
    "core/urdf_spatial_kinematics",
    "core/action_chunk_smoother",
    "core/adaptive_conformal_robotics",
    "core/semantic_cbf_compiler",
    "core/hybrid_contact_passivity",
    "core/robust_adaptive_cbf",
    "core/swarm_cbf_coordinator",
    "core/proprioceptive_ssm_monitor",
    "core/legged_centroidal_cbf",
    "core/differentiable_clf_cbf",
    "core/kan_neural_cbf_verifier",
    "core/esdf_corridor_cbf",
    "core/bimanual_grasp_cbf",
    "core/se3_belief_occlusion_cbf",
    "core/robotics_benchmark_harness",
    "core/unitree_safety_bridge",
    "core/loco_manipulation_foothold_cbf",
    "core/dexterous_hand_cbf",
    "core/hierarchical_task_cbf_ik",
    "core/cvar_multimodal_cbf",
    "core/online_inertial_sysid",
    "core/vsa_algebraic_attention",
    "core/weight_space_memory_synthesis",
    "core/weight_space_vsa",
    "core/wsp_neural_surgeon",
    "core/zero_shot_tool_chainer",
    "core/recurrent_carry_and_delay",
    "core/compliant_yield_and_momentum",
    "core/mpc_cbf",
    "core/reachability_critic",
    "core/neural_cbf_verification",
    "core/gp_residual_dynamics",
    "core/predictive_ril",
    "core/runtime_assurance",
    "core/shielded_rl",
    "core/robotics_runtime_factory",
    "core/rt_pipeline",
    "core/cbf_composer",
)

# Optional server/MCP/experimental/tools modules tracked explicitly so every
# non-test module in the package is accounted for (zero unclassified drift).
EXPERIMENTAL_AND_TOOLS_MODULES: Tuple[str, ...] = (
    "mcp_server",
    "core/microbrain_server",
    "core/microbrain_telemetry",
    "core/semantic_guard",
    "evolution/__init__",
    "evolution/dsh_microbrain_client",
    "evolution/wsp_ab_probe",
    "evolution/wsp_engine",
    "evolution/wsp_epistemic_oracle",
    "evolution/wsp_lenses",
    "evolution/wsp_merger",
    "evolution/wsp_sae",
    "evolution/wsp_sandbox_tracer",
    "evolution/wsp_substrate",
    "experimental/__init__",
    "experimental/astrocyte_homeostatic_field",
    "experimental/auto_dreamer_consolidator",
    "experimental/comem_collective_distiller",
    "experimental/concentric_spiral_dag",
    "experimental/counterfactual_dream_engine",
    "experimental/hebbian_plasticity_consolidator",
    "experimental/hydro_cortex_fluid",
    "experimental/nca_weight_regenerator",
    "experimental/neural_decompiler",
    "experimental/neuro_hormonal_homeostasis",
    "experimental/sleep_dreaming_engine",
    "experimental/sleep_wake_orchestrator",
    "experimental/spectral_graph_analyzer",
    "experimental/synaptic_metaplasticity_engine",
    "experimental/voc_meta_scheduler",
    "experimental/wsp_hebbian",
    "experimental/wsp_liquid_router",
    "experimental/wsp_sleep_consolidation",
    "tools/__init__",
    "tools/conformal_collector",
    "tools/microbrain",
    "tools/microbrain_lab",
    "tools/neuro_brain_incubator",
    "tools/neuro_route",
    "tools/wsp_tensor_surgeon",
)

# Minimal auditable Trusted Computing Base (pre-flight critical path only).
MINIMAL_TCB_MODULES: Tuple[str, ...] = (
    "hook",
    "core/l0_policy",
    "core/layered_decision_engine",
    "core/shell_inspector",
    "core/ast_inspector",
    "core/deferred_exec_guard",
    "core/secrets",
    "core/state_freshness",
    "core/embodied_ast",
    "core/flight_recorder",
    "core/rust_shim",
    "core/unitree_safety_bridge",
)

# Explicit consolidation targets for overlapping modules so the repo prunes
# duplicate functionality rather than accruing unbounded experimental sprawl.
CONSOLIDATION_OVERLAP_MAP: Dict[str, str] = {
    "core/counterfactual_reasoner": "core/causal_world_model",
    "core/counterfactual_simulation_pipeline": "core/causal_world_model",
    "core/state_cbf_filter": "core/whole_body_barriers",
    "core/cbf_spectral_barrier": "core/whole_body_barriers",
    "core/brain_moe_orchestrator": "core/tool_routing_moe",
    "core/hierarchical_moe_cortex": "core/tool_routing_moe",
}


def verify_core_isolation(pkg_root: Path | None = None, *, strict: bool = False) -> Dict[str, Any]:
    """Verify every `CORE_SECURITY_MODULES` file exists and has zero NumPy imports.

    When ``strict=True``, also fail if any non-test ``.py`` module in the
    package is not classified in ``CORE_SECURITY_MODULES``,
    ``LAB_RESEARCH_MODULES``, or ``EXPERIMENTAL_AND_TOOLS_MODULES``.
    """
    root = Path(pkg_root) if pkg_root is not None else Path(__file__).resolve().parents[1]
    missing: List[str] = []
    numpy_violations: List[str] = []

    for mod in CORE_SECURITY_MODULES:
        fpath = root / f"{mod}.py"
        if not fpath.is_file():
            missing.append(mod)
            continue
        try:
            tree = ast.parse(fpath.read_text(encoding="utf-8", errors="ignore"), filename=str(fpath))
        except SyntaxError as exc:
            numpy_violations.append(f"{mod}:SyntaxError:{exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0].lower() == "numpy":
                        numpy_violations.append(mod)
                        break
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0].lower() == "numpy":
                    numpy_violations.append(mod)
                    break

    known = set(CORE_SECURITY_MODULES) | set(LAB_RESEARCH_MODULES) | set(EXPERIMENTAL_AND_TOOLS_MODULES)
    all_py = {
        p.relative_to(root).with_suffix("").as_posix()
        for p in root.rglob("*.py")
        if "tests" not in p.parts and "__pycache__" not in p.parts
    }
    unclassified = sorted(all_py - known)

    total_modules = len(CORE_SECURITY_MODULES) + len(LAB_RESEARCH_MODULES) + len(EXPERIMENTAL_AND_TOOLS_MODULES)
    ok = (len(missing) == 0 and len(numpy_violations) == 0 and (not strict or len(unclassified) == 0))
    return {
        "ok": ok,
        "package_root": str(root),
        "core_count": len(CORE_SECURITY_MODULES),
        "lab_count": len(LAB_RESEARCH_MODULES),
        "experimental_tools_count": len(EXPERIMENTAL_AND_TOOLS_MODULES),
        "minimal_tcb_count": len(MINIMAL_TCB_MODULES),
        "tcb_ratio": round(len(MINIMAL_TCB_MODULES) / max(1, total_modules), 4),
        "consolidation_candidates": dict(CONSOLIDATION_OVERLAP_MAP),
        "missing_modules": sorted(set(missing)),
        "numpy_violations": sorted(set(numpy_violations)),
        "unclassified_modules": unclassified,
    }
