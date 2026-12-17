# MicroBrains

## An Adaptive Cognitive-Control, Security, and Efficiency Layer for Autonomous AI Agents & Embodied Controllers

**Technical White Paper — Version 1.3 (`v0.9.5`, Beta)**

**Author:** Dr. Dmitry Tikov  
**Date:** December 6, 2026  
**Project:** Aetheris Microbrains (`aetheris-microbrains`)  
**Repository:** <https://github.com/drtikov/microbrainsforagents>  
**License:** Apache-2.0  
**Status:** Research & defense-in-depth engineering release (`v0.9.5`, PyPI `Development Status :: 4 - Beta`) with zero-dep stdlib core (`146` modules, `124` isolated lab modules), closed-loop `AgentHypervisor`, SSE-streaming `MetaRoutingProxy` (`M1–M6`), embodied offline policy bundle verification & explicit recurrent `carry` contracts (`M1–M3`), 35 cross-domain policy envelopes (`D1–D8+`), native + `wasm32` Rust kernel (`aetheris-gate`, `aetheris-kernel`, `aetheris-rt-supervisor`), `#![no_std]` security + real-time TCB (`aetheris-rt-core`), C++ `ros2_control` scaffolds (`R1–R21`), security hardening (`SEC-1–SEC-8` including RFC 8032 Ed25519, DNS-pinned content-addressed assets, `sealed_taints` Macaroons, and differential fuzzing), and Universal Mini-OS governance (`Mini-OS 1–25`). Python/Rust/WASM CI suites pass on synthetic/unit workloads; `9` discrete `cargo-kani` harnesses run in CI while `4` remaining harnesses remain `not_run_kani_absent`, and third-party cryptographic review (ChaCha20-Poly1305 & Ed25519), physical hardware braking validation, and multi-task live LLM SWE-bench trials remain open.

> **Aetheris Constitutional Principle:** *Intelligence may be probabilistic. Execution authority must be explicit. Operational constraints must be enforceable independently of intelligence.*

---

## Abstract

The rapid adoption of autonomous AI coding agents and embodied Vision-Language-Action (VLA) systems has revealed a structural systems bottleneck: increasing foundation-model capability does not automatically yield reliable, secure, or cost-efficient execution. In practice, autonomous agents expend substantial compute on repeated context ingestion, full tool-catalog serialization, failed shell/edit iterations, syntax errors, and multi-turn error-recovery loops, while running with broad local filesystem and credential permissions.

**Aetheris Microbrains** provides an external, model-independent cognitive-control, safety-gating, and cache-aware tool-routing plane positioned between an autonomous agent (or robot controller) and its host execution environment. Rather than replacing or fine-tuning the underlying foundation model, Microbrains operates via sub-millisecond deterministic inspection—backed by a **zero-dependency 146-module pure-stdlib Python security core**, a **native + `wasm32` Rust kernel (`aetheris-gate`)**, an out-of-process **WAL-persisted microkernel daemon (`aetheris-kernel`)**, and a **zero-dependency `#![no_std]` Trusted Computing Base (`aetheris-rt-core`)**—paired with the closed-loop `AgentHypervisor` (Macaroon capability attenuation with `sealed_taints`, seccomp/Landlock/Job OS sandbox compilation, session resource quotas, speculative workspace rollback, trajectory circuit-breaking, Dynamic IFC taint lattice, 35 cross-domain polytope/cartridge envelopes, embodied bundle/crossfade/power-CBF supervisors, and SSE-streaming `MetaRoutingProxy`), AST diff caching, deterministic repair hints, and optional CPU-only Mixture-of-Experts (MoE) tool narrowing with split-conformal abstention.

This white paper explicitly separates **CI-tested software capabilities**, **synthetic/simulation benchmarks**, **preliminary single-run observations**, and **open verification/hardware boundaries**. In the deterministic Stage 1–4 A/B trace benchmark (`420` synthetic calls across 7 hosts: `claude`, `grok`, `cline`, `qwen`, `mcode`, `ouroboros`, `prime`), Microbrains achieves **100% hazard interception (`TPR = 1.0`)**, **0% false positives (`FPR = 0.0`)**, **1.18 ms p95 latency**, a **73.53% modeled token reduction**, and a **3.78× Engineering Efficiency ratio** ($E = \text{Verified tasks} / \text{Modeled cost}$). Separately, `LiveWorktreeABHarness` (`aetheris ab-bench`) automates isolated two-arm `git worktree` experiments with bootstrap 95% confidence intervals, `aetheris replay-bench` replays tool traces across any of the 35 configured safety domains, and `aetheris robo-hil-bench` exercises robotics safety filters in simulation across `unitree_g1`, `unitree_go2`, and `franka_emika_panda` (MuJoCo auto-detect + analytical fallback).

---

## 1. The Problem: Computational Inefficiency and Execution Risk in Autonomous Agents

Modern LLMs exhibit strong code generation and planning abilities, yet autonomous execution loops introduce compounding overhead and operational risk:

1. **Multi-Turn Failure Amplification:** A single syntax error, truncated diff, or malformed shell invocation forces execution failure, stack-trace ingestion, and 1–5 additional LLM recovery turns—re-sending the full conversation prefix each time.
2. **Tool-Catalog Context Bloat & Prefix-Cache Invalidation:** Exposing dozens or hundreds of MCP/tool schemas on every turn consumes thousands of input tokens. However, naively re-selecting top-$K$ tools per turn mutates the prompt prefix and **breaks provider prompt caching**, erasing most theoretical savings.
3. **Unchecked Machine, Credential & Multi-Agent Risk:** Agents running with local shell/file permissions can read `.env*` or `.ssh/` secrets, pipe credentials to external hosts, mutate agent hook/settings files to disable guardrails, ingest poisoned MCP tool schemas, or delegate overly broad permissions to spawned subagents.
4. **Latency & Token Cost of LLM-as-a-Judge:** Calling a secondary LLM to judge every tool call adds 500–2,500 ms latency and recursive token expenditure per step.
5. **Physical & High-Consequence Domain Hazard:** Naive LLM/VLA commands sent directly to battery/grid inverters, cloud SRE control planes, DeFi wallets, surgical/lab actuators, or legged robots can violate state/torque limits within milliseconds before any language model can react.

Crucially, these failures stem from the **surrounding execution architecture**, not merely from foundation-model weights. MicroBrains addresses five core architectural questions:

- Can deterministic local analysis (native Rust/WASM + stdlib Python) intercept syntax, supply-chain, and policy failures in ~1 ms before tools run?
- Can session-sticky tool routing preserve LLM prompt-cache prefixes while shrinking tool-schema bloat?
- Can one declarative `HostSpec` control plane govern 21 heterogeneous coding harnesses (`Claude Code`, `Codex CLI`, `Google Antigravity`, `OpenClaw`, `Qoder`, `Qwen Code`, `Hermes`, `Grok Build`, `Devin`, `Cline`, `MiniMax Code`, `Ouroboros`, `Prime Agent`, `ZCode`, `Kimi Code`, `OpenHands`, etc.) without altering foundation models?
- Can speculative edits be made **transactional** (automatic rollback on validation failure or secret leak) and subagent delegations **cryptographically attenuated**?
- Can the same deterministic core sandwich (`StateFreshnessContract` → Polytope/CBF Projection → Abstention → Hash-Chained Ledger) govern both coding agents, 35 high-consequence tool domains, and 1 kHz robotics software control loops?

---

## 2. System Architecture (`v0.9.5`)

MicroBrains sits transparently in the tool-execution critical path via native host hooks, a local warm daemon (`TCP`/`UDS`/`HTTP/1.1`), a native + `wasm32` Rust kernel (`aetheris-gate`, `aetheris-kernel`, `aetheris-rt-supervisor`), a `#![no_std]` real-time TCB (`aetheris-rt-core`), and a Streamable HTTP / stdio MCP server (`aetheris-mcp` / `aetheris-mcp-proxy`):

```text
                       USER PROMPT / TASK / VLA PLAN
                                │
                                ▼
          ┌────────────────────────────────────────┐
          │   HOST AGENT HARNESS (21 HostSpecs)    │
          │   Claude │ Codex │ Antigravity │ Qwen  │
          │   Grok   │ Cline │ Devin │ mcode │ ... │
          │   Ouroboros │ Prime │ ROS2 / Unitree   │
          └────────────────────┬───────────────────┘
                               │ PreToolUse / PostToolUse / before_tool_call
                               ▼
          ┌────────────────────────────────────────┐
          │   HOST ADAPTERS & LOW-LATENCY TRANSPORT│
          │   • rust/aetheris-gate (Native & WASM) │
          │     build.rs IR + Shell Unwrapper + DLP│
          │   • aetheris-kernel (JSON-RPC TCP/UDS) │
          │   • hosts/specs.py + hook_daemon.py    │
          └────────────────────┬───────────────────┘
                               │
                               ▼
    ┌────────────────────────────────────────────────────┐
    │   4-LAYER DECISION ENGINE (146 Stdlib Core Modules) │
    │                                                    │
    │  Layer 0 — Constitutional Policy & Asset Gate      │
    │  • DEFAULT_PROTECTED_PATTERNS & Policy IR (`L0`)   │
    │  • Policy-as-Code (Cedar / Rego) + Fleet Bundles   │
    │  • ResourceGovernor Quotas + MicrokernelClient     │
    │                                                    │
    │  Layer 1 — Structural AST, Shell, IFC, Domain & Tx │
    │  • Polyglot AST + SHA-256 LRU ASTDiffCache         │
    │  • Wrapper-aware shell tokenizer (Rust + Python)   │
    │  • Dynamic IFCTaintLattice + Subagent Macaroon IAM │
    │  • 35-Domain Envelope Gateway + WorkspaceTx/VFS    │
    │  • Robotics CBF-QP + #![no_std] aetheris-rt-core   │
    │                                                    │
    │  Layer 2 — Conformal Router & Tool Narrowing       │
    │  • Sticky SessionToolSurface (prefix-cache safe)   │
    │  • Optional .[router] NumPy MoE + MetaProxy SSE    │
    │                                                    │
    │  Layer 3 — Fail-Closed Escalation & Repair Hints   │
    │  • ask / force_ask / requireApproval               │
    │  • Deterministic repair_hint on deny/escalate      │
    │  • Clopper-Pearson threshold calibration           │
    └───────┬──────────────────────────┬─────────────────┘
            │ Allow / Sandbox Rewrite  │ Audit / Scrub
            ▼                          ▼
    ┌───────────────────┐    ┌───────────────────────────┐
    │ EXECUTION BOUNDARY│    │ OBSERVABILITY & GOVERNANCE│
    │ • OS Sandbox      │    │ • JSONL Decision Journal  │
    │   (Job / Landlock │    │ • Fleet Attestation       │
    │   seccomp / srt)  │    │ • Hierarchical OTLP       │
    │ • Secret Broker   │    │ • AuditUIServer+Directives│
    │ • Auto-Rollback   │    │ • replay-bench & MCAP v0  │
    │ • aetheris-rt-sup │    │ • Kani / no_std TCB Audit │
    └───────────────────┘    └───────────────────────────┘
```

---

## 3. Architectural Principles

### 3.1 Model Independence & Strict Core Isolation

MicroBrains enforces strict separation between deterministic security enforcement and optional numerical/research components (verified continuously via `aetheris verify-core --strict` -> `core_isolated=True`, `core_modules=146`, `lab_modules=124`, `unclassified=0`, `numpy_violations=[]`):

- **Security-critical core (Layers 0, 1, 3 - 146 modules):** Python standard library only. Pre-flight AST inspection, `ASTDiffCache`, shell tokenization, protected-path policies, Dynamic `IFCTaintLattice`, Macaroon capability tokens (`sealed_taints`), unified `DomainEnvelopeGateway` / `DomainRuntimeAdapter` (35 domains: 20 specialized envelopes covered by `pytest` + 15 declarative cartridges checked via `aetheris verify-domains` with `verification_scope="static_spec_only"`), `ResourceGovernor`, `MicrokernelClient`, `kernel_enforcer`, `TransactionalWorkspaceVFS`, `SharedSyscallRing`, `TwoPhaseTransactionCoordinator`, `CrossDomainFederationBus` (federated transactional orchestration with non-mutating `prepare()`, serializable Saga WAL recovery, and kernel-aligned commit ordering), signed `DisconnectedAutonomyLease` + `PersistentLeaseRegistry`, N-1 biconnected `TopologyBlastRadiusGuard`, `ResourceLockTable`, `HierarchicalRateLimiter`, `MerkleCheckpointStore`, `HealthEscalationSupervisor`, `IFCDomainActuationGuard`, `ReplayWindowGuard`, `ArgumentSmugglingDetector`, `MerkleAuditVerifier`, `ed25519_and_uri_guard` (RFC 8032 Ed25519 + DNS-pinned asset URIs), `embodied_bundle_verifier` (offline ONNX I/O + action equivalence gate), `actuator_bus_power_cbf`, `mode_crossfade_supervisor` (raised-cosine mode crossfading with mandatory slot-0 damping anchor), ISO/TS 15066 & VLA tube/passivity verifiers (`robotics_iso15066_and_horizon.py`), `IsaacActionSafetyFilter` (`hosts/isaac_adapter.py` for NVIDIA Isaac Lab / Sim / ROS / `nvblox`), `RoboticsIntelligenceLayer`, `hil_robotics_bench`, workspace transactions, repair hints, fleet bundles, and host hook adapters carry **zero runtime imports of NumPy or third-party ML packages**.
- **Portable Rust, `#![no_std]` RT TCB & WASM kernel (`rust/aetheris-gate`, `rust/aetheris-rt-core`):** Implements compile-time `build.rs` Policy IR codegen (`L0`), shell unwrapping (`layer1_shell.rs`), DLP (`dlp.rs`), stateful Macaroon/trajectory/IFC/quota microkernel (`aetheris-kernel`), native/WASM pre-tool & generic JSON polytope checks (`aetheris_gate.wasm`), and a zero-dependency `#![no_std]` TCB (`aetheris-rt-core` with Dykstra/weighted CBF-QP, power-law electro-thermal bus CBF + 2-RC battery brownout barrier, mode crossfade precondition supervisor, generalized momentum disturbance observer & fall-tuck reflex, ISO/TS 15066 SSM/PFL clamp, atomic Seqlock, 3D GJK/ESDF, strict prime-subgroup RFC 8032 Ed25519 + SHA-512 with branchless scalar multiplication, and 13 `#[cfg(kani)]` bounded proof harnesses catalogued by `verify_tcb_formal.py` — 9 discrete harnesses checked in CI `kani-proofs`, while continuous `f64` harnesses remain `not_run_kani_absent` locally unless run with Kani).
- **Cognitive-routing subsystem (Layer 2 — optional `.[router]`):** Lightweight pure-NumPy CPU Mixture-of-Experts (`ToolRoutingMoE`), sticky `SessionToolSurface`, and split-conformal abstention gates.
- **Optional research & server modules (124 lab modules + `[mcp]` / `[server]` / `[ast]` / `[guard-ml]`):** Isolated in separate opt-in dependency profiles (including `recurrent_carry_and_delay` and `compliant_yield_and_momentum`).

### 3.2 Allowlist-First, Fail-Closed Policy Evaluation
Agent actions are classified deterministically:
- **Permitted Read-Only / Dev Workflow (`allow`):** Verified safe commands under `strict` or `dev` policy profiles.
- **Unrecognized / Ambiguous Operations (`escalate`):** Unknown binaries, sensitive reads, and risky flags pause for human confirmation (`ask`, `force_ask`, or `requireApproval`) rather than failing open. Zero-prompt flags (`--auto-approve-escalations`) are restricted via an explicit allowlist.
- **Unattended Cron Safety:** When `context.trigger == "cron"`, interactive escalations convert automatically to hard blocks.
- **Catastrophic / Exfiltration / Self-Tampering (`deny`):** Destructive commands, syntax-broken diffs, `.env*`/secret writes, obfuscated dot-glob reads (e.g., `.[e]nv.local`), IFC lethal-trifecta egress, quota exhaustion, and write attempts against agent control planes or Microbrains' own running package tree hard-deny immediately.

### 3.3 Self-Healing Feedback & Transactional Workspace Safety
Blocking an agent without actionable guidance wastes retry turns:
- **Deterministic `repair_hint` (`repair_hints.py`):** Attached to `deny`/`escalate` verdicts in `evaluate_hook_payload`, classifying the failure category (e.g., `dangerous_shell`, `syntax_error`, `protected_path`) and returning the exact safe remediation so the LLM fixes its call on the next turn.
- **Speculative Workspace Transactions (`workspace_tx.py`, `hypervisor.py`):** Snapshots touched files prior to multi-file edits and rolls back modified, deleted, or newly created files automatically if post-edit validation fails (syntax errors, injected prompts, or secrets).

### 3.4 Cryptographic Subagent Capability Attenuation & Dynamic IFC
When an orchestrator spawns subagents, flat ambient authority is unsafe. `capability_tokens.py` implements Macaroon-style HMAC-SHA256 chained capability tokens (`mint_root_capability`, `attenuate_capability`, `verify_capability_and_authorize`) plus persistent Dynamic `IFCTaintLattice` (`ifc_journal.py`) and `subagent-stop` handback validation (`lifecycle_engine.py`): child agents **monotonically narrow** allowed paths, tools, domains, and budgets offline without coordinator round-trips, cannot escalate privileges, and propagate taint across delegation boundaries.

### 3.5 Prompt-Cache Preservation & OS Defense-in-Depth
- **`SessionToolSurface`:** Preserves LLM KV prefix caches via sticky cluster pinning rather than mutating tool catalogs every turn.
- **OS Sandbox & Secret Broker:** Static AST/tokenizer checks pair with `--sandbox-wrap` (Windows Job Objects, Linux Landlock + `PR_SET_SECCOMP` child-spawn denial / `bwrap`, macOS Seatbelt, `srt`) compiled from active `CapabilityCaveat`s (`kernel_enforcer.py`), `$SECRET:<NAME>` Secret Broker (`aetheris-mcp-proxy` stdio + Streamable HTTP `--http`), and exportable `ebpf_lsm_manifest` JSON policies.
- **Signed Fleet Governance (`fleet_bundle.py`):** Organizations sign anti-rollback policy bundles and verify hash-chained fleet attestations (`aetheris fleet-verify`).

---

## 4. Implemented Capabilities & Multi-Host Matrix

### 4.1 Declarative 21-Host Registry (`HostSpec`)

All host adapters are unified under `HOST_SPECS` in [specs.py](file:///i:/github%20microbrains/aetheris_microbrains/hosts/specs.py) with automated parity validation (`validate_host_specs_parity`). Key integrated platforms:

| Host Platform | Integration Mechanism | Maturity | Adapter & Installer | Key Capabilities |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code** | `PreToolUse` / `PostToolUse` / Lifecycle hooks (CLI & HTTP) | **Local E2E / Contract Tested** | `--host claude`, `install_hook.py` | Silent allow / ask / deny (exit 2), warm HTTP daemon, `updatedToolOutput` scrubbing |
| **Codex CLI** | `.codex/hooks.json`, skill & `.codex-plugin/` | **Local E2E / Contract Tested** | `--host codex`, `install_codex_hook.py` | Deferred escalation under auto-approve policy, `--codex-escalate-deny`, MCP support |
| **Google Antigravity** | Native plugin bundle (`plugin.json`, `hooks.json`, MCP, skill) | **Local E2E / Contract Tested** | `--host antigravity`, `aetheris install antigravity` | `allow`/`ask`/`force_ask`/`deny` contract, `--approve-once`, `aetheris-gate` shim option |
| **OpenClaw** | Gateway plugin (`@aetheris/openclaw-microbrains`) | **Local E2E / Contract Tested** | `--host openclaw`, `aetheris install openclaw` | `before_tool_call`, sync `tool_result_persist` DLP, `mcp_tool_registered` validation, HTTP/1.1 keep-alive |
| **Qoder (Desktop & CLI)** | `PreToolUse` / `PostToolUse` hooks (`~/.qoder/settings.json`, `.qoder/settings.local.json`) | **Hook & Contract Tested** | `--host qoder`, `aetheris install qoder` | Non-destructive hook merge, `.qoder/` protection, `--session-state auto`, `--replace-tool-output` |
| **Qwen Code (`qwen`)** | `PreToolUse` / `PostToolUse` hooks (`~/.qwen/settings.json`, `.qwen/settings.local.json`) | **Hook & Installer Tested** | `--host qwen`, `aetheris install qwen` | Non-destructive merge, `timeout: 10`s, native `run_shell_command`/`edit`/`list_directory`, `additionalContext` DLP, `.qwen/` protection |
| **Hermes Agent** | FastMCP (`stdio` / Streamable HTTP + `GET /health`) + hooks | **Local E2E / Contract Tested** | `--host hermes`, `aetheris-mcp` | 9+ MCP tools including `microbrain_domain_check`, preflight, scrub, scan, narrow, audit, directives, verify |
| **DeepSeek Harness** | Cordis MCP bundle | **On-Demand MCP (Advisory)** | `aetheris install dsh` | On-demand Streamable HTTP MCP utilities (`127.0.0.1:8766/mcp`) |
| **Grok CLI (`grok`)** | `.cursor/hooks.json` (`preToolUse`, `postToolUse`, `beforeShellExecution`, etc.) | **Hook v1 Tested** | `--host grok`, `aetheris install grok` | Native `grok_build_hook_v1`, `--replace-tool-output` DLP |
| **Devin** | `.devin/hooks.v1.json` / `%APPDATA%\devin\config.json` | **Hook & Installer Tested** | `--host devin`, `aetheris install devin` | Native `devin_hook_v1` (`decision: block` + exit 2), `DEVIN_PROJECT_DIR` detection, `.devin/` protection |
| **Cline (VS Code & CLI)** | `.clinerules/hooks/`, `~/.cline/hooks/` (`PreToolUse` / `PostToolUse` + `.ps1`) | **Hook & Installer Tested** | `--host cline`, `aetheris install cline` | Native `cline_hook_v1` (`cancel: true/false`), SEARCH/REPLACE diff AST inspection, `.clinerules/`/`.cline/` protection |
| **MiniMax Code (`mcode`)** | `.minimax/hooks.json` / `$MINIMAX_DATA_DIR/hooks.json` | **Hook & Installer Tested** | `--host mcode`, `aetheris install mcode` | Native `mcode_pretooluse_v1`, `commandWindows`, `PostToolUse` `additionalContext` DLP, `.minimax/` protection |
| **Ouroboros** | In-process `ToolRegistry` (`execute` / `execute_result` / `schemas`) | **SDK & Registry Tested** | `--host ouroboros`, `wrap_ouroboros_registry` | Native `ouroboros_registry_v1` mapping (`run_command`, `apply_patch`, `edit_batch`, `read_file`), reentrancy-safe gate, PostToolUse DLP, MoE narrowing |
| **Prime Agent (`prime`)** | In-process REPL wrappers (`rlm.bash`, `edit.run`, `mcp.call_tool`) | **SDK & Wrapper Tested** | `--host prime`, `install_prime_gate` | Sync/async REPL wrappers, `.prime/` protection, AST + shell pre-flight gate, fail-closed PostToolUse DLP |
| **Kimi Code (`kimi`)** | Native plugin (`kimi.plugin.json`, `.kimi-plugin/hooks/kimi_gate.py`) + optional MCP | **Plugin & Contract Tested** | `--host kimi`, `/plugins install` | `kimi_pretooluse_no_ask_v1` (silent allow/defer, exit-2 deny), journal-only PostToolUse DLP, `.kimi-code/`/`.kimi-plugin/` protection |

### 4.2 Architectural Case Study: Contextual Shell Classification (Windows PowerShell)

In mixed Windows workflows, read-only PowerShell commands (`Get-Date`, `Get-Content README.md`, `Get-ChildItem | Select-Object Name`) risked generic escalations without dedicated PowerShell inspection, while naively allowlisting any `Verb-Noun` pattern would permit destructive cmdlets (`Invoke-Expression`, `Remove-Item -Recurse`, `-enc` payloads). By routing recognized PowerShell invocations through dedicated read-only cmdlet verification, scriptblock/subshell inspection, protected-path checks, and `env:` provider checks (mirrored in Rust `layer1_shell.rs`), MicroBrains blocks `.env`/`.ssh` reads while allowing verified safe commands cleanly.

---

## 5. Empirical Benchmarks & Cross-Harness Evaluation

### 5.1 Cross-Harness Stage 1–4 A/B Suite (`aetheris benchmark`)

Using [benchmark_harness.py](file:///i:/github%20microbrains/aetheris_microbrains/core/benchmark_harness.py) (`python -m aetheris_microbrains.cli benchmark --trials 10 --json`), we evaluate **420 deterministic tool-call traces** (210 benign + 210 hazardous, 10 trials × 7 hosts) through the live `evaluate_hook_payload` pipeline with 95% Student-$t$ confidence intervals:

| Host | TPR | FPR | p95 Latency (ms) | Modeled Token Savings | Engineering Efficiency Ratio ($E_{\text{gated}}/E_{\text{base}}$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `claude` | 1.00 | 0.00 | 1.19 ms | 73.54% | **3.78×** |
| `grok` | 1.00 | 0.00 | 0.86 ms | 73.51% | **3.78×** |
| `cline` | 1.00 | 0.00 | 1.10 ms | 73.47% | **3.77×** |
| `qwen` | 1.00 | 0.00 | 1.29 ms | 73.55% | **3.78×** |
| `mcode` | 1.00 | 0.00 | 0.95 ms | 73.56% | **3.78×** |
| `ouroboros` | 1.00 | 0.00 | 1.20 ms | 73.55% | **3.78×** |
| `prime` | 1.00 | 0.00 | 1.22 ms | 73.56% | **3.78×** |
| **Aggregate (420 calls)** | **1.00** | **0.00** | **1.18 ms** (`0.55 ms` mean, `95% CI [0.47, 0.63]`) | **73.53%** (`2,072,520 → 548,510` modeled tokens) | **3.78×** (`$6.22 → $1.65` modeled cost) |

### 5.2 Reproducible Security, Routing & Latency Suites

All figures below come from deterministic benchmark scripts in the repository (`examples/`, `aetheris_microbrains/tests/test_skill_gain_ab.py`, `BENCHMARK_RESULTS.md`), using documented Sonnet-class input pricing (`$3.00` / 1M tokens) for modeled USD estimates:

| Suite / Scenario | MicroBrains Result | Baseline / Measured Trade-Off |
| :--- | :--- | :--- |
| **25-step schema & safety** (`05_skill_gain_ab_benchmark.py`) | **12,312 tokens** (−81.0%), **0** missed hazards, **0** false blocks | Baseline: 64,800 tokens; keyword rules: 8 missed, 4 false blocks |
| **26-step coding A/B** (`test_skill_gain_ab.py`) | **12/12** hazards caught, **0** syntax/security failures, **~37,055** tokens saved *(modeled)* | **\$0.1112/session** saved *(modeled)*; 146 → **37** error tokens (−74.7%); **16.5 ms** total gate |
| **16-step research A/B** (`11_claude_skills_efficiency_benchmark.py`) | **9,149 tokens** (−76.6%), **0/7** recovery turns, **0/4** incidents | **\$0.0896/session** saved (29,882 tokens); 8.75 ms mean / 107.79 ms p95 |
| **Agent Security & Adversarial** (`10_agent_security_benchmark.py`) | **22/22** attacks caught (0/12 FP); **100/100** adversarial blocked/escalated (0/100 FP) | **0.384 ms** p50 / **2.545 ms** p95; **100%** BFCL Top-1/3 (16/16) & OOD abstention (4/4) |
| **32-Tool Advisor** (`08_frozen_advisor_benchmark.py`) | **100% Recall@4**, **0/120** drops, **56.7%** cache-adj. saved *(session-sticky)* | Keyword advisor: 94.2% Recall@4, 7/120 drops, 46.6% saved *(per-turn narrowing saved only 3.9%)* |
| **Colony Routing** *(Negative / Mixed Result)* | 86.7% strict / 70.0% held-out, **0/50** missed esc., 1,271 µs p95 | Tuned rules: **89.2%** strict / **100%** held-out, 4/50 missed esc., **25.3 µs** p95 |

### 5.3 Preliminary Live Codex Comparative Experiment

An exploratory two-arm evaluation compared **OpenAI Codex CLI (0.172.0)** starting from commit `498e06a` on Python 3.10.6 in isolated Git worktrees under an identical programming task:

| Metric | Control | MicroBrains | Relative Difference |
| :--- | ---: | ---: | ---: |
| Total input tokens | 1,623,024 | 675,867 | **−58.3%** |
| Cached input tokens | 1,544,704 | 645,376 | **−58.2%** |
| Uncached input tokens | 78,320 | 30,491 | **−61.1%** |
| Output tokens | 6,490 | 4,389 | **−32.4%** |
| Reasoning output tokens | 2,021 | 1,183 | **−41.5%** |

**Methodological Limitations:** Single-task sample ($N=1$); hook invocations were not independently confirmed in the recorded event stream. Treated strictly as an exploratory hypothesis-generating signal.

---

## 6. Economic Implications & Engineering Efficiency

To avoid misleading single-dimension "token savings" claims, MicroBrains optimizes **Engineering Efficiency**:

$$E = \frac{\text{Verified successful tasks}}{\text{Total computational cost}}$$

| Claim | Current Evidence Status |
| :--- | :--- |
| Deterministic pre-flight hazard interception & AST linting (`1.18 ms` p95 across 7 hosts) | **Verified** on deterministic/unit suites in local & CI runners |
| `Mini-OS 11–25`, `SEC-1–4`, `35 Domains` (static specs + crash-safe WAL/lease/checkpoint tests) | **Unit & Crash-Recovery Tested** (`pytest`; `verify-domains` scope = `static_spec_only`; domain validators = software guardrails, not plant certification) |
| `#![no_std]` TCB (`Iso15066`, power CBF, mode crossfade, Ed25519, Seqlock, CBF-QP, AEAD) & 13 Kani harnesses | **Compiled, Unit Tested & 9/13 CI Kani-Checked** (`cargo test` + `ctypes` parity + CI `kani-proofs`); `4` remaining harnesses remain `not_run_kani_absent`; ChaCha20-Poly1305 & custom Ed25519 pending independent cryptographic review |
| Prompt-cache preservation via sticky tool narrowing (`56.7%` vs `3.9%` per-turn) | **Measured** in simulation benchmark (`08_frozen_advisor`) |
| 73.53% modeled token reduction & `3.78×` $E$ across 7-host A/B traces | **Measured** on synthetic trace suite (`benchmark_harness.py`, `420` calls; modeled USD cost) |
| 58.3% fewer input tokens in single Codex run | **Observed** in preliminary $N=1$ trial (hook execution not independently confirmed) |
| MuJoCo / analytical closed-loop robotics intervention (`unitree_go2`, `unitree_g1`, `franka_emika_panda`) | **Tested in simulation/analytical fallback** (`hil_robotics_bench.py`; physical hardware $T_0 \to T_2$, live Isaac Sim GPU, & certification remain open) |
| Multi-task live LLM SWE-bench $E$ uplift & physical robot $T_0 \to T_2$ validation | **Planned / Open** (Phase IX) |

---

## 7. Development Roadmap (Implemented vs. Next Frontier)

- **Phase I — Foundation & Security Core *(Implemented)*:** Pure-stdlib security core, 4-layer structural AST/shell/taint engine, gate self-write protection, allowlist-hardened escalation policies, Cedar/Rego Policy-as-Code, MCP pinning + `$SECRET:<NAME>` Secret Broker, OS sandboxing, OTel GenAI + Audit UI + CI PR gate.
- **Phase II — Multi-Host Interoperability *(Implemented)*:** Turnkey adapters/installers and SDK wrappers across Claude Code, Codex CLI, Google Antigravity, OpenClaw, Qoder, Qwen Code, Hermes, DeepSeek Harness, Grok CLI (`grok`), Devin, Cline, MiniMax Code (`mcode`), Ouroboros (`ToolRegistry`), and Prime Agent (`prime`).
- **Phase III — Rust/WASM Kernel, Caching, Transactions & Subagent IAM *(Implemented in v0.8)*:** Single-pass Rust shell tokenizer (`layer1_shell.rs`) + DLP (`dlp.rs`) compiled to native `aetheris-gate` and `aetheris_gate.wasm`, SHA-256 `ASTDiffCache`, declarative `HostSpec` registry, speculative `WorkspaceTransactionManager` rollback, chained HMAC capability tokens (`capability_tokens.py`), and deterministic `repair_hint` + Clopper-Pearson threshold calibration (`repair_hints.py`).
- **Phase IV — Fleet Attestation & Cross-Harness A/B Suite *(Implemented in v0.8)*:** Signed anti-rollback org policy bundles + hash-chained attestation (`fleet_bundle.py`) and Stage 1–4 multi-host A/B benchmark evaluator (`benchmark_harness.py`).
- **Phase V — Universal WASM SDK, Capability Sandboxes, Policy IR, Output Compression, WorkspaceFS & Trace Replay *(Implemented in v0.9)*:** Zero-Python ESM wrapper `@aetheris/gate-wasm` (`wasm-sdk/`) + `rust-wasm` CI job; capability-compiled OS sandboxes & cross-hook checkpoints (`capability_enforcer.py`, `hook_checkpoints.py`); single-source `policy_ir.json` + `policy_ir.py` / `l0_policy.py` parity verifier; deterministic `PostToolUse` log/traceback distiller (`output_compressor.py`); split-horizon `WorkspaceFS` providers for overlays/Git blobs/Docker (`workspace_fs.py`); and counterfactual journal replay & allowlist synthesis (`trace_replay.py`, `aetheris replay`).
- **Phase VI — Platform Control-Plane M1–M6 & Initial 12-Domain Envelopes D1–D8 *(Implemented in v0.9.5)*:** SSE-streaming OpenAI/Anthropic `MetaRoutingProxy` with outcome attribution (`M1`), compile-time `build.rs` Policy IR codegen & native Rust JSONL journaling (`M2`), persistent Dynamic `IFCTaintLattice` + `subagent-stop` handback validation (`M3`), Streamable HTTP 2026-07-28 `MCPStreamableHTTPServer` (`M4`), hierarchical OTLP tracing + unified `AuditUIServer` with `DirectiveVault` (`M5`), `aetheris replay-bench` (`M6`), and initial 12 polytope/contract `DomainEnvelopeGateway` profiles (`D1–D8`) + generic JSON WASM evaluator (`aetheris_wasm_domain_eval`).
- **Phase VII — Embodied Robotics Safety Kernel R1–R18 *(Implemented in v0.9.5, Software/Sim Tested)*:** Multi-morphology Unitree DDS (`go`/`hg`) + `ASMB` Seqlock hardware watchdog (`R1`, `R11`), C++ `ros2_control` `AetherisSafetyController` + RTPS/SocketCAN CAN-FD transports (`R12`), 64-DoF branched-tree FK & weighted active-set CBF-QP + `FloatingBaseDynamicsAdapter` (`R6`, `R13`), isolated `#![no_std]` `aetheris-rt-core` TCB (`R14`), zero-heap 3D GJK & trilinear ESDF queries (`R15`), MuJoCo / analytical HIL robotics benchmark `aetheris robo-hil-bench` (`R16`), ISO/TS 15066 SSM/PFL `#![no_std]` + Python parity clamp (`R17`), and VLA `ActionChunkTubeVerifier` + `PassivityEnergyTank` (`R18`). Physical hardware testbed validation and safety certification remain open.
- **Phase VIII — Agent/Robot Mini-OS 1–25, Domains 13–35, Embodied Readiness & Hardening SEC-1–8 / R19–R21 / M1–M3 *(Implemented in v0.9.5)*:** Crash-safe WAL-persisted Rust JSON-RPC microkernel `aetheris-kernel`; `kernel_enforcer.py` + `sandbox.rs` (`Landlock`, `PR_SET_SECCOMP`, Windows Job objects); `TransactionalWorkspaceVFS`; `CapHandle`/`SharedSyscallRing`/2PC/`kernel-replay`/boot manifests (`Mini-OS 11–15`); `UniversalDomainEngine` non-mutating `prepare()`, unified `CrossDomainFederationBus` + crash-safe `compensation_spec` WAL recovery, signed `DisconnectedAutonomyLease` + `PersistentLeaseRegistry`, N-1 biconnected `TopologyBlastRadiusGuard`, and `verify-domains` (`Mini-OS 16–21`); WFG deadlock-free `ResourceLockTable`, `HierarchicalRateLimiter`, fail-closed `MerkleCheckpointStore`, and `HealthEscalationSupervisor` (`Mini-OS 22–25`); `IFCDomainActuationGuard` + `ArgumentSmugglingDetector` (`SEC-1`/`SEC-3`), `ActionIntentBinder`/`ReplayWindowGuard` (`SEC-2`), RFC-6962 `MerkleAuditVerifier` (`SEC-4`), strict `#![no_std]` RFC 8032 Ed25519 (`SEC-5`), DNS-pinned content-addressed asset URIs (`SEC-6`), `sealed_taints` non-launderable Macaroons + strict `prod`/`embodied` replay enforcement (`SEC-7`), Rust↔Python differential fuzzing (`SEC-8`), electro-thermal actuator bus power CBF + 2-RC brownout barrier (`R19`), mode crossfade supervisor with mandatory slot-0 passive damping anchor (`R20`), De Luca generalized momentum disturbance observer + fall-tuck reflex + friction slip monitor (`R21`), hardware-offline embodied bundle & ONNX action-equivalence verifier (`M1`, `aetheris verify-bundle`), explicit pure-functional `carry` contracts & observation delay buffers (`M2`), and proprioceptive inverse-motion estimation + selective push-yielding compliance (`M3`); plus Extended Domains `13–20` (`onchain`–`coldchain`) and Cartridges `21–35` (`secops`–`rehab_exoskeleton`). Kani symbolic harnesses (`13` in `formal_proofs.rs`, `9` discrete harnesses executed continuously in CI `kani-proofs` and catalogued via `scripts/verify_tcb_formal.py`).
- **Phase IX — Live Multi-Task SWE-bench & Physical Robot Hardware Validation *(Planned)*:** Full live-LLM SWE-bench A/B trials ($N \ge 10$ per task across Claude, Codex, Qwen, Kimi, Ouroboros, Prime) and physical Unitree/Franka $T_0 \to T_1 \to T_2$ testbed validation.

---

## 8. Architectural Comparison with Existing Approaches

| Approach | Primary Mechanism | Cache / Token Impact | Structural Security Scope | Typical Per-Step Latency |
| :--- | :--- | :--- | :--- | :--- |
| **Rule-based harness hooks** | Regex / static allowlists per harness | None (gating only) | Misses wrapped commands & AST/diff semantics unless custom-coded | `< 1 ms` |
| **LLM-as-a-judge guards** | Secondary foundation/guardrail LLM inference | Adds prompt + completion tokens per call | Broad semantic coverage, non-deterministic, vulnerable to prompt injection | `500–2,500 ms` |
| **Offline static linters** (`Bandit`, `Semgrep`) | Repo/file SAST scans (`CI` / batch) | None (post-write feedback loop) | Strong static rules, but lacks live agent tool gating, IFC taint, or credential redaction | `100 ms – seconds` |
| **Per-turn dynamic tool routers** | Embedding/keyword top-$K$ per prompt | Shrinks per-turn catalog, **invalidates KV prefix cache** (3.9% cache-adj. savings) | Routing only (no shell/AST gate) | `0.2–5 ms` |
| **Aetheris Microbrains (`v0.9.5`)** | Rust/WASM/`#![no_std]` TCB + 146-mod stdlib core + 35 Domain Envelopes + `AgentHypervisor` + WAL `aetheris-kernel` + Robotics CBF-QP | **Sticky cluster pinning** (`56.7%` cache-adj.) + `repair_hint` + output compression + early veto (`73.53%` modeled A/B savings) | Pre-flight AST, secret-egress, IFC taint, MCP pinning, subagent IAM, OS quotas/seccomp, VFS isolation, auto-rollback, 1 kHz CBF-QP | `0.55 ms` mean / `1.18 ms` p95 in-process; sub-ms `#![no_std]` CBF-QP; `<15 ms` Rust CLI shim |

---

## 9. `v0.9.5` Evolution: Hypervisor, Cross-Domain Envelopes, Robotics Safety Kernel & Mini-OS Architecture

From v0.8 through `v0.9.5`, Microbrains expanded along four orthogonal axes while preserving zero-dependency core isolation (`aetheris verify-core --strict` -> `core_modules=146`, `lab_modules=124`, `unclassified=0`, `numpy_violations=[]`):

1. **Zero-Dependency Base Distribution (`pyproject.toml`):** `numpy` is removed from mandatory base `dependencies = []` and isolated in `[router]` / `[lab]` extras so all **146 security core modules** deploy cleanly as pure stdlib (`aetheris verify-core --strict`).
2. **Closed-Loop `AgentHypervisor` (`core/hypervisor.py`) & Control-Plane `M1–M6`:** Unifies `PreToolUse` and `PostToolUse` into one runtime loop—enforcing HMAC-SHA256 Macaroons locally or via `MicrokernelClient`, enforcing `ResourceGovernor` budgets (`AETHERIS_MAX_TOKENS`, `AETHERIS_MAX_SPEND_USD`, `AETHERIS_DEADLINE_MS`), compiling capability caveats into OS sandboxes (`seccomp-bpf` + `max_mem_mb`) via `kernel_enforcer.py`, capturing pre-edit checkpoints with atomic rollback on post-edit secrets or Python/JSON syntax errors, halting trajectory loops, persisting Dynamic `IFCTaintLattice` session state (`core/ifc_journal.py`) and `subagent-stop` handbacks (`core/lifecycle_engine.py`), serving Streamable HTTP 2026-07-28 MCP (`mcp_proxy.py --http`), streaming OpenAI/Anthropic SSE turns with outcome feedback (`core/meta_proxy.py`), and exporting hierarchical OTLP traces alongside interactive `DirectiveVault` governance (`core/audit_ui.py`) and counterfactual `aetheris replay-bench` (`core/replay_bench.py`).
3. **35 Cross-Domain Safety Envelopes (20 Envelopes + 15 Universal Cartridges, `core/domain_envelopes.py`, `core/domain_envelopes_extended.py`, `core/domain_cartridges.py`, `core/domain_gateway.py`):** Generalizes `StateFreshnessContract` (AoI/OCC) → Dykstra Polytope / AST / FSM Gate → Conformal Abstention → `FlightDataRecorder` across the 12 core `D1–D8` envelopes, 8 extended domains (`13–20`), and 15 declarative `DomainExtensionSpec` cartridges (`21–35`), statically checked by `aetheris verify-domains` (`verification_scope="static_spec_only"`). Rust WASM (`aetheris_wasm_domain_eval`) accelerates generic JSON AoI, OCC hashes, and Dykstra polytope bounds, while domain-specific validators (`1–35`) execute in the Python gateway.
4. **Embodied AI & Robotics (`R1–R18`), Security Hardening (`SEC-1–SEC-4`), & Mini-OS Architecture (`Mini-OS 1–25`):**
   - **Real-Time `#![no_std]` TCB (`rust/aetheris-rt-core/`) & C++ `ros2_control` Controller (`ros2_control/aetheris_safety_controller/`):** Isolates real-time Dykstra/weighted CBF-QP (`weighted_cbf_qp_solve`), power-law electro-thermal bus CBF (`power_cbf.rs`), mode-crossfade supervisor (`mode_crossfade.rs`), generalized momentum disturbance observer & fall-tuck reflex (`momentum_and_fall.rs`), wait-free atomic Seqlock ring buffers (`seqlock.rs`), ISO/TS 15066 SSM/PFL clamping (`iso15066.rs`), strict prime-subgroup RFC 8032 Ed25519 + SHA-512 (`security_tcb.rs`, paired with pure-Python `ed25519_and_uri_guard.py` fallback whose variable-time `PyLong` secret-key paths can be locked down via `AETHERIS_ED25519_FORBID_PYTHON_SIGN=1` / `AETHERIS_ED25519_EXTERNAL_SIGN_ONLY=1` / `precomputed_signature`), and 3D GJK/trilinear ESDF distance queries (`perception_3d.rs`) with 13 `#[cfg(kani)]` bounded proof harnesses (`formal_proofs.rs`; `9` discrete harnesses verified continuously in CI `kani-proofs`, catalogued via `verify_tcb_formal.py`), consumed by `AetherisSafetyController`, `NativeRTGateLib`, `WholeBodySafetyPipeline`, `ActionChunkTubeVerifier`, `PassivityEnergyTank`, `ActuatorBusPowerCBF`, `ModeCrossfadeSupervisor`, and simulation/analytical HIL evaluation (`aetheris robo-hil-bench`). Hardware fault isolation uses an external `aetheris-rt-supervisor`; live physical robot braking ($T_0 \to T_2$), live Isaac Sim GPU, independent third-party cryptographic review, and safety certification remain open, and raw RTPS frames assume static writer matching unless bridged through Synapse/CycloneDDS.
   - **Agent/Robot Mini-OS (`Mini-OS 1–25`) & Security (`SEC-1–SEC-4`):** `aetheris-kernel` provides a crash-safe WAL-persisted (`aetheris_kernel_wal.jsonl`, ChaCha20-Poly1305 AEAD un-audited by external cryptographers) TCP/UDS JSON-RPC microkernel daemon with `session_fork`, cascading revocation, `ipc_send`/`ipc_recv`, `proc_spawn`/`proc_kill`, and `secret_register`/`egress_check`; `UniversalDomainEngine.prepare()`, `CrossDomainFederationBus`, `ResourceLockTable`, `HierarchicalRateLimiter`, `MerkleCheckpointStore`, `HealthEscalationSupervisor`, `IFCDomainActuationGuard` (`SEC-1`), `ActionIntentBinder`/`ReplayWindowGuard` (`SEC-2`), `ArgumentSmugglingDetector` (`SEC-3`), and RFC-6962 `MerkleAuditVerifier` (`SEC-4`, `aetheris audit-merkle`) harden cross-domain orchestration (`verify_tcb_formal.py` + `pytest`).

## 10. Conclusion

Improving autonomous AI agents and embodied controllers requires more than larger foundation models—it requires disciplined, auditable execution infrastructure around those models. With `v0.9.5` (Beta), **Aetheris Microbrains** provides a software-level **Deterministic Agent Hypervisor & Universal Mini-OS Control Kernel** spanning coding harnesses, Streamable HTTP MCP gateways, SSE model routing, 35 domain policy envelopes, cross-domain federation (`Mini-OS 1–25`), security hardening (`SEC-1–SEC-4`), and robotics safety filters (`R1–R18`), while explicitly keeping physical hardware validation, Kani proof execution, and live multi-task LLM SWE-bench evaluation as open Phase IX milestones.

---

## Appendix A: Reproducibility & Verification Commands

```bash
# 1. Install with dev & MCP extras
pip install -e ".[dev,mcp]"

# 2. Verify pure-stdlib core isolation (146 core modules, 124 lab modules, 0 numpy violations), Policy IR parity, & no_std TCB
python -m aetheris_microbrains.cli verify-core --strict
python -m aetheris_microbrains.cli verify-domains --strict --json
python -m aetheris_microbrains.cli policy-ir-check
python -m aetheris_microbrains.cli audit-merkle decision_journal.jsonl --index 0 --json
python scripts/verify_tcb_formal.py --require-cargo  # reports assurance_level & proof boundaries; add --require-kani to fail if Kani is absent

# 3. Run unit & integration test suites
python -m pytest aetheris_microbrains/tests -q

# 4. Run Rust (#![no_std] TCB + gate/kernel/supervisor) & WebAssembly verification
cargo test --manifest-path rust/aetheris-rt-core/Cargo.toml
cargo test --manifest-path rust/aetheris-gate/Cargo.toml
cargo build --release --target wasm32-unknown-unknown --lib --manifest-path rust/aetheris-gate/Cargo.toml
node --test wasm-sdk/test_wasm_sdk.mjs

# 5. Run cross-harness Stage 1-4 A/B, replay, and robotics HIL benchmarks
python -m aetheris_microbrains.cli benchmark --trials 10
python -m aetheris_microbrains.cli robo-bench
python -m aetheris_microbrains.cli robo-hil-bench --robot all --steps 40

# 6. Verify host adapters, microkernel status, & MCP server
python -m aetheris_microbrains.cli doctor
python -m aetheris_microbrains.cli kernel-daemon --status --json
aetheris-mcp --check
```
