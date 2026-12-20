# Microbrains 2026 Roadmap

Status: proposal (December 2026). Grounded in a multilingual SOTA review (English, Russian,
Chinese, Japanese, German, French, Spanish, Portuguese, Korean, Hindi), three parallel
research passes (agent security, robotics safety, codebase wiring), and the current wiring map.

## 0. Reality check

| Surface | Status |
|---|---|
| Gate path (`hook`, `cli`, `doctor`, `mcp_server`, `mcp_proxy`) | Live, covered by tests |
| `core/` | 181/187 modules reachable from tests; 37 only lazy/test/main-guard |
| `evolution/` WSP stack | 0/9 on any runtime path |
| `experimental/` | 0/18 runtime-reachable; 4 dead modules; 17/18 without behavioural tests |
| `tools/` | 0/6 runtime callers; `tools.microbrain` claims to wire the fleet into the live loop but only tests call it |
| `TODO`/`FIXME` in source | 0 |
| `NotImplemented` | 5, all abstract-interface bodies |
| Placeholder data | Only in `experimental/` and the clearly-labelled static demo dashboard |
| Python test files | 163 |

The honest positioning today is **deterministic gate + research lab**. The project should
either wire the research layers into a product feature or archive them - not leave 30+
modules in limbo.

## 1. v0.10 - Trust boundary (P0, security)

Goal: the gate becomes a boundary, not advice. A verdict is not a containment mechanism.

1. **OS sandbox backends.** Emit bwrap/Seatbelt/AppContainer profiles from the same policy
   decision and execute the tool inside them. CI runs an escape corpus: write outside the
   workspace, outbound connect, fork bomb - all must be blocked by the OS even with the
   hook disabled.
   *Status:* Linux Bubblewrap escape corpus (`sandbox-escape-corpus`) is green in CI
   ([Issue #9](https://github.com/drtikov/microbrainsforagents/issues/9), [OS_SANDBOX.md](OS_SANDBOX.md));
   macOS Seatbelt runtime CI and full Windows OS filesystem/network containment remain open.
2. **Egress broker.** Domain allowlist plus pinned resolved IPs, enforced by a local proxy
   (not only string matching). Defends against DNS spoofing / shared-IP bypasses.
3. **Lethal-trifecta state machine.** On top of the IFC taint: untrusted input ingested +
   sensitive data accessed + egress attempted => hard deny with a journal record.
4. **Signed policy bundles and PEP/PDP separation.** The agent must not be able to edit its
   own policy; approvals are delivered out of band and capped per task.
5. **Capability labels** (CaMeL-style). Arguments derived from untrusted data cannot fill
   high-risk parameters (recipient, URL, path).
6. **Monotonic session privileges** (Progent-style). A task policy can only narrow
   privileges unless a signed human approval expands them; explicit fallbacks
   (ask / substitute / abort).
7. **MCP provenance.** Sigstore/cosign verification of server packages, re-verification on
   every `tools/list` change (rug-pull), OAuth 2.1 + PKCE with RFC 8707 audience checks.
8. **Per-MCP-server isolation.** Scoped capability token and brokered process per server;
   cross-server data flow requires an explicit policy edge.
9. **TOCTOU hardening.** Open descriptors, `O_NOFOLLOW`, realpath canonicalization; fail
   closed on unparseable shell input (Windows 8.3 names, alternate data streams, junctions,
   UNC paths, here-docs, `$IFS`, `base64 -d | sh`, PowerShell/cmd).
10. **Tamper-evident audit.** The journal hash chain is anchored periodically and exported
    through OpenTelemetry.

Exit criteria: escape corpus blocked with the hook disabled; AgentDojo-style ASR/utility
numbers reported in CI; every dependency seam fault-injected (daemon timeout, adapter
exception, missing policy, version skew).

## 2. v0.11 - Embodied safety (P1, robotics)

1. **CBF-QP feasibility contract.** Return `(u, slack, feasible)`; log the achieved barrier
   residual; the RT supervisor treats infeasible as safe-stop, never as safe. Property test:
   `ḣ + αh ≥ -slack` for every output.
2. **Robust and delay-aware CBFs.** ISSf margins for bounded disturbances, HOCBF with
   sensor/actuator latency, conformal belief sets for perception uncertainty, adaptive
   conformal margin with a coverage monitor (document that the guarantee is marginal).
3. **BRT-guarded MPPI.** Reject samples outside the Hamilton-Jacobi reachable tube and fall
   back to a backup policy; validate against an exact 2D BRT.
4. **Multi-robot conflicts.** Detect individually satisfiable but jointly unsafe barrier sets
   and apply a priority/relaxation policy (extends the lexicographic composer).
5. **Whole-body Poisson CBF** plus a task-consistency benchmark against operational-space
   CBF on a 7-DoF arm, including self-collision pairs and joint limits.
6. **Verified neural CBF.** Opt-in `NeuralCBF` with interval bound propagation and a CEGIS
   loop; enabled only with a verifier certificate (`Proven | Counterexample`).
7. **PolicyShield for VLA action chunks.** Publish only the safe prefix; measure intervention
   rate vs task success on ASIMOV/IS-Bench/ANNIEBench-style replays.
8. **Certification evidence.** Clause matrix against ISO 10218-1/-2:2025 (which absorbed
   most of ISO/TS 15066), SOTIF (ISO 21448) triggering-condition register, and a generated
   safety-case report that states "technique, not certification - no PL d claimed".

## 3. v0.12 - Product vs lab (P2, consolidation)

Decide per directory:

| Option | When | Action |
|---|---|---|
| Wire | It improves the gate or a host product | Give it a runtime caller, a contract test, and docs |
| Archive | It is research | Move it to a separate research package or mark it clearly; remove "live loop" claims |
| Delete | It is dead | Remove the four dead modules and their baseline entries |

Also:

- **OpenCode depth.** Register `permission.evaluate` and `shell.create.before` hooks, add a
  TUI/CLI plugin part, publish the ESM plugin to npm, and teach the doctor about every host.
- **Ship native artifacts.** Rust gate, WASM SDK, and ROS 2 packages in release builds.
- **Parser differential fuzzing** against real shells and Windows path semantics.

## 4. v1.0 - Evidence (P3)

- Calibrate the conformal layer from the decision journal, or drop the guarantee wording.
  Publish model cards for the 41 neuro-brains.
- Independent reproduction of benchmarks (SWE-bench Lite gate, BFCL, AgentDojo, robot sim).
- Compliance export packs (EU AI Act, ANSSI/CISA agentic guidance, IEC 62443).

## First ten tickets

1. `CBFComposer`: property test against a monolithic QP on randomized instances
   (regression for the lexicographic bypass fixed in `a08338e`).
2. `DurableEngine._completion_after`: keep extending compensation/replay tests.
3. Doctor: OpenCode token fallback exists; extend host checks to Codex, Cursor, Qoder.
4. CI: install the built wheel and run `aetheris install <host> --self-test` for every host.
5. Egress broker MVP: allowlist + DNS pinning + audit record.
6. Trifecta state machine: untrusted-in + sensitive + egress => deny with journal proof.
7. C/C++ AST sinks: add bounds-sensitive (`memcpy`, `strcpy`) and privilege (`setuid`,
   `chmod`) sinks to the existing shell-exec detection.
8. MCP: re-verify the schema hash on every `tools/list`.
9. OS sandbox: bwrap profile generator + escape corpus (Linux CI green — see [OS_SANDBOX.md](OS_SANDBOX.md) and [Issue #9](https://github.com/drtikov/microbrainsforagents/issues/9); macOS/Windows boundaries documented).
10. AgentDojo adapter in CI with a regression threshold.

## Risks

- **Parser differentials.** A tokenizer is not a shell; canonicalize and fail closed, and
  rely on the OS sandbox rather than the parse alone.
- **Fail-open seams.** Daemon timeouts, adapter exceptions, missing policies, and version
  skew must default to deny and be fault-injected.
- **TOCTOU.** Files and symlinks can change between check and execution.
- **Hook bypass.** Child processes, direct MCP calls, and uninstrumented adapters can evade
  a hook; enforce at the OS/network layer and alert on unproxied egress.
- **MCP rug pull / TOFU.** Pinning the first definition freezes whatever arrived first.
- **IFC laundering and approval fatigue.** Declassification and repeated approvals erode the
  guarantee.
- **Daemon attack surface.** Localhost HTTP needs auth, Origin/Host checks against DNS
  rebinding, request-size limits, and no cross-session state.
- **CBF unsoundness.** Solver infeasibility, unknown dynamics, sensor latency, and
  discretization can invalidate a "verified safe" claim; composition can mask conflicts.
- **Certification overclaim.** CBFs, Simplex, and bounded Kani proofs are design evidence,
  not a functional-safety argument; conformal guarantees are distribution-conditional.

## References

- OWASP Top 10 for Agentic Applications 2026: <https://genai.owasp.org/download/52117/>
- OWASP State of Agentic AI Security and Governance v2: <https://genai.owasp.org/download/50592/>
- ANSSI, Securing agentic AI systems: <https://messervices.cyber.gouv.fr/documents-guides/anssi_essentiels_ia-agentique_v1.0.pdf>
- CSE/ICSIA AI containment guidelines: <https://www.ised-isde.canada.ca/site/ised/sites/default/files/documents/AI-CAIS-Report-fr.pdf>
- Databricks DASF v3: <https://www.databricks.com/es/blog/agentic-ai-security-new-risks-and-controls-databricks-ai-security-framework-dasf-v30>
- Microsoft agentic security: <https://learn.microsoft.com/es-es/security/zero-trust/sfi/secure-agentic-systems>
- Reco agent sandboxing: <https://www.reco.ai/blog/ai-agent-sandboxing>
- CaMeL: <https://arxiv.org/abs/2503.18813>
- FIDES: <https://arxiv.org/abs/2505.23643>
- Progent: <https://arxiv.org/abs/2504.11703>
- AgentSpec: <https://arxiv.org/abs/2503.18666>
- IsolateGPT: <https://www.ndss-symposium.org/ndss-paper/isolategpt-an-execution-isolation-architecture-for-llm-based-agentic-systems/>
- AgentDojo: <https://arxiv.org/abs/2406.13352>
- AI Control: <https://arxiv.org/abs/2312.06942>
- MCP authorization spec: <https://modelcontextprotocol.io/specification/2025-03-26/basic/authorization>
- CN-CBF: <https://doi.org/10.1109/iros61738.2026.11776893>
- Barrier Corridors: <https://arxiv.org/pdf/2603.06494>
- OntoCBF: <https://arxiv.org/pdf/2611.20306>
- Belief CBF: <https://ieeexplore.ieee.org/document/11312006>
- Conformal prediction for control: <https://georgejpappas.org/papers/J162.pdf>
- Perplexity SPACE sandbox escapes: <https://www.perplexity.ai/fr/hub/blog/escaping-space-part-i>
