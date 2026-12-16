# R31 proposal — reliable diagnosis and independent verification

This design records the intended scope. See the [implementation guide](R31.md) for shipped commands, results and remaining limitations. [R30](R30.md) remains the baseline. No runtime, policy or promotion changes are authorized by this document. Keep P29–P40 frozen pending evidence from P23 and P26.

The first decision is whether a candidate improves error diagnosis over the lifecycle heuristic on the same reviewed failures. The second is whether a smaller representation can preserve that result. R30 selected Centroid by one utility point over Linear, and Linear led by one on test. Neither result establishes superiority.

## P0 — build evidence first

| Work | Experiment | Acceptance |
|---|---|---|
| R31.1 Counterfactual families | Expand to at least 1,000 EN/RU examples including 100 contrast families. Give each underlying situation a stable ID. Vary one decisive detail while keeping the surrounding wording similar. | Keep every translation, paraphrase and contrast in the same split. Check normalized and near duplicates. Report the fraction of families with every decision correct alongside per-example metrics. |
| R31.2 Paired uncertainty | Compare frozen candidates on identical rows. Resample whole families with replacement using 2,000 seeded replicates. For field data resample sessions and disclose missing session IDs. | Publish 95% intervals for paired utility differences per 100 cases, coverage and risk. Mark undefined risk when no answers occur. Mark comparisons inconclusive if uncertainty spans zero or independent groups are too few. |
| R31.3 Unseen inputs | Freeze a challenge set of independently sourced, real examples covering unseen tools, mixed-language traces, truncated messages, benign questions and unfamiliar failure families. Keep the published R30 test split for regression only. | Record split hashes and provenance. Never use challenge labels for tuning or architecture selection. Report supported misses and false answers on ambiguous and unsupported cases separately. |
| R31.4 Decision parity | Use fixed fixtures for text normalization, score ties, threshold boundaries, long inputs and unknown vocabulary. Replay through training reference, saved/reloaded model, CLI and shadow scorer with the same revision. | Require identical labels, rejection reasons and suggested checks. Declare floating-point tolerance before running. Require exact integer intermediates across implementations of the same fixed-point specification. Add Rust/WASM only when equivalent scorers exist. |
| R31.5 Review gate | Freeze the candidate, feature schema, threshold, baseline mapping and review window before evaluation. Independently label pending failures without displaying predictions. Log review fraction and missing or dropped observations. | Require the existing R30 field thresholds plus a positive lower bound for paired utility gain over the heuristic on a fresh review window. Raise the minimum from five to 30 independent, human-reviewed sessions for VERIFIED. Apply the evidence tiers below. No automatic promotion. |

### Challenge set independence

Use permission-cleared CI logs, tool stderr and public issue excerpts written independently of the benchmark authors. Exclude authored examples, generated paraphrases and R31.1 derivatives. Redact secrets and identifiers before inclusion while preserving original phrasing. Track source and reuse rights in a restricted provenance manifest. Keep related issues, runs and near duplicates in one partition and check for overlap with development data. If a slice lacks eligible examples, report the gap. Keep the shadow ledger free of raw text.

### Field evidence by revision

Count distinct reviewed sessions for the same frozen revision and evaluation window. Report missing session IDs separately and exclude those rows from the paired session analysis and promotion counts.

| Reviewed sessions | Proposed R31 reporting |
|---|---|
| 0-4 | UNVERIFIED. Show observation and review counts. |
| 5-29 | PROVISIONAL (`insufficient_for_promotion`). Show descriptive risk, coverage, false answers and paired utility for early regression review. |
| 30 or more | Evaluate the full gate at the predeclared end of the window. Award VERIFIED only if every criterion passes. Otherwise report UNVERIFIED with the failed or inconclusive criteria. |

The original five-session minimum in R30 is superseded by this gate. Under R31, interim reports cannot trigger promotion or shorten the window. Changes prompted by interim results require a fresh evaluation window for the revised candidate. Retain the R30 sample and quality thresholds alongside the stricter session and paired utility requirements.

### Counterfactual example

For example, pair a missing package with an installed package missing an exported symbol, then add a question about the same package and a vague failure. Expected decisions are missing dependency, import error, unsupported and ambiguous. Score both the diagnosis and the rejection behavior.

The [upstream family generator](https://github.com/alesha-pro/llm.asm/blob/alesha-pro/baremetal-swarm/05-ebpf-jev/ml/generate_dataset.py) and [clustered evaluation](https://github.com/alesha-pro/llm.asm/blob/alesha-pro/baremetal-swarm/05-ebpf-jev/ml/evaluate.py) motivate these controls. Shadow agreement alone cannot establish fewer retries or better agent outcomes.

## P1 — test whether a small model knows when to abstain

**R31.6 Logistic rejection first.** Compare the existing score threshold with a regularized logistic model predicting whether a proposed answer is wrong. Use four features available at prediction time (top-two margin, vocabulary support, input length and traceback presence). Generate out-of-fold predictions grouped by family for training. Fit only on proposed answers, counting answers on ambiguous and unsupported cases as errors. Preserve all existing abstentions. Evaluate the complete system on all rows. Fit calibration on a separate partition and freeze the operating point on validation. Never treat a raw margin or an uncertainty output as a probability without checking it. Report Brier score, reliability bins with counts, risk at matched coverage and coverage at matched risk. Defer fitting if the calibration sample is sparse.

**R31.7 Conditional tree experiment.** Require completed P0 checks and R31.6 results. Proceed only if logistic prediction errors on held-out development families show a repeatable nonlinear interaction across folds, such as a margin effect that changes with vocabulary support. Otherwise stop at the simpler baseline. Test a single-output symmetric boosted tree using the same four inputs, training rows and folds as logistic rejection for Centroid and Linear. The tree may abstain on a proposed answer and cannot reverse an existing refusal. Compare against a plain threshold and a logistic baseline on identical inputs. Keep it only if paired evaluation improves utility without worsening the agreed risk budget. Measure the combined cost of the text model and rejection step.

A separate full multiclass tree may enter the offline tournament if structured features support it. Give all competitors equivalent information. Keep the text-only and event-enriched leaderboards separate.

The upstream [tree layout](https://github.com/alesha-pro/llm.asm/blob/alesha-pro/baremetal-swarm/05-ebpf-jev/ml/trees.py) uses 32 depth-four trees, byte-sized feature indices, signed byte thresholds and 16-bit leaves. The [exporter](https://github.com/alesha-pro/llm.asm/blob/alesha-pro/baremetal-swarm/05-ebpf-jev/ml/evaluate.py) saves extra outputs separately. With shared splits the raw table requires 260 + 1,024 × output count bytes. That gives 1,284 bytes for one output, 4,356 for four and 18,692 for 18. These estimates exclude preprocessing, calibration, metadata and runtime memory.

**R31.8 Conditional fixed-point trial.** Require completed P0 checks, R31.6 results and a measured size or latency constraint for a competitive candidate. Skip quantization when the existing implementation meets its resource budget. Compare floating and quantized versions of the same trained model before attributing any gain to architecture. Specify scales, rounding, saturation and accumulator width. Use [deterministic parity vectors](https://github.com/alesha-pro/llm.asm/blob/alesha-pro/baremetal-swarm/05-ebpf-jev/ml/parity.py). Report decision flips against float, total deployed bytes including auxiliary tables, cold load time, peak memory and warm p50/p95/p99 end-to-end latency on the same machine. A 1–2 KiB target applies only to the optional scalar tree. Require a measured resource benefit before adding another runtime.

## Independent activation review

The [M4 report](https://github.com/alesha-pro/llm.asm/blob/alesha-pro/baremetal-swarm/00-engine/baremetal/SWARM_M4_REPORT.md) describes a staged repair with a bounded 2,501-input check. Free text cannot be exhaustively verified this way. Adapt the division of responsibility to an offline rehearsal first.

1. **Doctor** submits an immutable candidate, digest and evidence manifest. The proposer cannot approve it.
2. **Owner** independently checks lineage, holdout evidence and parity in an inactive revision. Reject stale proposals if the expected active generation changed. Require explicit authorization for activation.
3. **Witness** uses a fresh consumer process to read the actual serving revision and run reserved fixtures. Compare the generation, SHA-256 digest and decisions with independently held expectations. A process using the same evaluator checks deployment consistency only. Independent approval requires a separate trust boundary.

[The registry](../aetheris_microbrains/model_registry.py) already validates hashes and atomically replaces a manifest. Reuse immutable revision directories as logical banks. Pin one snapshot per request, serialize competing writers and increment the generation even on rollback. Rehearse interrupted writes, stale writers, concurrent reads, failed witness checks and rollback. Recovery must leave newer activations intact. Record the previous revision, evidence hashes and witness result. Keep shadow artifacts separate from bundled AMT revisions. Do not promise lock-free reload or extend this to policy enforcement without an independent design review.

## Deferred work

- **Session history and recurrence.** Once reviewed sessions are sufficient, compare a three-event history baseline against stateless scoring on a session-disjoint split. Consider a recurrent model only after history proves useful. No new raw text collection.
- **Linux enforcement.** The current [compiler](../aetheris_microbrains/core/ebpf_policy_compiler.py) exports specifications and headers. Treat a Linux backend as a separate platform project. The [upstream measurements](https://github.com/alesha-pro/llm.asm/blob/alesha-pro/baremetal-swarm/05-ebpf-jev/README.md) are author-reported and do not predict Microbrains latency. Keep advisory diagnosis outside enforcement.
- **Custom expressions.** If a concrete use case emerges, prefer a bounded declarative schema with validation and resource limits. Preserve the active configuration on rejection. No new compiler, autonomous repair, swarm orchestration or robotics integration in R31.
