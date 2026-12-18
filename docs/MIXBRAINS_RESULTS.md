# Offline review cycle

The [development proposal](MIXBRAINS_DEVELOPMENT_PLAN.md) was implemented directly in Microbrains lab and Black Box modules. Mixbrains supplied design ideas. No source files or new dependencies were imported. The stdlib core and live robot controller are unchanged.

## 1. Compare metrics

Run `aetheris blackbox metrics comparison.json` with the Black Box extra. A v2 input can look like this.

```json
{
  "profile": {"version": 2, "gates": [
    {"id":"forecast","metric":"rmse","unit":"rad","direction":"lower","relative":true,"tolerance":0},
    {"id":"coverage","metric":"coverage","unit":"fraction","direction":"higher","relative":false,"floor":0.95,"tolerance":0}
  ]},
  "baseline": {"rmse":{"value":1,"unit":"rad"}},
  "candidate": {"rmse":{"value":2,"unit":"rad"},"coverage":{"value":0.98,"unit":"fraction"}}
}
```

The forecast rule regresses and coverage passes. Relative means a baseline is required. Tolerance is absolute in the stated unit. The command exits 0 on acceptance, 1 for a failed or missing measurement, 2 for invalid configuration or input. Unversioned profiles use the original higher-is-better scalar contract. Existing model selection criteria remain in force. World evaluation adds a descriptive per-baseline comparison.

## 2. Read-only specialist review

Install the world extra for NumPy and Pydantic. Follow the [fleet commands](FLEET_EVALUATION.md#lifecycle). Use a held-out JSONL with unique text and label strings. Include previously failed critical cases tagged `"case":"critical"` and benign controls tagged `"case":"benign"`. Every critical prediction must be correct. Correct benign predictions must remain correct. Missing controls block approval. The operator is responsible for preventing training leakage.

Review snapshots both artifacts, runs the existing holdout checks without inserting SDK runs, and loads the candidate in a temporary state directory for host parity checks. A host pass attests to the worker's loaded revision and deterministic preflight fixtures. It does not show the model decided the policy verdict. MCP is reported separately when present. Optional advisory votes cannot grant approval. Model maturity remains shadow until the operator changes the active manifest. Latency is remeasured on each invocation and can block approval even with identical artifacts.

Set `AETHERIS_REVIEW_MODEL` and `AETHERIS_REVIEW_HOLDOUT` together for an explicit `aetheris doctor --overview --workspace . --json` review. Unset both after use. This keeps argument handling in the existing stdlib doctor unchanged.

## 3. Publish and recover

**Migration.** The promotion path now requires two explicit approvals for the review ID, in order. Provide a private random secret of at least 32 bytes as `AETHERIS_REVIEW_KEY` to the operator processes only. Keep the same key through both approvals and publication. Keep the key outside the workspace. The operator field is an audit label. HMAC authenticates possession of the shared key and does not establish two independent human identities. Approval expires one hour after the first decision. A new approval supersedes the current one for that model. Revoke using `aetheris models revoke MODEL --review-id ID --operator OP`.

Use the same workspace and holdout each time. If an optional `--trial PLAN_ID` is supplied, pass it consistently. It must resolve to a verified terminal review candidate matching both revision IDs. Study evidence alone cannot activate a model. The registry tracks local approvals under the writable model store's `_reviews` directory. It preserves manifests and exact version files. Legacy snapshots get deterministic revision IDs from metadata that pins their weights.

The publication lock serializes cooperating registry writers. The active manifest is authoritative. Check `models publication` after interruption. An incomplete intent with an active manifest indicates that the switch occurred before the completion receipt. With an inactive manifest, inspect the current revision before taking further action. Reusing the same intent is blocked. Rollback requires the expected current revision on the CLI. This is local coordination, with no protection against a party able to replace the entire store or bypass its locks. Direct imports and independent training APIs are outside this approval workflow.

## 4. Study prior unsuccessful approaches

Keep the [existing study runner](TRIALS.md) and its explicit execution option. To select the additional comparison set baseline to `signature+fts` and recall to `signature+fts+failed`. Both reuse the same pinned corpus, FTS retrieval and token limit. Only the candidate prioritizes one framed failure summary. An earlier FAILURE must be referenced by a subsequent JUDGE EVAL_RESULT in that verified run, with an artifact reference, failure_event_hash, passed false, fix_outcome failed and a short lowercase approach category. No historical code is inserted. Displaced hits and actual exposure are counted. No exposure prevents a positive review.

The optional solver output `usage.json` can contain the following.

```json
{"approach":"retry","events":[{"id":"call-1","model_tokens":85,"tool_tokens":12,"microusd":150}]}
```

IDs must be unique within an attempt. Model and tool tokens add to estimated retrieval tokens. Attempts retain their own reservation IDs across retries. The runner reports missing telemetry and repeated categories. Self-reported charges cannot establish a verified developer-efficiency gain.

For confirmation of this comparison, freeze a top-level family_test field in the plan. For example, use `{"group":"repair-1","allocation":{"fewer repeats":25000,"better outcomes":25000},"powered_families":60}`. The exact hypothesis must have an entry. Each unit is one millionth of alpha. Total allocation is at most 50,000 units. Choose the powered count from independent planning evidence. The example is illustrative. The existing family bootstrap and minimum effect checks still apply. The additional two-sided exact sign test counts one direction per family. Preview stays blind. Earlier receipts remain readable. Changing runner or scoring code invalidates live re-verification of plans pinned to older code.

## 5. Simulation results

The [compact pilot](MIXBRAINS_PILOT.json) contains 10 held-out offsets per robot and backend under a shifted damping regime. Offsets are repeats within a regime. Reproduce with `python -m scripts.conditioned_pilot --regimes --out results.json`. The residual predictor chooses persistence or velocity on training data, fits a ridge correction, and falls back outside the calibration envelope. The following median 10-step RMSE values combine state coordinates with different units and are comparable only within a row.

| Fixture | Velocity | Residual with fallback | Windows using fallback |
|---|---:|---:|---:|
| Analytical Go2 | 0.034080 | 0.001352 | 0 / 1110 |
| Analytical Panda | 0.096738 | 0.026394 | 0 / 1110 |
| MuJoCo Go2 | 0.231565 | 0.351986 | 330 / 1110 |
| MuJoCo Panda | 0.398143 | 0.342216 | 308 / 1110 |

Neither Panda warning trial passed. Median lead tied velocity at 50 ms analytically and 40 ms in MuJoCo. Analytical false alarms rose from 6 to 12. No model was promoted.

Run `aetheris robo-replay --simulation go2 --backend mujoco` or select analytical. The independent closed-loop comparison uses benchmark admission in both arms. One applies the benchmark's filtered damping action and the other applies zero torque on rejection. The seed-0 MuJoCo peak command changes were 3.20 and 15.50 Nm respectively. Neither simulation yielded a measured stop or task-completion score. This is a simulator experiment with no physical braking claim. Transfer reports identify the horizon, support overlap and provenance. The Python h10 names remain compatibility fields for old readers.
