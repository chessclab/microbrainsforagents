# Offline incident review

Install the Black Box extra (`pydantic>=2.6`). The observer runs on demand. It cannot change policy, alter Recall visibility, roll back a model or command a robot. All recommendations require separate operator review.

## Review a closed run

Replace RUN with the Black Box run identifier and ID with a finding ID from the report. Repeat any scan options on record and confirm.

```sh
aetheris blackbox incidents scan --workspace . --run RUN
aetheris blackbox incidents record --workspace . --run RUN
aetheris blackbox incidents list --workspace .
aetheris blackbox incidents confirm --workspace . --run RUN --id ID --operator reviewer --reason verified
aetheris blackbox incidents export-case --workspace . --run RUN --id ID --case regression.json
aetheris blackbox incidents replay --workspace . --run RUN --case regression.json
aetheris blackbox incidents matrix
```

Scan exits 0 for complete coverage with no findings, 1 for complete coverage with findings and 2 for incomplete evidence or errors. Inspect coverage even on exit 0. Only supplied sources and enabled checks are covered. The scanner verifies the closed chain including resumed segments. Limits include 8 MiB, 5,000 events and 256 findings. Truncation blocks recording and confirmation.

* Supply per-unit budgets with `--limits '{"tokens":100}'`. A missing applicable limit leaves coverage incomplete. Use `--window 300` for a five-minute change window.
* Supply repeatable `--memory ID` for Recall evidence and `--marker TOKEN` for synthetic tracking. Marker sightings alone do not prove causation.
* Provenance checks compare Recall heads, active model digests and sealed trial decisions. Publication regressions require linked review evidence, current model bytes, a matching control and the review key. A timing correlation alone cannot authorize rollback.
* English and Russian instruction patterns are limited to selected memory and failure text. Contradictions require comparable structured claims with overlapping validity. These detectors cannot establish the truth of free-form prose.

## Review state and recovery

Recording rescans under the workspace file lock. Confirmation checks the source head and finding again. Repeating an identical observation is idempotent. Inspect the pattern count separately from occurrences and distinct runs. Review delay measures elapsed time to confirmation, including idle time.

Use `review --workspace . --id ID --operator reviewer --reason CODE --status dismissed --until UNIX_SECONDS` under the same command group for a time-limited dismissal (maximum 90 days). Resolution and reopening are explicit. Action states recommended, applied, failed and reverted record operator reports only. Recall expiry and model publication retain their own controls.

The hash-linked receipts under `.aetheris/incidents/receipts/` are authoritative locally. Operator and reason fields are hashed. Protect this directory and keep backups. A local chain alone cannot detect removal of its entire tail. Use `aetheris blackbox incidents rebuild --workspace .` to recreate the disposable SQLite projection. Set `AETHERIS_INCIDENT_OVERVIEW=1` for incident details in `aetheris doctor --overview --workspace . --json`. Recorded coverage describes the scan at observation time.

## What replay proves

Feature cases contain bounded data with a benign control. Legacy detectors also require the original verified local run. Replay checks detection and a separate behavior assertion. For budget cases this exercises the budget guard. A recommendation ceiling checks observer behavior only. Add a component-specific regression test before claiming an external fix.

The 39 development controls include 21 positives and 18 benign examples. They are unsuitable for estimating field precision. Freeze an independent benign holdout before tuning. Keep high-impact actions manual. The [sealed comparison](TRIALS.md) separately measures whether annotations improve repair outcomes.
