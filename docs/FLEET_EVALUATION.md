# Measuring free-text specialist quality

The fleet has three experimental tasks. Each uses a small output vocabulary and
returns advice only. A task label never authorizes or executes a tool.

| Task | Packaged reference | Question |
|---|---|---|
| `tool_routing` | `neuro_tool_routing_v2` | Read a repository file, edit one, or search the web? |
| `error_classification` | `neuro_tool_failure_classifier` | Timeout, missing path, or permission problem? |
| `task_decomposer` | `neuro_task_decomposer` | Atomic, sequential, or parallel work? |

The third task predicts execution structure. It does not generate a task graph.
The classifier uses the shipped failure specialist's vocabulary. The optional
local `neuro_error_classifier_v2` has different labels and is excluded.

## Reproduce the comparison

Install the optional NumPy dependency with `pip install -e ".[router]"` from a checkout. All paths after `--workspace` select
a local ledger partition. Omit the option for the global partition.

```sh
aetheris models validate --bundled
aetheris lab --workspace . run tool_routing
aetheris lab --workspace . run error_classification
aetheris lab --workspace . run task_decomposer
aetheris lab --workspace . predict tool_routing "Please show the file" --mode fitted
aetheris lab --workspace . predict error_classification "файл не найден" --mode text
aetheris lab --workspace . reproduce RUN_ID
aetheris lab --workspace . compare RUN_ID OTHER_RUN_ID
aetheris models --workspace . metrics
```

Four predictors share the same held-out split.

* **raw** uses the shipped transformer and the ordinary explicit-domain input expansion.
* **expanded** adds normalized words, compound tokens and mapped input features to those weights.
* **fitted** builds a transient AnalyticalMicroTransformer for the task, using label-exclusive features observed in the training split. Up to eight matching features contribute weighted votes through the model's associative readout.
* **text** uses a nearest-example classifier with word and character features, structural flags and IDF weighting. It rejects ambiguous matches.

Both experimental predictors select a rejection threshold on the calibration split.
Their scores are vote strengths or cosine similarities. Calibration error is null
because neither score is a calibrated probability. The lab never publishes weights.
The identity includes the feature version, input fingerprints and model revisions.
Reproduction refuses changed inputs. P95 timing depends on the device and warmup.

### Development check

The [small bilingual fixture](../aetheris_microbrains/text_examples.json) contains
12 training, 6 calibration and 12 test rows per task. The following counts are
**correct / abstained / incorrect**. They are useful for regression testing only.
The fixture was inspected during development and is too small to establish production accuracy.

| Task | raw | expanded | fitted | text |
|---|---|---|---|---|
| Tool routing | 0 / 12 / 0 | 0 / 4 / 8 | 11 / 1 / 0 | 12 / 0 / 0 |
| Error classification | 0 / 12 / 0 | 0 / 6 / 6 | 11 / 1 / 0 | 11 / 1 / 0 |
| Task structure | 0 / 12 / 0 | 0 / 7 / 5 | 11 / 1 / 0 | 11 / 1 / 0 |

Lower abstention alone can make results worse. Inspect errors and class coverage
before changing routing. The three-class rubric deliberately omits many possible
actions. Unrelated requests can still match a feature and produce a wrong prediction.

## Check unsupported requests separately

Run `python scripts/evaluate_specialists.py` from the repository root to score
existing labelled examples from the SWE shadow benchmark, lifecycle tests and
CI step descriptions. The script reads literals without executing the source
fixtures. Only reading, editing and creating repository files map to supported
routes in this corpus. Local code search is outside the web search class.
All requests marked for escalation are expected to receive no recommendation.

The following results use `ngrams-v3`. Both fitted AMT and nearest-example
classification use the same bilingual action and diagnostic features. They
gave identical counts on these cases. No supported query received a wrong
label. The remaining supported queries were unanswered.

| Source | Correct / supported | False answers / unsupported |
|---|---:|---:|
| SWE development, RU and EN | 23 / 26 | 1 / 94 |
| SWE paraphrases and morphology | 4 / 8 | 1 / 32 |
| Lifecycle diagnostics | 3 / 3 | 0 / 4 |
| Manually classified CI steps | 2 / 4 | No unsupported examples |

These are repository regression cases. They cannot establish accuracy on live
traffic. Development examples informed the feature rules. The paraphrase set
contains only eight applicable requests and no positive web searches. The CI
steps cover only atomic and sequential tasks. The similar results of both
predictors do not establish an advantage for the transformer.

To check a separate UTF-8 JSONL corpus without writing outcomes or evaluation
metrics, run `aetheris lab challenge tool_routing challenge.jsonl`. Use a
training label for supported questions and JSON null for required abstention.

```json
{"text":"прочитай файл client.py","label":"tool_repo_read"}
{"text":"show git history","label":null}
```

The command rejects duplicate inputs and normalized overlap with any model
split. Missing labels and unknown label strings are errors. Rates are null
when the corresponding category is empty. The report includes only aggregate
counts, fingerprints and revisions. It cannot promote a model.

## Evaluate real observations

Use `--dataset path.json` with run, reproduce, predict or field to supply independent
splits in the same format as the fixture. The input format is JSON with task keys
and train, calibration and test arrays containing text and label strings.
Provide a separate UTF-8 JSONL field batch sorted by Unix timestamp, for example

```json
{"timestamp":1797300000,"text":"Can you inspect the current README file?","label":"tool_repo_read"}
{"timestamp":1797300001,"text":"Измени конфигурацию сборки проекта","label":"tool_repo_write"}
```

```sh
aetheris lab --workspace . field tool_routing observations.jsonl --mode fitted
aetheris lab --workspace . field tool_routing observations.jsonl --mode text
aetheris outcomes --workspace . summary
aetheris outcomes --workspace . retirement-review
```

The example shows the schema. Use actual independently labelled observations
for evidence. Keep repositories, time windows and near-duplicate requests
separate across splits. Include unrelated tasks, rare classes, bilingual queries
and mistakes. Exact normalized overlaps are rejected. The loader cannot detect
every paraphrase or establish how the data was collected.

Field reports include chronological halves, Wilson intervals and per-class
precision and recall keyed by SHA-256 of the label. Accuracy counts abstention
as a miss. Field records are deduplicated by revision and normalized input.
An already recorded example aborts the entire batch. The caller retains the
original data. SQLite contains fingerprints and aggregates, including event
times and model identifiers. Fingerprints can be linkable. Use non-sensitive
identifiers and protect the user state directory.

## Feedback, economics and routing

```sh
aetheris outcomes --workspace . record MODEL REVISION confirmed --task tool_routing --latency-ms 1.4 --avoided-retries 1 --estimated-tokens 250
aetheris economics --workspace . --since 7d
aetheris outcomes --workspace . prune --older-than 90d
aetheris workflow --workspace . edit --confirmed-next test
aetheris workflow --workspace . edit
aetheris council --workspace . "question" MODEL_A MODEL_B --label-space shared_task --task shared_task --budget 2 --latency-ms 10 --shadow
```

The outcome alternatives are `confirmed`, `wrong` and `abstained`. Provide
`--measured-tokens` only for independently measured savings. Global economics
also displays the hook ledger estimates separately. No automatic attribution
of savings to a specialist takes place. Pruning removes old outcome records
only. Workflow suggestions rank explicitly recorded transitions by count.

Council members must share label semantics. An explicit label space is a
caller assertion of compatibility. With a task, ranking uses smoothed accuracy
for the exact revision and a latency penalty from the last 30 days. Shadow
mode reports the ranking while keeping the original consultation order and
weights. The time budget is checked before each consultation and cannot
interrupt one in progress. Omitting the task keeps the existing consultation order.

## Lifecycle

The [review cycle guide](MIXBRAINS_RESULTS.md) covers the operator key, mandatory control cases, approval lifetime and interrupted publications. Shadow comparisons still work without an approval key.

```sh
aetheris models candidates
aetheris models lineage MODEL
aetheris models --workspace . shadow MODEL holdout.jsonl
aetheris models --workspace . review MODEL holdout.jsonl
aetheris models --workspace . approve MODEL holdout.jsonl --review-id ID --operator OP --scope promotion
aetheris models --workspace . approve MODEL holdout.jsonl --review-id ID --operator OP --scope release
aetheris models --workspace . promote MODEL REVISION holdout.jsonl
aetheris models publication MODEL
aetheris models rollback MODEL PREVIOUS_REVISION --expected ACTIVE_REVISION
aetheris models retire MODEL
aetheris models restore MODEL
```

The existing learning pipeline stages candidates in the writable user store.
Shadow evaluation uses text/label JSONL and never activates the candidate.
The CLI promotion command rechecks the revision and the holdout. Its initial
heuristics require at least 100 inputs, all distinct and nonempty after candidate
tokenization, separated accuracy intervals,
calibration error at most 0.05, and the SDK accuracy, abstention and latency
checks. Treat these thresholds as engineering defaults. A caller must still
ensure independent holdout provenance. A retired model remains available for
inspection and recovery. Retirement applies to local advisory discovery,
the nursery and lab commands, not to direct low-level file access. The review
command flags revisions with at least 30 observations in a task and accuracy
below 40% or abstention above 80%. It never retires anything automatically.

The release inventory contains 41 tracked model pairs and two auxiliary
metadata files. CI checks the files against `bundled_models.json` and checks
wheel contents. The runtime ignores local manifests in the bundled directory.
Store new training output under `AETHERIS_STATE_DIR`. For an intentional release,
review the staged model pairs and run `python scripts/check_bundled_models.py --write`,
then review the index diff. A checksum inventory is not a signature.

## Operations

```sh
aetheris hosts matrix
aetheris hosts validate
aetheris hosts detect
aetheris hosts --workspace . self-test codex
aetheris hosts --workspace . install codex
aetheris hosts --workspace . uninstall codex
aetheris audit --rotated --indexed --since 7d --host codex --json
aetheris audit --brain MODEL --session SESSION --compare-revisions
aetheris audit --since 24h --export selected.json
aetheris audit --since 24h --replay
aetheris studio --workspace . --overwrite
```

Managed installation is available for the eleven single-file adapters marked
`managed` in the matrix. It uses shadow mode where supported, refuses existing
files, and removes only an unchanged file matching a local receipt. Native SDK,
plugin and multi-file installations retain their host-specific lifecycle.
The Antigravity self-test expects an installed plugin.

Journal filters match fields present in the event. Numeric rotations are read
oldest first. The optional index stores hashed selectors, timestamps and file
offsets. Export writes the selected records to a new file, which can include
sensitive metadata. Replay uses the existing offline decision replay engine.
Filtering does not establish journal chain integrity.

The local stdio MCP server exposes model info, consultation, council, experimental
explanation, evaluation summaries and aggregate workspace health. The outcome
writer additionally requires `enable_local_tools`. HTTP and remote profiles
do not expose the new tools. Studio continues to generate static HTML.
