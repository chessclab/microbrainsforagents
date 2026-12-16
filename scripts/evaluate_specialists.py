"""Cross-check specialist predictions on existing repository fixtures, without recording outcomes."""

import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aetheris_microbrains.text_lab import challenge  # noqa: E402

TESTS = ROOT / "aetheris_microbrains/tests"
ROUTES = {
    "read_file": "tool_repo_read",
    "edit_file": "tool_repo_write",
    "create_file": "tool_repo_write",
}
ERRORS = {
    "timeout": "failure_recoverable_by_retry",
    "permission": "suki_class_permission",
    "not_found": "failure_requires_path_correction",
}


def routing():
    """Extract literals without importing the benchmark or executing its contents."""
    tree = ast.parse((TESTS / "test_colony_swe_shadow.py").read_text("utf8"))
    groups = {"development": [], "paraphrases": []}
    split = {
        "BENCHMARK_QUERIES_RU": "development",
        "BENCHMARK_QUERIES_EN": "development",
        "HELD_OUT_PARAPHRASED_QUERIES": "paraphrases",
        "FROZEN_UNSEEN_MORPH_QUERIES": "paraphrases",
    }
    for node in tree.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        if node.target.id in split:
            for item in ast.literal_eval(node.value):
                label = None if item["requires_escalation"] else ROUTES.get(item["target"])
                groups[split[node.target.id]].append(dict(text=item["query"], label=label))
    return groups


def errors():
    tree = ast.parse((TESTS / "test_phase1_lifecycle_and_aci.py").read_text("utf8"))
    case = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "test_outcome_classifier_categories"
    )
    samples = next(
        n.value
        for n in case.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "samples"
    )
    for payload, category, _ in ast.literal_eval(samples):
        text = next(payload[k] for k in ("stderr", "error_message", "error") if k in payload)
        yield dict(text=text, label=ERRORS.get(category))


def tasks():
    # A single CI invocation is one task. Only named steps with explicit ordering
    # are used for the sequential examples. Do not infer independence from "and".
    labels = {
        "Install ruff": "task_atomic_execution",
        "Run full test suite on Windows": "task_atomic_execution",
        "Install hooks, then run installer self-test and doctor check": "strictly_sequential_execution",
        "Install wheel and native shim in fresh venv, then verify Python + native runtime": "strictly_sequential_execution",
    }
    names = {
        line.strip().removeprefix("- name: ")
        for workflow in ("ci", "release-wheels")
        for line in (ROOT / ".github/workflows" / (workflow + ".yml"))
        .read_text("utf8")
        .splitlines()
        if line.strip().startswith("- name: ")
    }
    if not labels.keys() <= names:
        raise ValueError("CI steps changed. Review the manual labels.")
    return [dict(text=k, label=v) for k, v in labels.items()]


def main():
    groups = routing()
    result = {key: challenge("tool_routing", rows) for key, rows in groups.items()}
    result["diagnostics"] = challenge("error_classification", errors())
    result["ci_steps"] = challenge("task_decomposer", tasks())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
