"""Tests for entry-point reachability in scripts/dead_modules_lint.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_lint_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "dead_modules_lint.py"
    spec = importlib.util.spec_from_file_location("dead_modules_lint", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dead_modules_lint"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dead_modules_lint_synthetic_reachability(tmp_path):
    lint = _load_lint_module()
    pkg = tmp_path / "aetheris_microbrains"
    (pkg / "experimental").mkdir(parents=True)
    (pkg / "tests").mkdir(parents=True)
    (tmp_path / "examples").mkdir(parents=True)

    (tmp_path / "pyproject.toml").write_text(
        '[project.scripts]\naetheris = "aetheris_microbrains.cli:main"\n',
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "cli.py").write_text("from . import live_dep\n", encoding="utf-8")
    (pkg / "live_dep.py").write_text("VALUE = 1\n", encoding="utf-8")
    (pkg / "demo_only_mod.py").write_text("DEMO = True\n", encoding="utf-8")
    (pkg / "test_only_mod.py").write_text("ONLY_TEST = True\n", encoding="utf-8")
    (pkg / "dead_leaf.py").write_text("from . import transitively_dead_child\n", encoding="utf-8")
    (pkg / "transitively_dead_child.py").write_text("DEAD = True\n", encoding="utf-8")
    (pkg / "experimental" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "experimental" / "exp_dead.py").write_text(
        "from . import exp_child\n", encoding="utf-8"
    )
    (pkg / "experimental" / "exp_child.py").write_text("EXP = True\n", encoding="utf-8")
    (tmp_path / "examples" / "demo.py").write_text(
        "from aetheris_microbrains import demo_only_mod\n", encoding="utf-8"
    )
    (pkg / "tests" / "test_x.py").write_text(
        "from aetheris_microbrains import test_only_mod\n", encoding="utf-8"
    )

    rep = lint.scan(pkg, include_experimental=True)
    assert "aetheris_microbrains.cli" in rep["live"]
    assert "aetheris_microbrains.live_dep" in rep["live"]
    assert "aetheris_microbrains.demo_only_mod" in rep["demo_only"]
    assert "aetheris_microbrains.test_only_mod" in rep["test_only"]
    assert "aetheris_microbrains.dead_leaf" in rep["dead"]
    assert "aetheris_microbrains.transitively_dead_child" in rep["transitively_dead"]
    assert "aetheris_microbrains.experimental.exp_dead" in rep["dead"]
    assert "aetheris_microbrains.experimental.exp_child" in rep["transitively_dead"]

    # Non-experimental view hides experimental modules, while still treating
    # core modules imported only by experimental dead roots as transitively dead.
    rep_core = lint.scan(pkg, include_experimental=False)
    assert "aetheris_microbrains.experimental.exp_dead" not in rep_core["dead"]
    assert "aetheris_microbrains.experimental.exp_child" not in rep_core["transitively_dead"]


def test_dead_modules_lint_repo_surfaces_transitively_dead_cluster():
    lint = _load_lint_module()
    pkg_root = Path(__file__).resolve().parents[1]
    rep = lint.scan(pkg_root, include_experimental=True)
    assert "aetheris_microbrains.experimental.concentric_spiral_dag" in rep["dead"]
    assert (
        "aetheris_microbrains.experimental.sleep_wake_orchestrator"
        in rep["transitively_dead"]
    )
    assert "aetheris_microbrains.cli" in rep["live"]
    assert "aetheris_microbrains.core.safety_protocols" in rep["live"]
    assert "aetheris_microbrains.core.shielded_rl" in rep["live"]
    assert rep["counts"]["demo_only"] == 0
