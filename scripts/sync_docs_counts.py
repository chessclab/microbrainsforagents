"""Check or rewrite core/lab module counts in the docs from the manifest.

The manifest in ``aetheris_microbrains/core/packaging_manifest.py`` is the
single source of truth. This script regenerates every documented count form so
drift like ``126 vs 131`` cannot survive a review.

Usage:
    python scripts/sync_docs_counts.py           # check (exit 1 when stale)
    python scripts/sync_docs_counts.py --write   # rewrite README.md/WHITEPAPER.md
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Pattern, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    # The lint job runs this without installing the package.
    sys.path.insert(0, str(_REPO_ROOT))

from aetheris_microbrains.core.packaging_manifest import (  # noqa: E402
    CORE_SECURITY_MODULES,
    LAB_RESEARCH_MODULES,
)

DOCS = ("README.md", "WHITEPAPER.md")


def _patterns(core: int, lab: int) -> List[Tuple[Pattern[str], str]]:
    return [
        (re.compile(r"`\d+` core / `\d+` lab"), f"`{core}` core / `{lab}` lab"),
        (re.compile(r"`\d+` modules, `\d+` isolated lab modules"), f"`{core}` modules, `{lab}` isolated lab modules"),
        (re.compile(r"\b\d+ core / \d+ lab\b"), f"{core} core / {lab} lab"),
        (re.compile(r"core_modules=\d+"), f"core_modules={core}"),
        (re.compile(r"lab_modules=\d+"), f"lab_modules={lab}"),
        (re.compile(r"\b\d+ core security modules\b"), f"{core} core security modules"),
        (re.compile(r"\b\d+ security core modules\b"), f"{core} security core modules"),
        (re.compile(r"\b\d+ Core Security Modules\b"), f"{core} Core Security Modules"),
        (re.compile(r"\b\d+ security modules\b"), f"{core} security modules"),
        (re.compile(r"\b\d+ Stdlib Core Modules\b"), f"{core} Stdlib Core Modules"),
        (re.compile(r"\b\d+ core modules\b"), f"{core} core modules"),
        (re.compile(r"\(Layers 0, 1, 3\s*[-\u2013\u2014]\s*\d+ modules\)"), f"(Layers 0, 1, 3 - {core} modules)"),
        (re.compile(r"\b\d+ Lab/Research Modules\b"), f"{lab} Lab/Research Modules"),
        (re.compile(r"\b\d+ isolated lab modules\b"), f"{lab} isolated lab modules"),
        (re.compile(r"\b\d+ lab modules\b"), f"{lab} lab modules"),
        (re.compile(r"\(\d+ modules with zero"), f"({core} modules with zero"),
        (re.compile(r"\b\d+-module\b"), f"{core}-module"),
        (re.compile(r"\b\d+-mod\b"), f"{core}-mod"),
    ]


def sync_text(text: str, patterns: List[Tuple[Pattern[str], str]]) -> Tuple[str, List[str]]:
    changes: List[str] = []
    for pattern, replacement in patterns:
        def _sub(match: re.Match[str], replacement: str = replacement) -> str:
            if match.group(0) != replacement:
                changes.append(f"{match.group(0)!r} -> {replacement!r}")
            return replacement
        text = pattern.sub(_sub, text)
    return text, changes


def build_evidence_registry(repo: Path) -> Dict[str, Any]:
    """Build machine-readable evidence registry tying doc counts and formal checks to HEAD."""
    core, lab = len(CORE_SECURITY_MODULES), len(LAB_RESEARCH_MODULES)
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()
    except Exception:
        sha = "unknown"
    tla_specs = sorted(p.name for p in (repo / "spec").glob("*.tla")) if (repo / "spec").is_dir() else []
    kani_count = 0
    for rs_path in (repo / "rust" / "aetheris-rt-core" / "src").glob("*.rs") if (repo / "rust" / "aetheris-rt-core" / "src").is_dir() else ():
        kani_count += rs_path.read_text(encoding="utf-8", errors="replace").count("#[kani::proof]")
    return {
        "schema": "aetheris-evidence-registry/v1",
        "generated_at_unix": round(time.time(), 3),
        "commit_sha": sha,
        "core_modules": core,
        "lab_modules": lab,
        "tla_specs": tla_specs,
        "kani_harnesses_total": kani_count,
        "platform": sys.platform,
        "python_version": platform.python_version(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="Rewrite the documents instead of checking")
    ap.add_argument("--emit-evidence", default=None, metavar="FILE", help="Write evidence registry JSON to FILE")
    args = ap.parse_args(argv)
    core, lab = len(CORE_SECURITY_MODULES), len(LAB_RESEARCH_MODULES)
    patterns = _patterns(core, lab)
    repo = Path(__file__).resolve().parents[1]
    if args.emit_evidence:
        ev = build_evidence_registry(repo)
        out_path = Path(args.emit_evidence)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(f"wrote evidence registry to {out_path}")
    stale = False
    for name in DOCS:
        path = repo / name
        if not path.is_file():
            continue
        original = path.read_text(encoding="utf-8")
        updated, changes = sync_text(original, patterns)
        if changes:
            stale = True
            print(f"{name}: {len(changes)} stale count reference(s)")
            for change in changes[:20]:
                print(f"  {change}")
            if args.write:
                path.write_text(updated, encoding="utf-8")
                print(f"  rewritten {name}")
    if not stale:
        print(f"docs counts are in sync ({core} core / {lab} lab)")
        return 0
    return 0 if args.write else 1


if __name__ == "__main__":
    raise SystemExit(main())
