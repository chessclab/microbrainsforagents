"""Import smoke tests for experimental / orphaned modules.

These modules are deliberately outside the security decision path, but
"outside the decision path" must not mean "silently rots".  Importing each one
catches syntax errors, removed symbols and optional-dependency regressions.

``core/plasticity_cycle.py`` is included even though static import graphs miss
it: it is reachable through the package's lazy export
(``mb.get_plasticity_scheduler``) and is exercised by the Ouroboros tests.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

_PKG = Path(__file__).resolve().parents[1]

_EXPERIMENTAL = [
    f"aetheris_microbrains.experimental.{p.stem}"
    for p in sorted((_PKG / "experimental").glob("*.py"))
    if p.stem != "__init__"
]

_ORPHANED_CORE = [
    "aetheris_microbrains.core.brain_merger",
    "aetheris_microbrains.core.brain_plasticity_updater",
    "aetheris_microbrains.core.dendritic_tree_microbrain",
    "aetheris_microbrains.core.hyperdimensional_vsa_engine",
    "aetheris_microbrains.core.mone_fast_weight_memory",
    "aetheris_microbrains.core.morphogenetic_synaptogenesis",
    "aetheris_microbrains.core.vsa_algebraic_attention",
    "aetheris_microbrains.core.plasticity_cycle",
]

_TOOLS = [
    "aetheris_microbrains.tools.conformal_collector",
    "aetheris_microbrains.tools.microbrain_lab",
    "aetheris_microbrains.tools.neuro_brain_incubator",
    "aetheris_microbrains.tools.neuro_route",
    "aetheris_microbrains.tools.wsp_tensor_surgeon",
]

_ALL = _EXPERIMENTAL + _ORPHANED_CORE + _TOOLS


def test_smoke_list_is_not_empty():
    # Guard against a glob that silently stops matching after a move/rename.
    assert len(_EXPERIMENTAL) >= 18
    assert len(_ALL) >= 30


@pytest.mark.parametrize("module", _ALL, ids=[m.rsplit(".", 1)[-1] for m in _ALL])
def test_module_imports(module: str):
    mod = importlib.import_module(module)
    assert mod is not None


def test_decorative_values_use_illustrative_naming():
    import pytest
    from aetheris_microbrains.experimental.auto_dreamer_consolidator import MemoryNote

    note = MemoryNote(
        note_id="n", category="c", target_component="t", rule_or_trap="r", supporting_evidence_count=1,
    )
    payload = note.to_dict()
    assert "not_telemetry_salience" in payload
    assert "salience" not in payload
    with pytest.raises(ValueError, match="not_telemetry_salience"):
        MemoryNote(
            note_id="n", category="c", target_component="t", rule_or_trap="r",
            supporting_evidence_count=1, not_telemetry_salience=0.42,
        )
