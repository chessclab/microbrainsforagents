"""Tests for the epistemic lifecycle knowledge store."""

from __future__ import annotations

import pytest

from aetheris_microbrains.core.epistemic_lifecycle import (
    EpistemicError,
    EpistemicState,
    KnowledgeObject,
    KnowledgeStore,
)


def _obj(object_id, deps=(), evidence=()):
    return KnowledgeObject(
        object_id,
        f"statement {object_id}",
        depends_on=frozenset(deps),
        evidence_refs=tuple(evidence),
    )


def test_transition_lifecycle():
    store = KnowledgeStore((_obj("a"),))
    store.transition("a", EpistemicState.HYPOTHESIS)
    store.transition("a", EpistemicState.INFERENCE)
    store.transition("a", EpistemicState.VERIFIED, evidence_refs=("bench-1",))
    obj = store.get("a")
    assert obj.state is EpistemicState.VERIFIED
    assert obj.evidence_refs == ("bench-1",)
    assert obj.revision == 3


def test_illegal_transitions_rejected():
    store = KnowledgeStore((_obj("a"),))
    with pytest.raises(EpistemicError):
        store.transition("a", EpistemicState.VERIFIED)
    with pytest.raises(EpistemicError):
        store.transition("a", EpistemicState.INFERENCE)
    store.contradict("a")
    with pytest.raises(EpistemicError):
        store.transition("a", EpistemicState.HYPOTHESIS)


def test_verify_requires_support():
    store = KnowledgeStore((_obj("a"),))
    store.transition("a", EpistemicState.EVIDENCE)
    with pytest.raises(EpistemicError):
        store.transition("a", EpistemicState.VERIFIED)

    store = KnowledgeStore((_obj("ev", evidence=("ref-1",)),))
    store.transition("ev", EpistemicState.EVIDENCE)
    store.add(_obj("claim", deps=("ev",)))
    store.transition("claim", EpistemicState.HYPOTHESIS)
    store.transition("claim", EpistemicState.INFERENCE)
    store.transition("claim", EpistemicState.VERIFIED)  # supported by the evidence ancestor
    assert store.get("claim").state is EpistemicState.VERIFIED


def test_contradiction_marks_dependents_stale():
    store = KnowledgeStore((_obj("base"),))
    store.add(_obj("mid", deps=("base",)))
    store.add(_obj("top", deps=("mid",)))
    store.contradict("base")
    assert store.pending_reevaluation() == ["mid", "top"]
    assert store.summary()["contradictions"] == ["base"]

    store.reopen("mid")
    assert store.get("mid").state is EpistemicState.CLAIM
    assert "mid" not in store.pending_reevaluation()
    assert "top" in store.pending_reevaluation()


def test_graph_validation():
    with pytest.raises(EpistemicError):
        KnowledgeStore((_obj("a"), _obj("a")))
    with pytest.raises(EpistemicError):
        KnowledgeStore((_obj("a", deps=("ghost",)),))
    with pytest.raises(EpistemicError):
        KnowledgeStore((_obj("a", deps=("b",)), _obj("b", deps=("a",))))


def test_assurance_export_reflects_state():
    store = KnowledgeStore((_obj("ok", evidence=("e1",)), _obj("bad")))
    store.transition("ok", EpistemicState.EVIDENCE)
    store.transition("ok", EpistemicState.VERIFIED)
    store.contradict("bad")
    case = store.to_assurance_case()
    assert case.check()["root_status"] == "gap"
    statuses = {n.node_id: n.status for n in case.nodes()}
    assert statuses["K-root"] == "gap"
    data = store.to_dict()
    assert data["schema"] == "aetheris-epistemic-store/v1"
    assert data["summary"]["by_state"] == {"contradiction": 1, "verified": 1}
