"""Epistemic lifecycle: knowledge objects with dependencies and invalidation.

A :class:`KnowledgeObject` moves through explicit states instead of being an
untyped assertion::

    claim -> hypothesis -> inference -> verified
    claim/hypothesis -> evidence -> verified
    any state -> contradiction

``verified`` is only reachable with support: the object must reference
evidence directly or depend (transitively) on an ``evidence``/``verified``
object.  When an object becomes a ``contradiction`` every dependent conclusion
is marked *stale* for re-evaluation - a verified dependent is not silently
trusted once its premise is contradicted.  ``reopen`` moves a stale object
back to ``claim`` for another pass.

The store can export an assurance-case view so the same knowledge base feeds
the existing GSN argument instead of a parallel representation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Dict, FrozenSet, Iterable, List, Tuple

from .assurance_case import AssuranceCase, AssuranceNode


def _aggregate(statuses: Iterable[str]) -> str:
    values = list(statuses)
    if not values:
        return "gap"
    if "gap" in values:
        return "gap"
    if "partial" in values:
        return "partial"
    return "supported"


class EpistemicError(ValueError):
    """Invalid knowledge operation (unknown object, illegal transition, ...)."""


class EpistemicState(str, Enum):
    CLAIM = "claim"
    HYPOTHESIS = "hypothesis"
    INFERENCE = "inference"
    EVIDENCE = "evidence"
    VERIFIED = "verified"
    CONTRADICTION = "contradiction"


_ALLOWED: Dict[EpistemicState, FrozenSet[EpistemicState]] = {
    EpistemicState.CLAIM: frozenset(
        {EpistemicState.HYPOTHESIS, EpistemicState.EVIDENCE, EpistemicState.CONTRADICTION}
    ),
    EpistemicState.HYPOTHESIS: frozenset(
        {EpistemicState.INFERENCE, EpistemicState.EVIDENCE, EpistemicState.CONTRADICTION}
    ),
    EpistemicState.INFERENCE: frozenset({EpistemicState.VERIFIED, EpistemicState.CONTRADICTION}),
    EpistemicState.EVIDENCE: frozenset({EpistemicState.VERIFIED, EpistemicState.CONTRADICTION}),
    EpistemicState.VERIFIED: frozenset({EpistemicState.CONTRADICTION}),
    EpistemicState.CONTRADICTION: frozenset(),
}
_SUPPORTING = frozenset({EpistemicState.EVIDENCE, EpistemicState.VERIFIED})


@dataclass(frozen=True)
class KnowledgeObject:
    """One statement with its epistemic state, support and dependencies."""

    object_id: str
    statement: str
    state: EpistemicState = EpistemicState.CLAIM
    evidence_refs: Tuple[str, ...] = ()
    depends_on: FrozenSet[str] = frozenset()
    revision: int = 0
    stale: bool = False

    def __post_init__(self) -> None:
        if not str(self.object_id).strip():
            raise EpistemicError("object_id must be non-empty")
        if not isinstance(self.state, EpistemicState):
            object.__setattr__(self, "state", EpistemicState(str(self.state)))
        object.__setattr__(self, "evidence_refs", tuple(str(e) for e in self.evidence_refs))
        object.__setattr__(self, "depends_on", frozenset(str(d) for d in self.depends_on))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "statement": self.statement,
            "state": self.state.value,
            "evidence_refs": list(self.evidence_refs),
            "depends_on": sorted(self.depends_on),
            "revision": self.revision,
            "stale": self.stale,
        }


class KnowledgeStore:
    """Mutable knowledge graph with transition rules and stale propagation."""

    def __init__(self, objects: Iterable[KnowledgeObject] = ()):
        self._objects: Dict[str, KnowledgeObject] = {}
        for obj in objects:
            self.add(obj)

    # -- graph ---------------------------------------------------------
    def add(self, obj: KnowledgeObject) -> None:
        if obj.object_id in self._objects:
            raise EpistemicError(f"duplicate object {obj.object_id!r}")
        unknown = sorted(obj.depends_on - self._objects.keys())
        if unknown:
            raise EpistemicError(f"{obj.object_id!r} depends on unknown objects: {unknown}")
        self._objects[obj.object_id] = obj
        self._ancestor_map()  # rejects cycles

    def get(self, object_id: str) -> KnowledgeObject:
        try:
            return self._objects[object_id]
        except KeyError:
            raise EpistemicError(f"unknown object {object_id!r}") from None

    def objects(self) -> List[KnowledgeObject]:
        return [self._objects[k] for k in sorted(self._objects)]

    def _ancestor_map(self) -> Dict[str, FrozenSet[str]]:
        remaining = {oid: set(o.depends_on) for oid, o in self._objects.items()}
        order: List[str] = []
        while remaining:
            ready = sorted(oid for oid, deps in remaining.items() if not deps)
            if not ready:
                raise EpistemicError(f"dependency cycle involving: {sorted(remaining)}")
            for oid in ready:
                order.append(oid)
                remaining.pop(oid)
            for deps in remaining.values():
                deps.difference_update(ready)
        ancestors: Dict[str, FrozenSet[str]] = {}
        for oid in order:
            acc = set(self._objects[oid].depends_on)
            for dep in self._objects[oid].depends_on:
                acc |= ancestors[dep]
            ancestors[oid] = frozenset(acc)
        return ancestors

    def dependents(self, object_id: str) -> List[str]:
        """Transitive dependents, sorted."""
        self.get(object_id)
        found = set()
        frontier = [object_id]
        while frontier:
            current = frontier.pop()
            for oid, obj in self._objects.items():
                if current in obj.depends_on and oid not in found:
                    found.add(oid)
                    frontier.append(oid)
        return sorted(found)

    # -- lifecycle -----------------------------------------------------
    def transition(
        self,
        object_id: str,
        new_state: EpistemicState,
        *,
        evidence_refs: Tuple[str, ...] = (),
    ) -> KnowledgeObject:
        obj = self.get(object_id)
        if not isinstance(new_state, EpistemicState):
            new_state = EpistemicState(str(new_state))
        if new_state not in _ALLOWED[obj.state]:
            raise EpistemicError(f"illegal transition {obj.state.value} -> {new_state.value} for {object_id!r}")
        refs = tuple(dict.fromkeys(obj.evidence_refs + tuple(str(e) for e in evidence_refs)))
        if new_state is EpistemicState.VERIFIED:
            supported = bool(refs) or any(
                self._objects[a].state in _SUPPORTING for a in self._ancestor_map()[object_id]
            )
            if not supported:
                raise EpistemicError(f"cannot verify {object_id!r} without evidence or an evidence ancestor")
        updated = replace(obj, state=new_state, evidence_refs=refs, revision=obj.revision + 1, stale=False)
        self._objects[object_id] = updated
        if new_state is EpistemicState.CONTRADICTION:
            for dependent in self.dependents(object_id):
                self._objects[dependent] = replace(self._objects[dependent], stale=True)
        return updated

    def contradict(self, object_id: str) -> KnowledgeObject:
        return self.transition(object_id, EpistemicState.CONTRADICTION)

    def reopen(self, object_id: str) -> KnowledgeObject:
        """Return a stale object to ``claim`` for another evaluation pass."""
        obj = self.get(object_id)
        if not obj.stale:
            raise EpistemicError(f"{object_id!r} is not stale")
        updated = replace(obj, state=EpistemicState.CLAIM, stale=False, revision=obj.revision + 1)
        self._objects[object_id] = updated
        return updated

    def pending_reevaluation(self) -> List[str]:
        return sorted(oid for oid, obj in self._objects.items() if obj.stale)

    def summary(self) -> Dict[str, Any]:
        by_state: Dict[str, int] = {}
        for obj in self._objects.values():
            by_state[obj.state.value] = by_state.get(obj.state.value, 0) + 1
        return {
            "total": len(self._objects),
            "by_state": dict(sorted(by_state.items())),
            "stale": self.pending_reevaluation(),
            "contradictions": sorted(
                oid for oid, obj in self._objects.items() if obj.state is EpistemicState.CONTRADICTION
            ),
        }

    # -- views ---------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-epistemic-store/v1",
            "objects": [obj.to_dict() for obj in self.objects()],
            "summary": self.summary(),
        }

    def to_assurance_case(self, system_name: str = "Aetheris Microbrains") -> AssuranceCase:
        """Export the knowledge base as a GSN argument draft."""
        children: List[AssuranceNode] = []
        for idx, obj in enumerate(self.objects()):
            if obj.state is EpistemicState.CONTRADICTION:
                status = "gap"
            elif obj.state is EpistemicState.VERIFIED and not obj.stale:
                status = "supported"
            else:
                status = "partial"
            solutions: Tuple[AssuranceNode, ...] = tuple(
                AssuranceNode(
                    f"Ke{idx}_{j}", "solution", f"Evidence {ref}",
                    status="supported", evidence_ref=ref,
                )
                for j, ref in enumerate(obj.evidence_refs)
            )
            if not solutions:
                solutions = (
                    AssuranceNode(f"Ke{idx}_none", "solution", "No evidence recorded", status="gap"),
                )
            children.append(
                AssuranceNode(
                    f"Kn{idx}",
                    "goal",
                    f"{obj.object_id}: {obj.statement} [{obj.state.value}{', stale' if obj.stale else ''}]",
                    status=status,
                    children=solutions,
                )
            )
        root = AssuranceNode(
            "K-root",
            "goal",
            f"{system_name} knowledge base is coherent",
            status=_aggregate(c.status for c in children),
            children=tuple(children),
        )
        return AssuranceCase(root=root, system_name=system_name)


__all__ = [
    "EpistemicError",
    "EpistemicState",
    "KnowledgeObject",
    "KnowledgeStore",
]
