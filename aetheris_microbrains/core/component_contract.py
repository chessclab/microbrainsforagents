"""Assume/guarantee contracts for composing safety components.

Each component declares what it ``assumes`` about its inputs/environment and
what it ``guarantees`` on its outputs.  A :class:`ContractBook` composes a
selected set in parallel: composition succeeds only when every assumption is
discharged by the environment or by another selected component's guarantee.

This turns "the stack is wired" from a docstring claim into a checked property:
:func:`aetheris_microbrains.core.robotics_runtime_factory.build_hardened_stack`
refuses to assemble a stack whose contracts do not compose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple


class ContractCompositionError(RuntimeError):
    """Raised when component assumptions cannot be discharged."""


@dataclass(frozen=True)
class Contract:
    """One component's assumptions and guarantees (names are free-form tags)."""

    name: str
    assumptions: FrozenSet[str] = frozenset()
    guarantees: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("contract name must be non-empty")
        object.__setattr__(self, "name", str(self.name).strip())
        object.__setattr__(self, "assumptions", frozenset(str(a) for a in self.assumptions))
        object.__setattr__(self, "guarantees", frozenset(str(g) for g in self.guarantees))
        if self.assumptions & self.guarantees:
            raise ValueError("a contract cannot assume what it guarantees")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "assumptions": sorted(self.assumptions),
            "guarantees": sorted(self.guarantees),
        }


@dataclass
class ContractBook:
    """Registry of component contracts plus the environment's guarantees."""

    environment: Set[str] = field(default_factory=set)
    components: Dict[str, Contract] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.environment = {str(e) for e in self.environment}

    def register(self, contract: Contract) -> Contract:
        if contract.name in self.components:
            raise ValueError(f"duplicate contract name: {contract.name}")
        self.components[contract.name] = contract
        return contract

    def _provided(self, selected: Iterable[Contract]) -> Set[str]:
        """Compute grounded guarantees via inductive fixpoint from environment assumptions."""
        available = set(self.environment)
        remaining = list(selected)
        while remaining:
            next_remaining: List[Contract] = []
            progressed = False
            for contract in remaining:
                if set(contract.assumptions) <= available:
                    available |= set(contract.guarantees)
                    progressed = True
                else:
                    next_remaining.append(contract)
            if not progressed:
                break
            remaining = next_remaining
        return available

    def missing_assumptions(self, names: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:
        """Map component name -> undischarged assumptions (empty when composed)."""
        if names is None:
            selected = list(self.components.values())
        else:
            selected = []
            for name in names:
                if name not in self.components:
                    raise KeyError(f"unknown contract: {name}")
                selected.append(self.components[name])
        provided = self._provided(selected)
        missing: Dict[str, List[str]] = {}
        for contract in selected:
            gap = sorted(set(contract.assumptions) - provided)
            if gap:
                missing[contract.name] = gap
        return missing

    def check(self, names: Optional[Iterable[str]] = None) -> Tuple[bool, Dict[str, List[str]]]:
        missing = self.missing_assumptions(names)
        return (not missing, missing)

    def require_composed(self, names: Optional[Iterable[str]] = None) -> None:
        ok, missing = self.check(names)
        if not ok:
            details = "; ".join(f"{comp} <- {', '.join(gaps)}" for comp, gaps in sorted(missing.items()))
            raise ContractCompositionError(f"undischarged assumptions: {details}")

    def to_dict(self, names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        ok, missing = self.check(names)
        return {
            "ok": ok,
            "environment": sorted(self.environment),
            "components": {k: v.to_dict() for k, v in sorted(self.components.items())},
            "missing_assumptions": missing,
        }
