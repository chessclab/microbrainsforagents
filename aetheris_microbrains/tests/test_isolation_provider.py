"""Tests for the explicit runtime-isolation provider interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet

import pytest

from aetheris_microbrains.core.isolation_provider import (
    IsolationCapabilities,
    IsolationSelectionError,
    NullIsolationProvider,
    OsSandboxProvider,
    isolation_report,
    select_provider,
)


@dataclass
class _FakeProvider:
    name: str
    caps: FrozenSet[str]
    is_available: bool = True

    def available(self) -> bool:
        return self.is_available

    def capabilities(self) -> IsolationCapabilities:
        return IsolationCapabilities(self.caps)

    def describe(self):
        return {"name": self.name}


def test_capability_validation():
    caps = IsolationCapabilities(frozenset({"filesystem_containment", "seccomp"}))
    assert caps.has("seccomp") is True
    assert caps.missing(["seccomp", "network_denial"]) == frozenset({"network_denial"})
    with pytest.raises(ValueError):
        IsolationCapabilities(frozenset({"teleportation"}))


def test_select_provider_is_fail_closed():
    weak = _FakeProvider("weak", frozenset({"filesystem_containment"}))
    strong = _FakeProvider("strong", frozenset({"filesystem_containment", "network_denial"}))
    assert select_provider([weak, strong], ["filesystem_containment"]).name == "weak"
    assert select_provider([weak, strong], ["network_denial"]).name == "strong"
    with pytest.raises(IsolationSelectionError):
        select_provider([weak], ["network_denial"])
    with pytest.raises(IsolationSelectionError):
        select_provider([_FakeProvider("down", frozenset({"seccomp"}), is_available=False)], ["seccomp"])
    with pytest.raises(ValueError):
        select_provider([weak], ["warp_drive"])


def test_null_provider_only_satisfies_empty_requirements():
    null = NullIsolationProvider()
    assert select_provider([null], []).name == "none"
    with pytest.raises(IsolationSelectionError):
        select_provider([null], ["filesystem_containment"])
    assert null.describe()["capabilities"] == []


def test_os_sandbox_provider_reports_reality():
    import sys

    provider = OsSandboxProvider(mode="none")
    assert provider.available() is False
    assert provider.capabilities().names == frozenset()

    auto = OsSandboxProvider(mode="auto")
    # Environment-dependent: never claim anything the backend does not enforce.
    expected_cap = "job_object" if (sys.platform == "win32" and auto.describe()["backend"] == "aetheris-gate") else "filesystem_containment"
    if auto.available():
        assert auto.wrap("true") is not None
        assert auto.capabilities().has(expected_cap)
    report = isolation_report(auto, [expected_cap])
    assert report["provider"] == "os_sandbox"
    assert report["satisfied"] == auto.capabilities().has(expected_cap)
