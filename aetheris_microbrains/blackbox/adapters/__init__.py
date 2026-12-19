"""Adapters that import external agent logs into Black Box events."""

from .hypervisor import HypervisorAdapter
from .aura import AuraAdapter
from .base import Adapter, ImportReport
from .microbrains import MicrobrainsAdapter
from .ouroboros import OuroborosAdapter
from .rsi import RSIAdapter

STAGED_ADAPTERS = {"hypervisor": HypervisorAdapter}

ADAPTERS: dict[str, type] = {
    "ouroboros": OuroborosAdapter,
    "rsi": RSIAdapter,
    "microbrains": MicrobrainsAdapter,
    "aura": AuraAdapter,
}

__all__ = [
    "ADAPTERS",
    "STAGED_ADAPTERS",
    "HypervisorAdapter",
    "Adapter",
    "AuraAdapter",
    "ImportReport",
    "MicrobrainsAdapter",
    "OuroborosAdapter",
    "RSIAdapter",
]
