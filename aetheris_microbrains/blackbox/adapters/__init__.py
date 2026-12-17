"""Adapters that import external agent logs into Black Box events."""

from .aura import AuraAdapter
from .base import Adapter, ImportReport
from .microbrains import MicrobrainsAdapter
from .ouroboros import OuroborosAdapter
from .rsi import RSIAdapter

ADAPTERS: dict[str, type] = {
    "ouroboros": OuroborosAdapter,
    "rsi": RSIAdapter,
    "microbrains": MicrobrainsAdapter,
    "aura": AuraAdapter,
}

__all__ = [
    "ADAPTERS",
    "Adapter",
    "AuraAdapter",
    "ImportReport",
    "MicrobrainsAdapter",
    "OuroborosAdapter",
    "RSIAdapter",
]
