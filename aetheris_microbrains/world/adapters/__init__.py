"""Environment adapters: one interface for every world we learn from."""

from .base import EnvironmentAdapter
from .toy import ToyLinearEnv, collect_episodes

__all__ = ["EnvironmentAdapter", "ToyLinearEnv", "collect_episodes"]
