"""Failure database: taxonomy, stable signatures and fix-attempt memory."""

from .db import FailureDB, FailureRecord, FixAttempt
from .taxonomy import DEFAULT_TAXONOMY, normalize_error, signature_of

__all__ = [
    "DEFAULT_TAXONOMY",
    "FailureDB",
    "FailureRecord",
    "FixAttempt",
    "normalize_error",
    "signature_of",
]
