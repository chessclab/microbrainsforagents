"""Failure taxonomy, volatile-noise normalization and stable signatures.

A failure signature must identify the *class* of failure, not one occurrence:
two tracebacks that differ only in timestamps, temp paths, object ids or line
numbers are the same dead end and must hash to the same signature.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from ..events import canonical_json, sha256_text

DEFAULT_TAXONOMY: tuple[str, ...] = (
    "regression",
    "timeout",
    "crash",
    "reward_hack",
    "hallucinated_fix",
    "flaky",
    "security",
    "resource",
    "unknown",
)

# Markers substituted for volatile fragments. Keeping a marker (instead of
# deleting the fragment) preserves the shape of the message, so
# "timeout after <n>s" stays distinguishable from "timeout without budget".
_TS = "<ts>"
_UUID = "<uuid>"
_ADDR = "<addr>"
_HEX = "<hex>"
_IP = "<ip>"
_NUM = "<n>"

# Ordered most-specific first; normalize_error applies them in this order.
_ISO_DATETIME = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
# Paths run before ids so a hex-looking directory or file stem is replaced as a
# path (keeping the basename) rather than chopped into placeholders.
_QUOTED_WIN_PATH = re.compile(r"([\"'])([A-Za-z]:[\\/][^\"'\r\n]*)\1")
_QUOTED_POSIX_PATH = re.compile(r"([\"'])(/[^\"'\r\n]*)\1")
_WIN_PATH = re.compile(r"(?<!\w)[A-Za-z]:[\\/][^\s\"'|?*:]*")
_UNC_PATH = re.compile(r"\\\\[^\s\"'|?*]+")
_POSIX_PATH = re.compile(r"(?<![\w:/])/(?:[^\s/:]+/)*[^\s/:]+")
_HEX_ADDRESS = re.compile(r"\b0x[0-9a-f]+\b", re.IGNORECASE)
# Epoch seconds/millis, with an optional fractional part, before the hex rule
# (a 10-digit epoch is also a valid hex string but the fraction would be left
# dangling and unstable).
_EPOCH = re.compile(r"\b\d{9,}(?:\.\d+)?\b")
_HEX_ID = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
# "file.py:42:7" / "at 10:20" style position pairs. A single ":8080" is left to
# the generic number rule.
_POSITION = re.compile(r":\d+(?::\d+)+")
# Numbers that trail a word or separator ("attempt 3", "worker-17", "=42").
# Numbers glued to letters ("utf8", "v1.2.3") are kept: they are usually names,
# not counters.
_NUMBER = re.compile(r"(?:(?<=[\s_\-:.,#=(\[@])|^)\d+(?:\.\d+)?")

_WHITESPACE = re.compile(r"\s+")
_TRAILING_PUNCT = ".,;:)]}>'\""


def _basename(path: str) -> str:
    """Last component of *path*, without trailing punctuation."""
    parts = [part for part in re.split(r"[\\/]+", path.strip()) if part]
    return parts[-1].rstrip(_TRAILING_PUNCT) if parts else ""


def normalize_error(text: str) -> str:
    """Strip volatile noise from *text* so equal failures normalize equally.

    Handles timestamps, ISO dates, clock times, UUIDs, IPv4 addresses, memory
    addresses, hex ids/hashes, Windows/UNC/Unix absolute paths (the basename is
    kept), ``line:col`` positions and trailing numbers. Whitespace is collapsed
    and the result is lowercased.
    """
    out = str(text)
    out = _ISO_DATETIME.sub(_TS, out)
    out = _ISO_DATE.sub(_TS, out)
    out = _CLOCK.sub(_TS, out)
    out = _QUOTED_WIN_PATH.sub(lambda m: _basename(m.group(2)), out)
    out = _QUOTED_POSIX_PATH.sub(lambda m: _basename(m.group(2)), out)
    out = _WIN_PATH.sub(lambda m: _basename(m.group(0)), out)
    out = _UNC_PATH.sub(lambda m: _basename(m.group(0)), out)
    out = _POSIX_PATH.sub(lambda m: _basename(m.group(0)), out)
    out = _UUID_RE.sub(_UUID, out)
    out = _HEX_ADDRESS.sub(_ADDR, out)
    out = _EPOCH.sub(_TS, out)
    out = _HEX_ID.sub(_HEX, out)
    out = _IPV4.sub(_IP, out)
    out = _POSITION.sub("", out)
    out = _NUMBER.sub(_NUM, out)
    return _WHITESPACE.sub(" ", out).strip().lower()


def signature_of(taxonomy: str, fields: Mapping[str, Any]) -> str:
    """Stable SHA-256 identity for a failure class.

    Every field value is stringified and normalized before hashing, so two
    occurrences that differ only in volatile noise share a signature.
    """
    canonical = {
        "taxonomy": taxonomy,
        "fields": {
            str(key): normalize_error(str(value))
            for key, value in sorted(fields.items(), key=lambda item: str(item[0]))
        },
    }
    return sha256_text(canonical_json(canonical))
