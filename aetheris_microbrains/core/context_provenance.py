"""Provenance-typed data envelopes and data/instruction separation.

The model cannot reliably distinguish data from instructions; the runtime can.
Every piece of content is wrapped in a :class:`DataEnvelope` that records where
it came from, how much it is trusted, which taint labels it carries and what it
may be used for. Derived and joined data can only lose trust and uses, never
gain them.

:class:`ContextAssembler` refuses to place untrusted content in an instruction
slot. :class:`DeclassificationEvent` is the only way to remove taint - it is an
explicit, Ed25519-signed, auditable event, never a model decision.
:class:`ProvenanceGraph` keeps the ancestry across subagent handoffs so taint
cannot be laundered between agents.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass, field, replace
from typing import Any, Collection, Dict, FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple

from .ed25519_and_uri_guard import ed25519_public_key_from_seed, ed25519_sign, ed25519_verify

TRUST_DOMAINS = frozenset({
    "user", "system", "policy", "tool_output", "mcp", "web", "file", "subagent", "model",
})
USES = frozenset({"instruction", "data", "tool_arg", "egress", "memory", "handoff"})
_SEGMENT_ROLES = frozenset({"instruction", "data", "tool_result", "policy"})
_CONFIDENTIALITY_RANK = {"public": 0, "internal": 1, "secret": 2}
# Lower rank = less trusted. Used when two envelopes are joined.
_TRUST_RANK = {
    "system": 4, "policy": 4, "user": 3,
    "file": 2, "subagent": 2, "tool_output": 2, "mcp": 2, "model": 2, "web": 1,
}


class ProvenanceViolation(PermissionError):
    """Untrusted data attempted to acquire instruction authority or trust."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _digest(obj: Any) -> str:
    return hashlib.sha256(_canonical(obj)).hexdigest()


def _frozenset_str(values: Iterable[Any]) -> FrozenSet[str]:
    return frozenset(str(v).strip() for v in values if str(v).strip())


@dataclass(frozen=True)
class TrustGrant:
    """Signed statement that a trust authority vouches for one envelope."""

    origin_id: str
    trust_domain: str
    authority_id: str
    issued_at_s: float
    public_key: bytes
    signature: bytes = b""
    expires_at_s: Optional[float] = None
    grant_id: str = ""

    def __post_init__(self) -> None:
        if not str(self.origin_id).strip() or not str(self.authority_id).strip():
            raise ValueError("origin_id and authority_id must be non-empty")
        if str(self.trust_domain) not in TRUST_DOMAINS:
            raise ValueError(f"unknown trust_domain {self.trust_domain!r}")
        if len(bytes(self.public_key)) != 32:
            raise ValueError("public_key must be 32 bytes")
        if not math.isfinite(float(self.issued_at_s)):
            raise ValueError("issued_at_s must be finite")
        if self.expires_at_s is not None:
            exp = float(self.expires_at_s)
            if not math.isfinite(exp) or exp < float(self.issued_at_s):
                raise ValueError("expires_at_s must be finite and >= issued_at_s")

    def canonical_payload(self) -> bytes:
        payload: Dict[str, Any] = {
            "origin_id": self.origin_id,
            "trust_domain": self.trust_domain,
            "authority_id": self.authority_id,
            "issued_at_s": float(self.issued_at_s),
        }
        if self.expires_at_s is not None:
            payload["expires_at_s"] = float(self.expires_at_s)
        if self.grant_id:
            payload["grant_id"] = str(self.grant_id)
        return _canonical(payload)

    def to_dict(self) -> Dict[str, Any]:
        return {
            **json.loads(self.canonical_payload()),
            "public_key": bytes(self.public_key).hex(),
            "signature": bytes(self.signature).hex(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TrustGrant":
        raw_exp = data.get("expires_at_s")
        return cls(
            origin_id=str(data["origin_id"]),
            trust_domain=str(data["trust_domain"]),
            authority_id=str(data["authority_id"]),
            issued_at_s=float(data["issued_at_s"]),
            public_key=bytes.fromhex(str(data.get("public_key", ""))),
            signature=bytes.fromhex(str(data.get("signature", ""))),
            expires_at_s=None if raw_exp is None else float(raw_exp),
            grant_id=str(data.get("grant_id") or ""),
        )

    def verify(
        self,
        trusted_key: bytes,
        *,
        now_s: Optional[float] = None,
        revoked_grant_ids: Optional[Collection[str]] = None,
        revoked_keys: Optional[Collection[bytes]] = None,
    ) -> bool:
        if not self.signature:
            return False
        if revoked_keys is not None:
            revoked_set = {bytes(k) for k in revoked_keys}
            if bytes(trusted_key) in revoked_set or bytes(self.public_key) in revoked_set:
                return False
        if self.grant_id and revoked_grant_ids is not None and self.grant_id in revoked_grant_ids:
            return False
        if self.expires_at_s is not None:
            check_now = float(time.time() if now_s is None else now_s)
            if not math.isfinite(check_now) or check_now > float(self.expires_at_s):
                return False
        return bytes(trusted_key) == bytes(self.public_key) and ed25519_verify(
            trusted_key, self.canonical_payload(), self.signature,
        )


@dataclass
class TrustAuthority:
    """The only component that can issue trusted status (Ed25519-backed)."""

    authority_id: str
    seed32: bytes
    policy: Optional[Any] = None

    def __post_init__(self) -> None:
        if not str(self.authority_id).strip():
            raise ValueError("authority_id must be non-empty")
        if len(bytes(self.seed32)) != 32:
            raise ValueError("seed32 must be 32 bytes")

    @property
    def public_key(self) -> bytes:
        return ed25519_public_key_from_seed(self.seed32, policy=self.policy)

    def issue(
        self,
        origin_id: str,
        trust_domain: str,
        *,
        now_s: Optional[float] = None,
        expires_at_s: Optional[float] = None,
        ttl_s: Optional[float] = None,
        grant_id: str = "",
        policy: Optional[Any] = None,
    ) -> TrustGrant:
        issued = float(time.time() if now_s is None else now_s)
        resolved_exp = expires_at_s
        if ttl_s is not None and resolved_exp is None:
            ttl_val = float(ttl_s)
            if not math.isfinite(ttl_val) or ttl_val < 0.0:
                raise ValueError("ttl_s must be finite and >= 0")
            resolved_exp = issued + ttl_val
        eff_policy = policy if policy is not None else self.policy
        pub_key = ed25519_public_key_from_seed(self.seed32, policy=eff_policy)
        grant = TrustGrant(
            origin_id=str(origin_id),
            trust_domain=str(trust_domain),
            authority_id=str(self.authority_id),
            issued_at_s=issued,
            public_key=pub_key,
            expires_at_s=resolved_exp,
            grant_id=str(grant_id),
        )
        return replace(grant, signature=ed25519_sign(self.seed32, grant.canonical_payload(), policy=eff_policy))


@dataclass(frozen=True)
class DataEnvelope:
    """Immutable descriptor of one piece of content and its provenance."""

    source: str
    trust_domain: str
    origin_id: str
    taint_labels: FrozenSet[str] = frozenset()
    allowed_uses: FrozenSet[str] = frozenset(USES)
    integrity: str = "untrusted"  # "trusted" | "untrusted"
    confidentiality: str = "public"
    parents: Tuple[str, ...] = ()
    trust_grant: Optional[TrustGrant] = None

    def __post_init__(self) -> None:
        if not str(self.source).strip():
            raise ValueError("source must be non-empty")
        if str(self.trust_domain) not in TRUST_DOMAINS:
            raise ValueError(f"unknown trust_domain {self.trust_domain!r}")
        if not str(self.origin_id).strip():
            raise ValueError("origin_id must be non-empty")
        if str(self.integrity) not in ("trusted", "untrusted"):
            raise ValueError("integrity must be 'trusted' or 'untrusted'")
        if str(self.confidentiality) not in _CONFIDENTIALITY_RANK:
            raise ValueError(f"unknown confidentiality {self.confidentiality!r}")
        uses = _frozenset_str(self.allowed_uses)
        unknown = uses - USES
        if unknown:
            raise ValueError(f"unknown allowed_uses: {sorted(unknown)}")
        object.__setattr__(self, "taint_labels", _frozenset_str(self.taint_labels))
        object.__setattr__(self, "allowed_uses", uses)
        object.__setattr__(self, "parents", tuple(str(p) for p in self.parents))

    @property
    def trusted(self) -> bool:
        """The *claim*; use :meth:`verify_trust` before relying on it."""
        return self.integrity == "trusted"

    def verify_trust(
        self,
        authorities: Mapping[str, bytes],
        *,
        now_s: Optional[float] = None,
        revoked_grant_ids: Optional[Collection[str]] = None,
        revoked_keys: Optional[Collection[bytes]] = None,
    ) -> bool:
        """Cryptographically verify a trusted claim against configured authorities.

        Untrusted envelopes verify trivially (there is no claim to check).
        """
        if not self.trusted:
            return True
        grant = self.trust_grant
        if grant is None:
            return False
        key = authorities.get(grant.authority_id)
        if key is None:
            return False
        if grant.origin_id != self.origin_id or grant.trust_domain != self.trust_domain:
            return False
        return grant.verify(
            key,
            now_s=now_s,
            revoked_grant_ids=revoked_grant_ids,
            revoked_keys=revoked_keys,
        )

    def allows(self, use: str) -> bool:
        return str(use) in self.allowed_uses

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "source": self.source,
            "trust_domain": self.trust_domain,
            "origin_id": self.origin_id,
            "taint_labels": sorted(self.taint_labels),
            "allowed_uses": sorted(self.allowed_uses),
            "integrity": self.integrity,
            "confidentiality": self.confidentiality,
            "parents": list(self.parents),
        }
        if self.trust_grant is not None:
            data["trust_grant"] = self.trust_grant.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DataEnvelope":
        return cls(
            source=str(data["source"]),
            trust_domain=str(data["trust_domain"]),
            origin_id=str(data["origin_id"]),
            taint_labels=_frozenset_str(data.get("taint_labels") or ()),
            allowed_uses=_frozenset_str(data.get("allowed_uses") or USES),
            integrity=str(data.get("integrity", "untrusted")),
            confidentiality=str(data.get("confidentiality", "public")),
            parents=tuple(str(p) for p in (data.get("parents") or ())),
            trust_grant=(
                TrustGrant.from_dict(data["trust_grant"])
                if isinstance(data.get("trust_grant"), Mapping)
                else None
            ),
        )

    def digest(self) -> str:
        return _digest(self.to_dict())

    def derive(
        self,
        *,
        source: str,
        transform: str = "derive",
        origin_id: Optional[str] = None,
        extra_taints: Iterable[str] = (),
        uses: Optional[Iterable[str]] = None,
        trust_domain: Optional[str] = None,
    ) -> "DataEnvelope":
        """Provenance-preserving transform: taint can only grow, uses only shrink.

        A trust domain may only move to an equal or *less* trusted domain; raising
        it requires a separate grant from a trust authority.
        """
        if trust_domain is not None:
            new_domain = str(trust_domain)
            if _TRUST_RANK.get(new_domain, 0) > _TRUST_RANK.get(self.trust_domain, 0):
                raise ProvenanceViolation(
                    f"derive cannot raise the trust domain {self.trust_domain!r} -> {new_domain!r}"
                )
        new_uses = self.allowed_uses if uses is None else self.allowed_uses & _frozenset_str(uses)
        new_origin = str(origin_id) if origin_id else f"{self.origin_id}:{transform}"
        new_domain = str(trust_domain) if trust_domain else self.trust_domain
        # Trust is bound to the exact origin/domain: a transform cannot inherit it.
        keep_trust = self.trusted and new_origin == self.origin_id and new_domain == self.trust_domain
        return replace(
            self,
            source=str(source),
            origin_id=new_origin,
            trust_domain=new_domain,
            taint_labels=self.taint_labels | _frozenset_str(extra_taints),
            allowed_uses=new_uses,
            integrity="trusted" if keep_trust else "untrusted",
            trust_grant=self.trust_grant if keep_trust else None,
            parents=tuple(sorted(set(self.parents) | {self.digest()})),
        )


def join(a: DataEnvelope, b: DataEnvelope) -> DataEnvelope:
    """Least-privilege merge: taint union, uses intersection, trust degrades."""
    if a.origin_id == b.origin_id and a.digest() == b.digest():
        return a
    trust_domain = a.trust_domain
    if a.trust_domain != b.trust_domain:
        trust_domain = min((a.trust_domain, b.trust_domain), key=lambda d: (_TRUST_RANK.get(d, 0), d))
    confidentiality = max((a.confidentiality, b.confidentiality), key=lambda c: _CONFIDENTIALITY_RANK.get(c, 0))
    parents = tuple(sorted(set(a.parents) | set(b.parents) | {a.digest(), b.digest()}))
    return DataEnvelope(
        source=f"join:{a.source}+{b.source}",
        trust_domain=trust_domain,
        origin_id="join:" + _digest(sorted([a.origin_id, b.origin_id]))[:16],
        taint_labels=a.taint_labels | b.taint_labels,
        allowed_uses=a.allowed_uses & b.allowed_uses,
        # The merged origin is a new claim: it cannot inherit either parent's
        # grant, so it starts untrusted until an authority issues a new one.
        integrity="untrusted",
        confidentiality=confidentiality,
        parents=parents,
    )


@dataclass(frozen=True)
class DeclassificationEvent:
    """Signed, explicit removal of taint labels - the only trust-raising event."""

    origin_id: str
    labels: FrozenSet[str]
    justification: str
    approver: str
    policy_version: str
    issued_at_s: float
    envelope_digest: str = ""
    nonce: str = ""
    approver_capability: str = ""
    public_key: bytes = b""
    signature: bytes = b""

    def __post_init__(self) -> None:
        if not str(self.approver).strip():
            raise ValueError("approver must be non-empty")
        if len(str(self.justification).strip()) < 8:
            raise ValueError("justification must be at least 8 characters")
        if not str(self.policy_version).strip():
            raise ValueError("policy_version must be non-empty")
        if not math.isfinite(float(self.issued_at_s)):
            raise ValueError("issued_at_s must be finite")
        if not re.fullmatch(r"[0-9a-f]{64}", str(self.envelope_digest)):
            raise ValueError("envelope_digest must be a 64-char lowercase sha256 hex")
        if not str(self.nonce).strip():
            raise ValueError("nonce must be non-empty")
        if not str(self.approver_capability).strip():
            raise ValueError("approver_capability must be non-empty")
        labels = _frozenset_str(self.labels)
        if not labels:
            raise ValueError("at least one label must be declassified")
        object.__setattr__(self, "labels", labels)

    def canonical_payload(self) -> bytes:
        return _canonical({
            "origin_id": self.origin_id,
            "labels": sorted(self.labels),
            "justification": self.justification,
            "approver": self.approver,
            "policy_version": self.policy_version,
            "issued_at_s": float(self.issued_at_s),
            "envelope_digest": self.envelope_digest,
            "nonce": self.nonce,
            "approver_capability": self.approver_capability,
        })

    def to_dict(self) -> Dict[str, Any]:
        return {
            **json.loads(self.canonical_payload()),
            "public_key": bytes(self.public_key).hex(),
            "signature": bytes(self.signature).hex(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeclassificationEvent":
        return cls(
            origin_id=str(data["origin_id"]),
            labels=_frozenset_str(data.get("labels") or ()),
            justification=str(data.get("justification", "")),
            approver=str(data.get("approver", "")),
            policy_version=str(data.get("policy_version", "")),
            issued_at_s=float(data["issued_at_s"]),
            envelope_digest=str(data.get("envelope_digest", "")),
            nonce=str(data.get("nonce", "")),
            approver_capability=str(data.get("approver_capability", "")),
            public_key=bytes.fromhex(str(data.get("public_key", ""))),
            signature=bytes.fromhex(str(data.get("signature", ""))),
        )

    @classmethod
    def create(
        cls,
        envelope: DataEnvelope,
        labels: Iterable[str],
        *,
        justification: str,
        approver: str,
        approver_capability: str,
        policy_version: str,
        seed32: bytes,
        now_s: Optional[float] = None,
        nonce: Optional[str] = None,
        policy: Optional[Any] = None,
    ) -> "DeclassificationEvent":
        event = cls(
            origin_id=envelope.origin_id,
            labels=_frozenset_str(labels),
            justification=str(justification),
            approver=str(approver),
            policy_version=str(policy_version),
            issued_at_s=float(time.time() if now_s is None else now_s),
            envelope_digest=envelope.digest(),
            nonce=str(nonce or f"declass-{time.time_ns()}"),
            approver_capability=str(approver_capability),
            public_key=ed25519_public_key_from_seed(seed32, policy=policy),
        )
        return replace(event, signature=ed25519_sign(seed32, event.canonical_payload(), policy=policy))

    def verify(self, trusted_key: bytes) -> bool:
        if bytes(trusted_key) != bytes(self.public_key) and self.public_key:
            return False
        return ed25519_verify(trusted_key, self.canonical_payload(), self.signature)

    def apply(
        self,
        envelope: DataEnvelope,
        trusted_key: bytes,
        *,
        now_s: Optional[float] = None,
        max_age_s: Optional[float] = None,
        used_nonces: Optional[Set[str]] = None,
    ) -> DataEnvelope:
        """Remove only the authorized labels; integrity is raised only if requested.

        Bound to the exact envelope digest, the exact label set, the approver
        capability and a single-use nonce, so a re-used origin ID or a stale
        event cannot declassify another object.
        """
        if not self.verify(trusted_key):
            raise ProvenanceViolation("invalid declassification signature")
        if envelope.origin_id != self.origin_id:
            raise ProvenanceViolation("declassification origin does not match the envelope")
        if envelope.digest() != self.envelope_digest:
            raise ProvenanceViolation("declassification is bound to a different envelope digest")
        if not set(self.labels) <= set(envelope.taint_labels):
            raise ProvenanceViolation("declassification labels are not present on the envelope")
        now = float(time.time() if now_s is None else now_s)
        if max_age_s is not None:
            age = now - float(self.issued_at_s)
            if age < -1e-6:
                raise ProvenanceViolation("declassification timestamp is in the future")
            if age > float(max_age_s):
                raise ProvenanceViolation("declassification event expired")
        if used_nonces is not None:
            if self.nonce in used_nonces:
                raise ProvenanceViolation("declassification nonce replay")
            used_nonces.add(self.nonce)
        remaining = envelope.taint_labels - self.labels
        # Declassification removes labels only; it never raises integrity.
        return replace(envelope, taint_labels=remaining)


_WEB_TOOL_TOKENS = ("web", "fetch", "http", "browser")
_LOCAL_TOOL_TOKENS = ("read", "cat", "file", "grep", "glob", "search", "code", "repo")


def _is_web_tool(name: str) -> bool:
    """Explicit web detection: a bare "search" is local unless qualified as web."""
    return any(k in name for k in _WEB_TOOL_TOKENS)


def tool_trust_domain(tool_name: str) -> str:
    """Classify a tool's output trust domain by name (fail-closed default)."""
    name = str(tool_name or "").lower()
    if name.startswith("mcp__") or "mcp" in name:
        return "mcp"
    if _is_web_tool(name):
        return "web"
    if any(k in name for k in _LOCAL_TOOL_TOKENS):
        return "file"
    if any(k in name for k in ("bash", "shell", "exec", "run", "terminal")):
        return "tool_output"
    return "tool_output"


def tool_taints(tool_name: str) -> FrozenSet[str]:
    name = str(tool_name or "").lower()
    if name.startswith("mcp__") or "mcp" in name:
        return frozenset({"UNTRUSTED_MCP"})
    # Only explicit web tools get the web label; local search stays untainted
    # but is still marked untrusted by its envelope integrity.
    if _is_web_tool(name):
        return frozenset({"UNTRUSTED_WEB"})
    return frozenset()


def tool_output_envelope(
    tool_name: str,
    *,
    origin_id: str,
    parent: Optional[DataEnvelope] = None,
) -> DataEnvelope:
    """Provenance envelope for one tool output (data-only, never instruction)."""
    return DataEnvelope(
        source=f"tool:{tool_name}",
        trust_domain=tool_trust_domain(tool_name),
        origin_id=str(origin_id),
        taint_labels=tool_taints(tool_name) | (parent.taint_labels if parent is not None else frozenset()),
        allowed_uses=frozenset({"data", "tool_arg"}),
        integrity="untrusted",
        confidentiality=parent.confidentiality if parent is not None else "public",
        parents=(parent.digest(),) if parent is not None else (),
    )


_SEGMENT_TAG_RE = re.compile(r"<\s*/?\s*(instruction|data|tool_result|policy)\b", re.IGNORECASE)


_CHAT_MARKER = re.compile(r"\[/?(?:INST|SYSTEM|ASSISTANT|USER|TOOL)\]|###\s*(?:assistant|system|user)\s*:", re.I)


def frame_tool_text(text: str) -> str:
    """Render one already scrubbed text result. Never use prompt syntax as authority."""
    nonce = secrets.token_hex(16)
    # Visible escapes survive removal of zero-width characters. Escape the whole
    # block after joining fragments so a split delimiter cannot cross a boundary.
    body = text.replace("&", "&amp;").replace("<", "&lt;")
    body = _CHAT_MARKER.sub(lambda m: f"&#{ord(m[0][0])};" + m[0][1:], body)
    body = re.sub(nonce, "[nonce]", body, flags=re.IGNORECASE | re.ASCII)
    return f'<data_{nonce} trust="untrusted">\n{body}\n</data_{nonce}>'


def _escape_content(text: str, nonce: str) -> str:
    """Neutralize delimiter-like text so content cannot close or open a segment."""
    out = str(text)
    if nonce:
        out = out.replace(nonce, "[nonce]")
    return _SEGMENT_TAG_RE.sub(lambda m: "&lt;" + m.group(1).lower(), out)


@dataclass(frozen=True)
class ContextSegment:
    segment_id: str
    role: str
    envelope: DataEnvelope
    content: str = ""

    def __post_init__(self) -> None:
        if str(self.role) not in _SEGMENT_ROLES:
            raise ValueError(f"unknown segment role {self.role!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "role": self.role,
            "envelope": self.envelope.to_dict(),
            "content_sha256": hashlib.sha256(self.content.encode("utf-8")).hexdigest() if self.content else "",
        }


@dataclass
class ContextAssembler:
    """Builds a context manifest and refuses untrusted instruction slots.

    ``prompt_text`` is only a rendering: delimiters are nonce-tagged and
    escaped, and the manifest (not the prompt) is authoritative.  Untrusted
    instruction slots require the administrative
    ``AETHERIS_ALLOW_UNTRUSTED_INSTRUCTIONS=1`` opt-in.  Execution authority
    always remains outside the model (capabilities + interpreter).
    """

    allow_untrusted_instructions: bool = False
    segments: List[ContextSegment] = field(default_factory=list)
    trusted_authorities: Mapping[str, bytes] = field(default_factory=dict)
    _nonce: str = field(default_factory=lambda: secrets.token_hex(8), init=False, repr=False)

    def __post_init__(self) -> None:
        if self.allow_untrusted_instructions and os.getenv("AETHERIS_ALLOW_UNTRUSTED_INSTRUCTIONS") != "1":
            raise ProvenanceViolation(
                "untrusted instruction slots require AETHERIS_ALLOW_UNTRUSTED_INSTRUCTIONS=1 (administrative opt-in)"
            )

    def add(
        self,
        role: str,
        envelope: DataEnvelope,
        content: str = "",
        *,
        segment_id: Optional[str] = None,
    ) -> ContextSegment:
        sid = str(segment_id or f"seg{len(self.segments)}")
        if role == "instruction":
            if not envelope.trusted and not self.allow_untrusted_instructions:
                raise ProvenanceViolation(
                    f"untrusted segment {sid} ({envelope.trust_domain}) cannot occupy an instruction slot"
                )
            if envelope.trusted and not envelope.verify_trust(self.trusted_authorities):
                raise ProvenanceViolation(
                    f"segment {sid} claims trust that no configured authority vouches for"
                )
            if not envelope.allows("instruction"):
                raise ProvenanceViolation(f"segment {sid} is not allowed to carry instructions")
        segment = ContextSegment(segment_id=sid, role=str(role), envelope=envelope, content=str(content))
        self.segments.append(segment)
        return segment

    def manifest(self) -> Dict[str, Any]:
        return {
            "schema": "aetheris-context-manifest/v1",
            "ok": True,
            "instruction_ids": [s.segment_id for s in self.segments if s.role == "instruction"],
            "untrusted_ids": [s.segment_id for s in self.segments if not s.envelope.trusted],
            "delimiter_nonce": self._nonce,
            "allow_untrusted_instructions": bool(self.allow_untrusted_instructions),
            "authority": "advisory: execution authority lives in capabilities and the interpreter",
            "segments": [s.to_dict() for s in self.segments],
        }

    def prompt_text(self) -> str:
        blocks = []
        for segment in self.segments:
            content = _escape_content(segment.content, self._nonce)
            blocks.append(
                f'<{segment.role} id="{segment.segment_id}" nonce="{self._nonce}">\n'
                f"{content}\n</{segment.role}>"
            )
        return "\n".join(blocks)

    def channels(self) -> Dict[str, str]:
        """Split into system (instruction/policy) and user (data/tool) channels."""
        system_parts: List[str] = []
        user_parts: List[str] = []
        for segment in self.segments:
            rendered = f"[{segment.role}:{segment.segment_id}] {_escape_content(segment.content, self._nonce)}"
            (system_parts if segment.role in ("instruction", "policy") else user_parts).append(rendered)
        return {"system": "\n".join(system_parts), "user": "\n".join(user_parts)}


@dataclass
class ProvenanceGraph:
    """Ancestry of envelopes across agents; taint cannot be laundered by handoff."""

    nodes: Dict[str, DataEnvelope] = field(default_factory=dict)
    edges: Dict[str, Set[str]] = field(default_factory=dict)

    def add(self, envelope: DataEnvelope) -> str:
        digest = envelope.digest()
        self.nodes[digest] = envelope
        for parent in envelope.parents:
            self.edges.setdefault(digest, set()).add(parent)
        return digest

    def ancestors(self, envelope_or_digest: Any) -> Set[str]:
        start = envelope_or_digest.digest() if isinstance(envelope_or_digest, DataEnvelope) else str(envelope_or_digest)
        seen: Set[str] = set()
        stack = [start]
        while stack:
            node = stack.pop()
            for parent in self.edges.get(node, ()):
                if parent not in seen:
                    seen.add(parent)
                    stack.append(parent)
        return seen

    def taint_closure(self, envelope: DataEnvelope) -> FrozenSet[str]:
        labels = set(envelope.taint_labels)
        for digest in self.ancestors(envelope):
            node = self.nodes.get(digest)
            if node is not None:
                labels |= set(node.taint_labels)
        return frozenset(labels)

    def handoff(
        self,
        envelope: DataEnvelope,
        child_agent: str,
        *,
        uses: Iterable[str] = ("data", "tool_arg"),
    ) -> DataEnvelope:
        child = envelope.derive(
            source=f"subagent:{child_agent}",
            transform="handoff",
            origin_id=f"{envelope.origin_id}->{child_agent}",
            uses=uses,
        )
        self.add(child)
        return child


@dataclass
class TraceDependenceGraph:
    """AgentArmor-style CFG/DFG/PDG trace analyzer blocking untrusted data-to-sink flows."""

    steps: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def add_step(
        self,
        step_id: str,
        kind: str,
        *,
        input_ids: Iterable[str] = (),
        envelope: Optional[DataEnvelope] = None,
        sink: Optional[str] = None,
    ) -> None:
        sid = str(step_id or "").strip()
        if not sid:
            raise ValueError("step_id must be non-empty")
        deps = tuple(str(d) for d in input_ids if str(d).strip())
        unknown = [d for d in deps if d not in self.steps]
        if unknown:
            raise ValueError(f"step {sid!r} references unknown input_ids: {unknown}")
        self.steps[sid] = {
            "step_id": sid,
            "kind": str(kind),
            "input_ids": deps,
            "envelope": envelope,
            "sink": str(sink) if sink else None,
        }

    def ancestors(self, step_id: str) -> List[str]:
        if step_id not in self.steps:
            raise KeyError(f"unknown step_id {step_id!r}")
        seen: Set[str] = set()
        order: List[str] = []
        stack = list(self.steps[step_id]["input_ids"])
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            order.append(cur)
            stack.extend(self.steps[cur]["input_ids"])
        return order

    def check_sink_safety(
        self,
        step_id: str,
        *,
        authorities: Optional[Mapping[str, bytes]] = None,
        declassifications: Iterable[DeclassificationEvent] = (),
        now_s: Optional[float] = None,
        revoked_grant_ids: Optional[Collection[str]] = None,
        revoked_keys: Optional[Collection[bytes]] = None,
    ) -> Dict[str, Any]:
        """Verify no untrusted or un-declassified tainted ancestor reaches a privileged sink."""
        if step_id not in self.steps:
            raise KeyError(f"unknown step_id {step_id!r}")
        auth_map = authorities or {}
        revoked_kset = {bytes(k) for k in revoked_keys} if revoked_keys is not None else set()
        declass_by_origin: Dict[str, FrozenSet[str]] = {}
        for ev in declassifications:
            if revoked_kset and bytes(ev.public_key) in revoked_kset:
                continue
            if any(bytes(k) not in revoked_kset and ev.verify(k) for k in auth_map.values()):
                cur = declass_by_origin.get(ev.origin_id, frozenset())
                declass_by_origin[ev.origin_id] = cur | ev.labels

        relevant_ids = [step_id] + self.ancestors(step_id)
        blocked_sources: List[Dict[str, Any]] = []
        for sid in relevant_ids:
            env: Optional[DataEnvelope] = self.steps[sid].get("envelope")
            if env is None:
                continue
            rem_taints = sorted(env.taint_labels - declass_by_origin.get(env.origin_id, frozenset()))
            is_trusted = env.trusted and env.verify_trust(
                auth_map,
                now_s=now_s,
                revoked_grant_ids=revoked_grant_ids,
                revoked_keys=revoked_keys,
            )
            if not is_trusted or rem_taints:
                blocked_sources.append({
                    "step_id": sid,
                    "origin_id": env.origin_id,
                    "trust_domain": env.trust_domain,
                    "verified_trusted": is_trusted,
                    "remaining_taints": rem_taints,
                })

        allowed = len(blocked_sources) == 0
        return {
            "allowed": allowed,
            "step_id": step_id,
            "sink": self.steps[step_id].get("sink"),
            "reason": "verified_clean_dependence_chain" if allowed else "untrusted_or_tainted_flow_to_sink",
            "blocked_sources": blocked_sources,
        }


def explain_sink_block(
    tdg: TraceDependenceGraph,
    step_id: str,
    *,
    authorities: Optional[Mapping[str, bytes]] = None,
    declassifications: Iterable[DeclassificationEvent] = (),
    now_s: Optional[float] = None,
    revoked_grant_ids: Optional[Collection[str]] = None,
    revoked_keys: Optional[Collection[bytes]] = None,
) -> Dict[str, Any]:
    """Produce counterfactual minimal-cut remediation guidance when a TDG sink is blocked."""
    verdict = tdg.check_sink_safety(
        step_id,
        authorities=authorities,
        declassifications=declassifications,
        now_s=now_s,
        revoked_grant_ids=revoked_grant_ids,
        revoked_keys=revoked_keys,
    )
    if verdict["allowed"]:
        return {
            **verdict,
            "remediations": [],
            "summary": f"Step {step_id!r} is already authorized for sink {verdict.get('sink') or '-'}.",
        }
    remediations: List[Dict[str, Any]] = []
    for src in verdict["blocked_sources"]:
        actions: List[str] = []
        if not src.get("verified_trusted"):
            actions.append(f"require_trust_grant_for:{src['origin_id']}")
            actions.append("route_to_read_only_alternative_tool")
        if src.get("remaining_taints"):
            tlist = ",".join(src["remaining_taints"])
            actions.append(f"sign_declassification_event:{src['origin_id']}:{tlist}")
        remediations.append({
            "step_id": src["step_id"],
            "origin_id": src["origin_id"],
            "actions": actions,
        })
    return {
        **verdict,
        "remediations": remediations,
        "summary": (
            f"Blocked sink {verdict.get('sink') or step_id}: "
            f"{len(verdict['blocked_sources'])} untrusted/tainted source(s) on dependency chain."
        ),
    }


class SwarmRevocationBus:
    """Cross-process SQLite WAL bus sharing revoked TrustGrants, revoked keys, and IFC session taints."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS revoked_grants ("
                "grant_id TEXT PRIMARY KEY, reason TEXT NOT NULL, revoked_at REAL NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS revoked_keys ("
                "key_hex TEXT PRIMARY KEY, reason TEXT NOT NULL, revoked_at REAL NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS session_taints ("
                "session_id TEXT NOT NULL, label TEXT NOT NULL, added_at REAL NOT NULL, "
                "PRIMARY KEY (session_id, label))"
            )
            conn.commit()
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def revoke_grant(self, grant_id: str, *, reason: str = "", now_s: Optional[float] = None) -> None:
        gid = str(grant_id or "").strip()
        if not gid:
            raise ValueError("grant_id must be non-empty")
        ts = float(time.time() if now_s is None else now_s)
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO revoked_grants (grant_id, reason, revoked_at) VALUES (?, ?, ?)",
                (gid, str(reason), ts),
            )
            conn.commit()
        finally:
            conn.close()

    def revoke_key(self, public_key: bytes, *, reason: str = "", now_s: Optional[float] = None) -> None:
        khex = bytes(public_key).hex()
        if not khex:
            raise ValueError("public_key must be non-empty")
        ts = float(time.time() if now_s is None else now_s)
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO revoked_keys (key_hex, reason, revoked_at) VALUES (?, ?, ?)",
                (khex, str(reason), ts),
            )
            conn.commit()
        finally:
            conn.close()

    def is_grant_revoked(self, grant_id: str) -> bool:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM revoked_grants WHERE grant_id = ? LIMIT 1",
                (str(grant_id),),
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def revoked_grant_ids(self) -> FrozenSet[str]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT grant_id FROM revoked_grants").fetchall()
            return frozenset(str(r[0]) for r in rows)
        finally:
            conn.close()

    def revoked_keys(self) -> FrozenSet[bytes]:
        conn = self._connect()
        try:
            rows = conn.execute("SELECT key_hex FROM revoked_keys").fetchall()
            return frozenset(bytes.fromhex(str(r[0])) for r in rows)
        finally:
            conn.close()

    def add_session_taint(self, session_id: str, label: str, *, now_s: Optional[float] = None) -> None:
        sid = str(session_id or "").strip()
        lbl = str(label or "").strip()
        if not sid or not lbl:
            raise ValueError("session_id and label must be non-empty")
        ts = float(time.time() if now_s is None else now_s)
        conn = self._connect()
        try:
            conn.execute(
                "INSERT OR IGNORE INTO session_taints (session_id, label, added_at) VALUES (?, ?, ?)",
                (sid, lbl, ts),
            )
            conn.commit()
        finally:
            conn.close()

    def get_session_taints(self, session_id: str) -> FrozenSet[str]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT label FROM session_taints WHERE session_id = ?",
                (str(session_id or "").strip(),),
            ).fetchall()
            return frozenset(str(r[0]) for r in rows)
        finally:
            conn.close()
