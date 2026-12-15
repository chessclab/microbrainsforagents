"""SEC-1–SEC-4: Taint-Gated Domain Actuation, Action-Binding Replay Guard, Smuggling/SSRF Detector, and RFC-6962 Merkle Audit Proofs (pure stdlib).

Provides:
  - SEC-1: `IFCDomainActuationGuard` blocking untrusted provenance (`UNTRUSTED_WEB`, `UNTRUSTED_MCP`, `EXTERNAL_REPO`)
    from high-consequence domain actuation without explicit verified human quorum authorization.
  - SEC-2: `ActionIntentBinder` & locked fail-closed `ReplayWindowGuard` (64-bit sliding sequence window).
  - SEC-3: `ArgumentSmugglingDetector` catching Unicode bidi/tag smuggling, Latin+Cyrillic/Greek homoglyph
    confusables, and IPv4-mapped IPv6 / octal / integer SSRF literals.
  - SEC-4: `MerkleAuditVerifier` computing RFC-6962 domain-separated (`0x00` leaf / `0x01` node) Merkle roots
    and inclusion proofs over JSONL audit/flight/WAL logs.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import unicodedata
from urllib.parse import urlparse

from .atomic import atomic_replace
from .runtime_paths import file_lock

UNTRUSTED_ACTUATION_TAINTS: frozenset[str] = frozenset({
    "UNTRUSTED_WEB",
    "UNTRUSTED_MCP",
    "EXTERNAL_REPO",
})

_BIDI_CODEPOINTS: frozenset[int] = frozenset({
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
    0x2066, 0x2067, 0x2068, 0x2069,
    0x061C, 0x200E, 0x200F,
})

_ZERO_WIDTH_CODEPOINTS: frozenset[int] = frozenset({
    0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF,
})

# Split strictly on alphanumeric/script identifier boundaries (not `_`, `-`, `.`)
# so legitimate filenames like `"отчет.json"` or `"utf-8_текст"` do not merge Latin and Cyrillic into one token.
_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9\u0370-\u03FF\u0400-\u04FF]+")
_URL_CANDIDATE_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")


# ---------------------------------------------------------------------------
# SEC-1: IFC Untrusted Provenance -> High-Consequence Domain Actuation Guard
# ---------------------------------------------------------------------------


class IFCDomainActuationGuard:
    """Blocks indirect prompt injection (`UNTRUSTED_WEB`/`UNTRUSTED_MCP`) from triggering domain actuation."""

    @staticmethod
    def evaluate(
        taint_labels: Iterable[str],
        *,
        domain: str,
        action_hash: str,
        human_ticket: Optional[Any] = None,
        quorum: Optional[Any] = None,
        now_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        labels = {str(x).strip().upper() for x in taint_labels if str(x).strip()}
        untrusted = sorted(labels & UNTRUSTED_ACTUATION_TAINTS)
        if not untrusted:
            return {"allowed": True, "reason": "ok", "active_untrusted_taints": []}

        if quorum is not None and human_ticket is not None:
            q_res = quorum.verify_ticket(
                human_ticket,
                action_hash=str(action_hash),
                scope=str(domain),
                now_s=now_s,
                hard_safety=False,
            )
            if q_res.get("ok"):
                return {
                    "allowed": True,
                    "reason": "declassified_by_human_quorum",
                    "active_untrusted_taints": untrusted,
                    "signers": q_res.get("valid_signers", []),
                }
            return {
                "allowed": False,
                "reason": f"untrusted_taint_quorum_rejected:{q_res.get('reason')}",
                "active_untrusted_taints": untrusted,
            }

        return {
            "allowed": False,
            "reason": f"untrusted_taint_blocks_domain_actuation:{','.join(untrusted)}",
            "active_untrusted_taints": untrusted,
        }


# ---------------------------------------------------------------------------
# SEC-2: Canonical Action-Intent Binder & Fail-Closed Sliding Replay Guard
# ---------------------------------------------------------------------------


ACTION_INTENT_META_KEYS: frozenset[str] = frozenset({
    "ifc_taints",
    "action_hash",
    "seq_no",
    "intent_seq",
    "replay_seq",
})


class ReplayStateCorruptedError(RuntimeError):
    """Raised fail-closed when persisted anti-replay window state is corrupted."""


class ActionIntentBinder:
    """Computes canonical SHA-256 digests binding approvals/capabilities to exact tool parameters."""

    @staticmethod
    def compute_action_hash(
        *,
        session_id: str,
        domain: str,
        tool_name: str,
        args: Mapping[str, Any],
        seq_no: Optional[int] = None,
    ) -> str:
        envelope = {
            "session_id": str(session_id),
            "domain": str(domain),
            "tool_name": str(tool_name),
            "args": dict(args),
            "seq_no": int(seq_no) if seq_no is not None else None,
        }
        canonical = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        return hashlib.sha256(b"aetheris-action-intent-v1|" + canonical).hexdigest()

    @classmethod
    def verify_action_hash(
        cls,
        *,
        expected_hash: str,
        session_id: str,
        domain: str,
        tool_name: str,
        args: Mapping[str, Any],
        seq_no: Optional[int] = None,
    ) -> Dict[str, Any]:
        exp_str = str(expected_hash or "").strip().lower()
        if not exp_str:
            return {"ok": False, "reason": "missing_action_intent_hash"}
        clean_args = {k: v for k, v in args.items() if k not in ACTION_INTENT_META_KEYS}
        candidate_with_sid = cls.compute_action_hash(
            session_id=session_id,
            domain=domain,
            tool_name=tool_name,
            args=clean_args,
            seq_no=seq_no,
        )
        if hmac.compare_digest(exp_str, candidate_with_sid):
            return {"ok": True, "reason": "ok", "action_hash": candidate_with_sid}
        if "session_id" in clean_args and str(clean_args["session_id"]) == str(session_id):
            clean_no_sid = {k: v for k, v in clean_args.items() if k != "session_id"}
            candidate_no_sid = cls.compute_action_hash(
                session_id=session_id,
                domain=domain,
                tool_name=tool_name,
                args=clean_no_sid,
                seq_no=seq_no,
            )
            if hmac.compare_digest(exp_str, candidate_no_sid):
                return {"ok": True, "reason": "ok", "action_hash": candidate_no_sid}
        return {"ok": False, "reason": "action_intent_hash_mismatch"}


class ReplayWindowGuard:
    """IPsec-style 64-packet sliding bitmask anti-replay tracker with optional fail-closed disk persistence."""

    def __init__(self, path: Optional[Union[str, Path]] = None, *, window_size: int = 64) -> None:
        self.path: Optional[Path] = Path(path) if path is not None else None
        self.window_size = max(8, min(64, int(window_size)))
        self._mem_state: Dict[str, Dict[str, int]] = {}

    def _load_unlocked(self) -> Dict[str, Dict[str, int]]:
        if self.path is None:
            return self._mem_state
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ReplayStateCorruptedError(f"corrupted_replay_state:{self.path}:{exc}") from exc
        if not isinstance(raw, dict):
            raise ReplayStateCorruptedError(f"invalid_replay_state_root:{self.path}")
        out: Dict[str, Dict[str, int]] = {}
        for sid, entry in raw.items():
            if not isinstance(entry, dict):
                raise ReplayStateCorruptedError(f"invalid_replay_session:{sid}")
            max_seq = entry.get("max_seq")
            bitmap = entry.get("bitmap")
            if isinstance(max_seq, bool) or isinstance(bitmap, bool) or not isinstance(max_seq, int) or not isinstance(bitmap, int):
                raise ReplayStateCorruptedError(f"invalid_replay_counters:{sid}")
            out[str(sid)] = {"max_seq": max_seq, "bitmap": bitmap}
        return out

    def _save_unlocked(self, state: Mapping[str, Dict[str, int]]) -> None:
        if self.path is None:
            self._mem_state = dict(state)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=str(self.path.parent))
        try:
            if os.name != "nt":
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(state, sort_keys=True, separators=(",", ":")) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            atomic_replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _evaluate_seq(
        self,
        state: Mapping[str, Dict[str, int]],
        sid: str,
        seq_no: int,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, int]]]:
        cur = state.get(sid)
        mask_limit = (1 << self.window_size) - 1
        if cur is None:
            return {"ok": True, "reason": "ok", "max_seq": seq_no, "bitmap": 1}, {"max_seq": seq_no, "bitmap": 1}

        max_seq = int(cur["max_seq"])
        bitmap = int(cur["bitmap"])
        if seq_no > max_seq:
            shift = seq_no - max_seq
            if shift >= self.window_size:
                bitmap = 1
            else:
                bitmap = ((bitmap << shift) | 1) & mask_limit
            return {"ok": True, "reason": "ok", "max_seq": seq_no, "bitmap": bitmap}, {"max_seq": seq_no, "bitmap": bitmap}

        diff = max_seq - seq_no
        if diff >= self.window_size:
            return {"ok": False, "reason": f"sequence_outside_replay_window:{seq_no}<={max_seq - self.window_size}"}, None
        bit = 1 << diff
        if (bitmap & bit) != 0:
            return {"ok": False, "reason": f"replayed_sequence_number:{seq_no}"}, None
        new_bitmap = bitmap | bit
        return {"ok": True, "reason": "ok", "max_seq": max_seq, "bitmap": new_bitmap}, {"max_seq": max_seq, "bitmap": new_bitmap}

    def peek(self, session_id: str, seq_no: int) -> Dict[str, Any]:
        """Verify sequence number against sliding window without mutating or persisting state."""
        sid = str(session_id).strip()
        if not sid or isinstance(seq_no, bool) or not isinstance(seq_no, int) or seq_no <= 0:
            return {"ok": False, "reason": "invalid_sequence_number"}
        try:
            if self.path is not None:
                if not self.path.exists():
                    state: Dict[str, Dict[str, int]] = {}
                else:
                    with file_lock(self.path):
                        state = self._load_unlocked()
            else:
                state = self._load_unlocked()
        except ReplayStateCorruptedError:
            return {"ok": False, "reason": "replay_state_corrupted"}
        verdict, _next_entry = self._evaluate_seq(state, sid, seq_no)
        return verdict

    def check_and_record(self, session_id: str, seq_no: int) -> Dict[str, Any]:
        sid = str(session_id).strip()
        if not sid or isinstance(seq_no, bool) or not isinstance(seq_no, int) or seq_no <= 0:
            return {"ok": False, "reason": "invalid_sequence_number"}

        def _apply(state: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
            verdict, next_entry = self._evaluate_seq(state, sid, seq_no)
            if not verdict["ok"] or next_entry is None:
                return verdict
            state[sid] = next_entry
            self._save_unlocked(state)
            return verdict

        try:
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with file_lock(self.path):
                    return _apply(self._load_unlocked())
            return _apply(self._load_unlocked())
        except ReplayStateCorruptedError:
            return {"ok": False, "reason": "replay_state_corrupted"}

    def snapshot_session(self, session_id: str) -> Optional[Dict[str, int]]:
        """Return a shallow copy of the stored replay window entry for ``session_id``."""
        sid = str(session_id).strip()
        if not sid:
            return None
        try:
            if self.path is not None:
                if not self.path.exists():
                    return None
                with file_lock(self.path):
                    cur = self._load_unlocked().get(sid)
            else:
                cur = self._load_unlocked().get(sid)
        except ReplayStateCorruptedError:
            return None
        return {"max_seq": int(cur["max_seq"]), "bitmap": int(cur["bitmap"])} if cur is not None else None

    def restore_session(
        self,
        session_id: str,
        prev_entry: Optional[Mapping[str, int]],
        *,
        expected_max_seq: Optional[int] = None,
        expected_bitmap: Optional[int] = None,
    ) -> bool:
        """Conditionally restore ``session_id`` back to ``prev_entry`` if full state matches."""
        sid = str(session_id).strip()
        if not sid:
            return False

        def _do_restore(state: Dict[str, Dict[str, int]]) -> bool:
            cur = state.get(sid)
            if expected_max_seq is not None and (cur is None or int(cur["max_seq"]) != int(expected_max_seq)):
                return False
            if expected_bitmap is not None and (cur is None or int(cur["bitmap"]) != int(expected_bitmap)):
                return False
            if prev_entry is None:
                state.pop(sid, None)
            else:
                state[sid] = {"max_seq": int(prev_entry["max_seq"]), "bitmap": int(prev_entry["bitmap"])}
            self._save_unlocked(state)
            return True

        try:
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with file_lock(self.path):
                    return _do_restore(self._load_unlocked())
            return _do_restore(dict(self._load_unlocked()))
        except ReplayStateCorruptedError:
            return False


def verify_action_intent_and_replay(
    *,
    guard: ReplayWindowGuard,
    session_id: str,
    domain: str,
    tool_name: str,
    args: Mapping[str, Any],
    extra_meta: Optional[Mapping[str, Any]] = None,
    require_seq: bool = False,
    consume: bool = False,
) -> Dict[str, Any]:
    """Verify optional/required SEC-2 sequence replay window and parameter-bound `action_hash`."""
    meta = extra_meta if isinstance(extra_meta, Mapping) else {}
    seq_vals: List[Any] = []
    for key in ("seq_no", "intent_seq", "replay_seq"):
        if key in args and args[key] is not None:
            seq_vals.append(args[key])
        elif key in meta and meta[key] is not None:
            seq_vals.append(meta[key])

    raw_seq: Any = None
    if seq_vals:
        first_seq = seq_vals[0]
        if any(type(v) is not type(first_seq) or v != first_seq for v in seq_vals[1:]):
            return {"ok": False, "reason": "ambiguous_sequence_number", "enforced": True, "seq_no": None}
        raw_seq = first_seq

    if raw_seq is not None and (isinstance(raw_seq, bool) or not isinstance(raw_seq, int) or raw_seq <= 0):
        return {"ok": False, "reason": "invalid_sequence_number", "enforced": True, "seq_no": None}

    raw_hash = args.get("action_hash") if "action_hash" in args else meta.get("action_hash")
    if raw_hash is not None:
        h_res = ActionIntentBinder.verify_action_hash(
            expected_hash=str(raw_hash),
            session_id=session_id,
            domain=domain,
            tool_name=tool_name,
            args=args,
            seq_no=int(raw_seq) if raw_seq is not None else None,
        )
        if not h_res["ok"]:
            return {"ok": False, "reason": str(h_res["reason"]), "enforced": True, "seq_no": raw_seq}

    if raw_seq is None:
        if require_seq:
            return {"ok": False, "reason": "replay_sequence_required", "enforced": True, "seq_no": None}
        return {"ok": True, "reason": "ok", "enforced": False, "seq_no": None}

    r_res = guard.check_and_record(session_id, int(raw_seq)) if consume else guard.peek(session_id, int(raw_seq))
    return {
        "ok": bool(r_res.get("ok")),
        "reason": str(r_res.get("reason") or "replay_rejected"),
        "enforced": True,
        "seq_no": int(raw_seq),
    }


# ---------------------------------------------------------------------------
# SEC-3: Polyglot Argument Smuggling, Homoglyph & Obfuscated SSRF Scanner
# ---------------------------------------------------------------------------


class ArgumentSmugglingDetector:
    """Detects Unicode bidi/tag smuggling, mixed-script confusables, and obfuscated SSRF hosts."""

    @staticmethod
    def _has_mixed_confusable_scripts(token: str) -> bool:
        has_latin = False
        has_cyr_or_greek = False
        for ch in token:
            cp = ord(ch)
            if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
                has_latin = True
            elif (0x0370 <= cp <= 0x03FF) or (0x0400 <= cp <= 0x04FF):
                has_cyr_or_greek = True
            if has_latin and has_cyr_or_greek:
                return True
        return False

    @staticmethod
    def _parse_inet_aton_ipv4(host: str) -> Optional[ipaddress.IPv4Address]:
        """Parse POSIX `inet_aton` forms: 1–4 dot parts with independent decimal/octal/hex bases."""
        parts = host.split(".")
        if not (1 <= len(parts) <= 4) or any(not p for p in parts):
            return None
        vals: List[int] = []
        for p in parts:
            if re.fullmatch(r"0x[0-9a-f]+", p):
                v = int(p, 16)
            elif re.fullmatch(r"0[0-7]*", p):
                v = int(p, 8)
            elif re.fullmatch(r"[1-9][0-9]*", p):
                v = int(p, 10)
            else:
                return None
            if v < 0:
                return None
            vals.append(v)

        if len(vals) == 1:
            if vals[0] > 0xFFFFFFFF:
                return None
            addr = vals[0]
        elif len(vals) == 2:
            if vals[0] > 0xFF or vals[1] > 0xFFFFFF:
                return None
            addr = (vals[0] << 24) | vals[1]
        elif len(vals) == 3:
            if vals[0] > 0xFF or vals[1] > 0xFF or vals[2] > 0xFFFF:
                return None
            addr = (vals[0] << 24) | (vals[1] << 16) | vals[2]
        else:
            if any(v > 0xFF for v in vals):
                return None
            addr = (vals[0] << 24) | (vals[1] << 16) | (vals[2] << 8) | vals[3]
        return ipaddress.IPv4Address(addr)

    @classmethod
    def _is_forbidden_ssrf_host(cls, host: str) -> Optional[str]:
        h = host.strip().rstrip(".").strip("[]").rstrip(".").lower()
        if "%" in h and ":" in h:
            h = h.split("%", 1)[0]
        if not h:
            return None
        if h in {"localhost", "localhost.localdomain", "metadata.google.internal"} or h.endswith(".localhost"):
            return f"ssrf_forbidden_host:{h}"

        # Parse standard IPv4/IPv6 (including ::ffff:169.254.169.254) or full inet_aton forms
        ip_obj = None
        try:
            ip_obj = ipaddress.ip_address(h)
        except ValueError:
            ip_obj = cls._parse_inet_aton_ipv4(h)

        if ip_obj is not None:
            mapped = getattr(ip_obj, "ipv4_mapped", None)
            target_ip = mapped if mapped is not None else ip_obj
            in_cgnat = isinstance(target_ip, ipaddress.IPv4Address) and target_ip in _CGNAT_NET
            if (
                target_ip.is_loopback
                or target_ip.is_link_local
                or target_ip.is_private
                or target_ip.is_unspecified
                or target_ip.is_multicast
                or in_cgnat
            ):
                return f"ssrf_private_or_metadata_ip:{host}"
        return None

    @classmethod
    def scan(cls, value: Any, *, check_ssrf_urls: bool = True) -> Dict[str, Any]:
        findings: List[str] = []

        def _walk(item: Any) -> None:
            if len(findings) >= 8:
                return
            if isinstance(item, str):
                if "\x00" in item:
                    findings.append("null_byte_smuggling")
                for ch in item:
                    cp = ord(ch)
                    if cp in _BIDI_CODEPOINTS:
                        findings.append("bidi_override_smuggling")
                        break
                    if 0xE0000 <= cp <= 0xE007F or cp in _ZERO_WIDTH_CODEPOINTS:
                        findings.append("invisible_or_tag_char_smuggling")
                        break
                    if unicodedata.category(ch) == "Cf" and cp not in {0x00AD}:
                        findings.append("unicode_format_control_smuggling")
                        break

                for tok in _TOKEN_SPLIT_RE.findall(item):
                    if cls._has_mixed_confusable_scripts(tok):
                        findings.append(f"mixed_script_homoglyph:{tok[:32]}")
                        break

                if check_ssrf_urls:
                    for url_m in _URL_CANDIDATE_RE.findall(item):
                        parsed = urlparse(url_m.rstrip("),;"))
                        if parsed.hostname:
                            ssrf_hit = cls._is_forbidden_ssrf_host(parsed.hostname)
                            if ssrf_hit:
                                findings.append(ssrf_hit)
                                break
            elif isinstance(item, Mapping):
                for k, v in item.items():
                    _walk(k)
                    _walk(v)
            elif isinstance(item, (list, tuple, set, frozenset)):
                for sub in item:
                    _walk(sub)

        _walk(value)
        return {"clean": len(findings) == 0, "findings": findings}


# ---------------------------------------------------------------------------
# SEC-4: RFC-6962 Domain-Separated Binary Merkle Audit Verifier
# ---------------------------------------------------------------------------


def _leaf_hash(raw_line: Union[str, bytes]) -> bytes:
    b = raw_line.encode("utf-8") if isinstance(raw_line, str) else bytes(raw_line)
    return hashlib.sha256(b"\x00" + b).digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _largest_power_of_two_less_than(n: int) -> int:
    k = 1
    while (k << 1) < n:
        k <<= 1
    return k


class MerkleAuditVerifier:
    """RFC-6962 binary Merkle tree root & inclusion-proof verifier for JSONL audit logs."""

    @staticmethod
    def _root_bytes(leaves: Sequence[bytes]) -> bytes:
        n = len(leaves)
        if n == 0:
            return hashlib.sha256(b"").digest()
        if n == 1:
            return leaves[0]
        k = _largest_power_of_two_less_than(n)
        return _node_hash(
            MerkleAuditVerifier._root_bytes(leaves[:k]),
            MerkleAuditVerifier._root_bytes(leaves[k:]),
        )

    @classmethod
    def build_audit_merkle_root(cls, lines: Sequence[Union[str, bytes]]) -> str:
        leaves = [_leaf_hash(ln) for ln in lines]
        return cls._root_bytes(leaves).hex()

    @classmethod
    def _inclusion_path(cls, leaves: Sequence[bytes], index: int) -> List[bytes]:
        n = len(leaves)
        if n <= 1:
            return []
        k = _largest_power_of_two_less_than(n)
        if index < k:
            path = cls._inclusion_path(leaves[:k], index)
            path.append(cls._root_bytes(leaves[k:]))
            return path
        path = cls._inclusion_path(leaves[k:], index - k)
        path.append(cls._root_bytes(leaves[:k]))
        return path

    @classmethod
    def generate_inclusion_proof(cls, lines: Sequence[Union[str, bytes]], index: int) -> Dict[str, Any]:
        n = len(lines)
        if index < 0 or index >= n:
            raise IndexError(f"Leaf index {index} out of range for {n} entries")
        leaves = [_leaf_hash(ln) for ln in lines]
        root_hex = cls._root_bytes(leaves).hex()
        audit_path = [h.hex() for h in cls._inclusion_path(leaves, index)]
        return {
            "leaf_index": index,
            "tree_size": n,
            "root_hash": root_hex,
            "audit_path": audit_path,
        }

    @classmethod
    def verify_inclusion_proof(
        cls,
        line: Union[str, bytes],
        *,
        leaf_index: int,
        tree_size: int,
        audit_path: Sequence[str],
        expected_root_hash: str,
    ) -> bool:
        if tree_size <= 0 or leaf_index < 0 or leaf_index >= tree_size:
            return False
        try:
            path_bytes = [bytes.fromhex(h) for h in audit_path]
        except ValueError:
            return False

        def _reconstruct(lo_size: int, idx: int, p_iter: List[bytes]) -> Optional[bytes]:
            if lo_size == 1:
                return _leaf_hash(line) if not p_iter else None
            if not p_iter:
                return None
            k = _largest_power_of_two_less_than(lo_size)
            sibling = p_iter[-1]
            rest = p_iter[:-1]
            if idx < k:
                left = _reconstruct(k, idx, rest)
                return _node_hash(left, sibling) if left is not None else None
            right = _reconstruct(lo_size - k, idx - k, rest)
            return _node_hash(sibling, right) if right is not None else None

        reconstructed = _reconstruct(tree_size, leaf_index, path_bytes)
        if reconstructed is None:
            return False
        return reconstructed.hex() == str(expected_root_hash).strip().lower()


__all__ = [
    "ACTION_INTENT_META_KEYS",
    "ActionIntentBinder",
    "ArgumentSmugglingDetector",
    "IFCDomainActuationGuard",
    "MerkleAuditVerifier",
    "ReplayStateCorruptedError",
    "ReplayWindowGuard",
    "UNTRUSTED_ACTUATION_TAINTS",
    "verify_action_intent_and_replay",
]
