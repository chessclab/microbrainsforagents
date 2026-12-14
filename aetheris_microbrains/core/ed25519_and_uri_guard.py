"""SEC-5 & SEC-6: RFC 8032 Ed25519 Signatures and Content-Addressed DNS-Rebinding-Safe URI Resolver (pure stdlib)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import logging
import os
from pathlib import Path
import socket
import ssl
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from .security_hardening import ArgumentSmugglingDetector

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SEC-5: RFC 8032 Ed25519 (pure stdlib + optional native `#![no_std]` C-ABI)
# ---------------------------------------------------------------------------

_ED_P = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_P - 2, _ED_P)) % _ED_P
_ED_I = pow(2, (_ED_P - 1) // 4, _ED_P)
_ED_BY = (4 * pow(5, _ED_P - 2, _ED_P)) % _ED_P


def _ed_xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_P - 2, _ED_P)
    x = pow(xx, (_ED_P + 3) // 8, _ED_P)
    if (x * x - xx) % _ED_P != 0:
        x = (x * _ED_I) % _ED_P
    if x % 2 != 0:
        x = _ED_P - x
    return x


_ED_BX = _ed_xrecover(_ED_BY)
_ED_B = (_ED_BX % _ED_P, _ED_BY % _ED_P, 1, (_ED_BX * _ED_BY) % _ED_P)


def _ed_point_add(p: Tuple[int, int, int, int], q: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _ED_P
    b = ((y1 + x1) * (y2 + x2)) % _ED_P
    c = (2 * _ED_D * t1 * t2) % _ED_P
    d = (2 * z1 * z2) % _ED_P
    e = (b - a) % _ED_P
    f = (d - c) % _ED_P
    g = (d + c) % _ED_P
    h = (b + a) % _ED_P
    return (e * f) % _ED_P, (g * h) % _ED_P, (f * g) % _ED_P, (e * h) % _ED_P


def _ed_scalarmult(pt: Tuple[int, int, int, int], scalar: int) -> Tuple[int, int, int, int]:
    res = (0, 1, 1, 0)
    cur = pt
    k = scalar
    while k > 0:
        if k & 1:
            res = _ed_point_add(res, cur)
        cur = _ed_point_add(cur, cur)
        k >>= 1
    return res


def _ed_encode_point(pt: Tuple[int, int, int, int]) -> bytes:
    x, y, z, _t = pt
    zi = pow(z, _ED_P - 2, _ED_P)
    x_aff = (x * zi) % _ED_P
    y_aff = (y * zi) % _ED_P
    arr = bytearray(y_aff.to_bytes(32, "little"))
    arr[31] |= (x_aff & 1) << 7
    return bytes(arr)


def _ed_decode_point(enc: bytes) -> Optional[Tuple[int, int, int, int]]:
    if len(enc) != 32:
        return None
    y = int.from_bytes(enc, "little") & ((1 << 255) - 1)
    if y >= _ED_P:
        return None
    sign = (enc[31] >> 7) & 1
    y2 = (y * y) % _ED_P
    u = (y2 - 1) % _ED_P
    v = (_ED_D * y2 + 1) % _ED_P
    v3 = (v * v * v) % _ED_P
    v7 = (v3 * v3 * v) % _ED_P
    x = (u * v3 * pow((u * v7) % _ED_P, (_ED_P - 5) // 8, _ED_P)) % _ED_P
    if (v * x * x - u) % _ED_P != 0:
        x = (x * _ED_I) % _ED_P
        if (v * x * x - u) % _ED_P != 0:
            return None
    if x == 0 and sign == 1:
        return None
    if (x & 1) != sign:
        x = (_ED_P - x) % _ED_P
    pt = (x, y, 1, (x * y) % _ED_P)
    if not hmac.compare_digest(_ed_encode_point(pt), enc):
        return None
    return pt


def _ed_is_identity(pt: Tuple[int, int, int, int]) -> bool:
    x, y, z, _t = pt
    z_mod = z % _ED_P
    return z_mod != 0 and (x % _ED_P) == 0 and (y % _ED_P) == z_mod


def _ed_is_small_order(pt: Tuple[int, int, int, int]) -> bool:
    cur = pt
    for _ in range(3):
        cur = _ed_point_add(cur, cur)
    return _ed_is_identity(cur)


def _ed_is_in_prime_subgroup_non_identity(pt: Tuple[int, int, int, int]) -> bool:
    if _ed_is_small_order(pt):
        return False
    return _ed_is_identity(_ed_scalarmult(pt, _ED_L))


def _ed_points_equal(p: Tuple[int, int, int, int], q: Tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _t1 = p
    x2, y2, z2, _t2 = q
    z1m = z1 % _ED_P
    z2m = z2 % _ED_P
    if z1m == 0 or z2m == 0:
        return False
    proj_eq = ((x1 * z2m - x2 * z1m) % _ED_P == 0) and ((y1 * z2m - y2 * z1m) % _ED_P == 0)
    return proj_eq and hmac.compare_digest(_ed_encode_point(p), _ed_encode_point(q))


_CRYPTO_BACKEND_MODES = frozenset({"", "auto", "default", "python", "require-native", "native-only", "strict"})


def _check_signing_policy() -> None:
    backend = str(os.environ.get("AETHERIS_CRYPTO_BACKEND") or "").strip().lower()
    if backend not in _CRYPTO_BACKEND_MODES:
        accepted = ", ".join(sorted(m or "<empty>" for m in _CRYPTO_BACKEND_MODES))
        raise PermissionError(
            f"Unknown AETHERIS_CRYPTO_BACKEND={backend!r}; accepted values: {accepted}"
        )
    if backend in {"require-native", "native-only", "strict"}:
        # Hard requirement: the non-constant-time Python fallback is disabled.
        os.environ["AETHERIS_ED25519_FORBID_PYTHON_SIGN"] = "1"
    if str(os.environ.get("AETHERIS_ED25519_EXTERNAL_SIGN_ONLY") or "").strip() == "1":
        raise PermissionError(
            "In-process Ed25519 private-key signing is disabled by AETHERIS_ED25519_EXTERNAL_SIGN_ONLY=1; "
            "sign externally (e.g. HSM) and pass precomputed_signature."
        )


def ed25519_is_small_order_point(enc32: bytes | str) -> bool:
    """Return ``True`` iff ``enc32`` canonically encodes one of the 8 Edwards25519 small-order points in ``E[8]``."""
    try:
        raw = coerce_ed25519_key_bytes(enc32, expected_len=32)
    except (TypeError, ValueError):
        return False
    pt = _ed_decode_point(raw)
    return pt is not None and _ed_is_small_order(pt)


def ed25519_validate_public_key_python(pubkey32: bytes | str) -> bool:
    """Validate canonical Ed25519 public key encoding and strict prime-order subgroup membership (``[8]P != O``, ``[L]P == O``)."""
    try:
        pk = coerce_ed25519_key_bytes(pubkey32, expected_len=32)
    except (TypeError, ValueError):
        return False
    pt = _ed_decode_point(pk)
    return pt is not None and _ed_is_in_prime_subgroup_non_identity(pt)


def ed25519_validate_public_key_native(pubkey32: bytes | str) -> Optional[bool]:
    """Invoke `#![no_std]` native prime-order Ed25519 public-key validator when available, else ``None``."""
    try:
        pk = coerce_ed25519_key_bytes(pubkey32, expected_len=32)
    except (TypeError, ValueError):
        return False
    from .rust_shim import get_native_rt_gate_lib

    rt = get_native_rt_gate_lib()
    if rt is None:
        return None
    try:
        return bool(rt.ed25519_validate_pubkey(pk))
    except AttributeError as exc:
        _LOG.debug("Native Ed25519 pubkey validator unavailable; falling back to Python: %s", exc)
        return None


def ed25519_validate_public_key(pubkey32: bytes | str) -> bool:
    """Validate Ed25519 public key canonicality & prime-order subgroup membership, preferring native Rust."""
    native = ed25519_validate_public_key_native(pubkey32)
    if native is not None:
        return native
    return ed25519_validate_public_key_python(pubkey32)


def _ed_clamp_secret_scalar(seed32: bytes) -> Tuple[int, bytes]:
    digest = hashlib.sha512(seed32).digest()
    a_bytes = bytearray(digest[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 63
    a_bytes[31] |= 64
    return int.from_bytes(a_bytes, "little"), digest[32:64]


def coerce_ed25519_key_bytes(raw_key: bytes | str, *, expected_len: int = 32) -> bytes:
    """Parse hex, base64, or raw bytes for Ed25519 seed/public keys."""
    if isinstance(raw_key, (bytes, bytearray)):
        out = bytes(raw_key)
    elif isinstance(raw_key, str):
        s = raw_key.strip()
        if s.startswith("ed25519:"):
            s = s[len("ed25519:") :]
        if len(s) == expected_len * 2 and all(ch in "0123456789abcdefABCDEF" for ch in s):
            out = bytes.fromhex(s)
        else:
            out = base64.b64decode(s, validate=True)
    else:
        raise TypeError(f"Expected bytes or str Ed25519 key, got {type(raw_key).__name__}")
    if len(out) != expected_len:
        raise ValueError(f"Expected {expected_len}-byte Ed25519 key, got {len(out)} bytes")
    return out


def ed25519_public_key_python(seed32: bytes | str) -> bytes:
    """Derive 32-byte RFC 8032 Ed25519 public key in pure Python.

    WARNING: Python ``int`` (PyLong) arithmetic is NOT constant-time; prefer native Rust or HSM derivation
    for high-value production keys.
    """
    seed = coerce_ed25519_key_bytes(seed32, expected_len=32)
    scalar, _prefix = _ed_clamp_secret_scalar(seed)
    return _ed_encode_point(_ed_scalarmult(_ED_B, scalar))


def ed25519_public_key_native(seed32: bytes | str) -> Optional[bytes]:
    """Derive 32-byte RFC 8032 Ed25519 public key via `#![no_std]` native C-ABI when loaded, else ``None``."""
    seed = coerce_ed25519_key_bytes(seed32, expected_len=32)
    from .rust_shim import get_native_rt_gate_lib

    rt = get_native_rt_gate_lib()
    if rt is None:
        return None
    try:
        return rt.ed25519_pubkey(seed)
    except AttributeError as exc:
        _LOG.debug("Native Ed25519 pubkey derivation unavailable: %s", exc)
        return None


def ed25519_public_key_from_seed(
    seed32: bytes | str,
    *,
    allow_non_ct_python_fallback: bool = True,
    policy: Optional[Any] = None,
) -> bytes:
    """Derive 32-byte RFC 8032 Ed25519 public key, preferring branchless `#![no_std]` Rust over Python PyLong."""
    _check_signing_policy()
    if policy is not None and bool(getattr(policy, "forbid_python_ed25519_sign", False)):
        allow_non_ct_python_fallback = False
    native = ed25519_public_key_native(seed32)
    if native is not None:
        return native
    if not allow_non_ct_python_fallback or str(os.environ.get("AETHERIS_ED25519_FORBID_PYTHON_SIGN") or "").strip() == "1":
        raise PermissionError(
            "Pure-Python Ed25519 secret-key scalar multiplication is non-constant-time and disabled when "
            "native Rust TCB is unavailable."
        )
    return ed25519_public_key_python(seed32)


def ed25519_sign_python(seed32: bytes | str, msg: bytes) -> bytes:
    """Produce a 64-byte deterministic RFC 8032 Ed25519 signature in pure Python.

    WARNING: Python ``int`` (PyLong) modular multiplication is variable-time and NOT safe against timing
    side-channels for high-value production signing keys. Independent cryptographic audit required before
    relying on local signing in adversarial shared environments.
    """
    seed = coerce_ed25519_key_bytes(seed32, expected_len=32)
    a_scalar, prefix = _ed_clamp_secret_scalar(seed)
    pubkey = _ed_encode_point(_ed_scalarmult(_ED_B, a_scalar))
    r_hash = hashlib.sha512(prefix + bytes(msg)).digest()
    r = int.from_bytes(r_hash, "little") % _ED_L
    r_pt = _ed_scalarmult(_ED_B, r)
    r_enc = _ed_encode_point(r_pt)
    k_hash = hashlib.sha512(r_enc + pubkey + bytes(msg)).digest()
    k = int.from_bytes(k_hash, "little") % _ED_L
    s = (r + k * a_scalar) % _ED_L
    return r_enc + s.to_bytes(32, "little")


def ed25519_sign_native(seed32: bytes | str, msg: bytes) -> Optional[bytes]:
    """Produce a 64-byte deterministic RFC 8032 Ed25519 signature via `#![no_std]` native C-ABI when loaded."""
    seed = coerce_ed25519_key_bytes(seed32, expected_len=32)
    from .rust_shim import get_native_rt_gate_lib

    rt = get_native_rt_gate_lib()
    if rt is None:
        return None
    try:
        return rt.ed25519_sign(seed, bytes(msg))
    except AttributeError as exc:
        _LOG.debug("Native Ed25519 sign symbol unavailable: %s", exc)
        return None


def ed25519_sign(
    seed32: bytes | str,
    msg: bytes,
    *,
    allow_non_ct_python_fallback: bool = True,
    policy: Optional[Any] = None,
) -> bytes:
    """Produce a 64-byte deterministic RFC 8032 Ed25519 signature, preferring branchless `#![no_std]` Rust."""
    _check_signing_policy()
    if policy is not None and bool(getattr(policy, "forbid_python_ed25519_sign", False)):
        allow_non_ct_python_fallback = False
    native = ed25519_sign_native(seed32, msg)
    if native is not None:
        return native
    if not allow_non_ct_python_fallback or str(os.environ.get("AETHERIS_ED25519_FORBID_PYTHON_SIGN") or "").strip() == "1":
        raise PermissionError(
            "Pure-Python Ed25519 signing uses variable-time PyLong arithmetic and is disabled when "
            "native Rust TCB is unavailable."
        )
    return ed25519_sign_python(seed32, msg)


def ed25519_verify_python(pubkey32: bytes | str, msg: bytes, sig64: bytes) -> bool:
    """Strict pure-stdlib Python RFC 8032 Ed25519 signature verifier.

    Enforces `0 <= S < L`, canonical encodings of both `pubkey` and `R`, strict prime-order subgroup
    membership (`[8]P != O` and `[L]P == O`, excluding all torsion & mixed-order points) on both `A` and `R`,
    and projective + canonical-byte group equation equality.
    """
    try:
        pk = coerce_ed25519_key_bytes(pubkey32, expected_len=32)
    except (TypeError, ValueError):
        return False
    sig = bytes(sig64)
    if len(sig) != 64:
        return False
    r_bytes = sig[:32]
    s_int = int.from_bytes(sig[32:64], "little")
    if s_int >= _ED_L:
        return False
    a_pt = _ed_decode_point(pk)
    r_pt = _ed_decode_point(r_bytes)
    if a_pt is None or r_pt is None:
        return False
    if not _ed_is_in_prime_subgroup_non_identity(a_pt) or not _ed_is_in_prime_subgroup_non_identity(r_pt):
        return False
    k_int = int.from_bytes(hashlib.sha512(r_bytes + pk + bytes(msg)).digest(), "little") % _ED_L
    lhs = _ed_scalarmult(_ED_B, s_int)
    rhs = _ed_point_add(r_pt, _ed_scalarmult(a_pt, k_int))
    return _ed_points_equal(lhs, rhs)


def ed25519_verify_native(pubkey32: bytes | str, msg: bytes, sig64: bytes) -> Optional[bool]:
    """Invoke `#![no_std]` native RFC 8032 Ed25519 verifier when available, else return ``None``."""
    try:
        pk = coerce_ed25519_key_bytes(pubkey32, expected_len=32)
    except (TypeError, ValueError):
        return False
    sig = bytes(sig64)
    if len(sig) != 64:
        return False
    from .rust_shim import get_native_rt_gate_lib

    rt = get_native_rt_gate_lib()
    if rt is None:
        return None
    try:
        return bool(rt.ed25519_verify(pk, bytes(msg), sig))
    except AttributeError as exc:
        _LOG.debug("Native Ed25519 symbol unavailable; falling back to Python: %s", exc)
        return None


def ed25519_verify(pubkey32: bytes | str, msg: bytes, sig64: bytes) -> bool:
    """Verify RFC 8032 Ed25519 signature, preferring `#![no_std]` Rust C-ABI when loaded."""
    native = ed25519_verify_native(pubkey32, msg, sig64)
    if native is not None:
        return native
    return ed25519_verify_python(pubkey32, msg, sig64)


# ---------------------------------------------------------------------------
# SEC-6: Content-Addressed Asset URI Guard & DNS-Rebinding-Safe Fetcher
# ---------------------------------------------------------------------------


_DEFAULT_UNSAFE_ASSET_SUFFIXES = frozenset({".pkl", ".pickle", ".joblib", ".pt", ".pth", ".bin"})


class ContentAddressedAssetResolver:
    """Resolve and verify local/remote model and robot assets without path escape or DNS rebinding."""

    def __init__(
        self,
        asset_root: Path | str,
        *,
        allowed_schemes: Sequence[str] = ("file", "https"),
        forbid_unsafe_formats: bool = True,
        max_download_bytes: int = 32 * 1024 * 1024,
        resolver_fn: Optional[Callable[..., Sequence[Any]]] = None,
    ) -> None:
        self.asset_root = Path(asset_root).resolve()
        self.allowed_schemes = {str(s).strip().lower() for s in allowed_schemes if str(s).strip()}
        self.forbid_unsafe_formats = bool(forbid_unsafe_formats)
        self.max_download_bytes = max(1024, int(max_download_bytes))
        self._resolver_fn = resolver_fn or socket.getaddrinfo
        self._custom_schemes: Dict[str, Callable[[str, Optional[str]], bytes]] = {}

    def register_scheme(self, scheme: str, handler: Callable[[str, Optional[str]], bytes]) -> None:
        sch = str(scheme or "").strip().lower()
        if not sch or not sch.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"Invalid URI scheme: {scheme!r}")
        if sch == "http":
            raise ValueError("Insecure plain 'http' custom asset scheme is prohibited")
        self._custom_schemes[sch] = handler
        self.allowed_schemes.add(sch)

    @staticmethod
    def _validate_digest_format(expected_sha256: str) -> str:
        digest = str(expected_sha256 or "").strip().lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("expected_sha256 must be a 64-character lowercase hex digest")
        return digest

    def _check_safe_extension(self, path_like: str) -> None:
        if not self.forbid_unsafe_formats:
            return
        suf = Path(path_like.split("?", 1)[0].split("#", 1)[0]).suffix.lower()
        if suf in _DEFAULT_UNSAFE_ASSET_SUFFIXES:
            raise PermissionError(f"Unsafe serialized asset format blocked: {suf}")

    def resolve_local_path(self, rel_or_uri: str, *, expected_sha256: Optional[str] = None) -> Path:
        raw = str(rel_or_uri or "").strip()
        if not raw or "\x00" in raw:
            raise ValueError("Empty or null-byte asset path rejected")
        if raw.lower().startswith("file://"):
            parsed = urlparse(raw)
            if parsed.netloc and parsed.netloc.lower() != "localhost":
                raise PermissionError(f"Non-local file URI authority rejected: {parsed.netloc}")
            raw_path = parsed.path
            if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
                raw_path = raw_path[1:]
            cand = Path(raw_path)
        else:
            cand = Path(raw)

        self._check_safe_extension(str(cand))
        if not cand.is_absolute():
            joined = self.asset_root / cand
        else:
            joined = cand

        # Check every path component and intermediate symlink inside asset_root
        resolved = joined.resolve(strict=False)
        try:
            resolved.relative_to(self.asset_root)
        except ValueError as exc:
            raise PermissionError(f"Asset path escapes asset_root ({self.asset_root}): {rel_or_uri}") from exc

        cur = self.asset_root
        rel_parts = resolved.relative_to(self.asset_root).parts
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                raise PermissionError(f"Symlink escape blocked in asset path: {cur}")

        if not resolved.is_file():
            raise FileNotFoundError(f"Asset file not found: {resolved}")

        if expected_sha256 is not None:
            want = self._validate_digest_format(expected_sha256)
            got = hashlib.sha256(resolved.read_bytes()).hexdigest()
            if got != want:
                raise ValueError(f"Asset SHA-256 mismatch: expected {want}, got {got}")
        return resolved

    def validate_resolved_ips(self, hostname: str, port: int = 443) -> List[str]:
        clean_host = str(hostname or "").strip().strip("[]").rstrip(".")
        if not clean_host:
            raise PermissionError("Empty hostname rejected")
        hit = ArgumentSmugglingDetector._is_forbidden_ssrf_host(clean_host)
        if hit:
            raise PermissionError(f"SSRF host blocked before DNS lookup: {hit}")
        try:
            infos = self._resolver_fn(clean_host, int(port), type=socket.SOCK_STREAM)
        except OSError as exc:
            raise PermissionError(f"DNS resolution failed cleanly for {clean_host}: {exc}") from exc
        if not infos:
            raise PermissionError(f"DNS resolution returned zero addresses for {clean_host}")

        safe_ips: List[str] = []
        for info in infos:
            sockaddr = info[4]
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            ip_hit = ArgumentSmugglingDetector._is_forbidden_ssrf_host(ip_str)
            if ip_hit:
                raise PermissionError(f"DNS rebinding / forbidden resolved IP blocked ({clean_host} -> {ip_str}): {ip_hit}")
            ip_obj = ipaddress.ip_address(ip_str)
            if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                mapped_hit = ArgumentSmugglingDetector._is_forbidden_ssrf_host(str(ip_obj.ipv4_mapped))
                if mapped_hit:
                    raise PermissionError(f"Forbidden IPv4-mapped resolved IP blocked: {ip_str}")
            if ip_str not in safe_ips:
                safe_ips.append(ip_str)
        return safe_ips

    def fetch_https_pinned(
        self,
        url: str,
        *,
        expected_sha256: str,
        timeout_s: float = 10.0,
    ) -> bytes:
        want = self._validate_digest_format(expected_sha256)
        parsed = urlparse(str(url or "").strip())
        if parsed.scheme.lower() != "https" or "https" not in self.allowed_schemes:
            raise PermissionError(f"Only HTTPS remote asset URIs are permitted, got {parsed.scheme!r}")
        if parsed.username or parsed.password or not parsed.hostname:
            raise PermissionError("Malformed HTTPS asset URI or embedded credentials rejected")
        self._check_safe_extension(parsed.path or "/")

        host = parsed.hostname
        port = int(parsed.port or 443)
        ips = self.validate_resolved_ips(host, port=port)
        pinned_ip = ips[0]
        target_path = parsed.path or "/"
        if parsed.query:
            target_path = f"{target_path}?{parsed.query}"

        ctx = ssl.create_default_context()
        raw_sock = socket.create_connection((pinned_ip, port), timeout=float(timeout_s))
        try:
            with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
                req = (
                    f"GET {target_path} HTTP/1.1\r\n"
                    f"Host: {host}\r\n"
                    "Connection: close\r\n"
                    "Accept-Encoding: identity\r\n"
                    "User-Agent: Aetheris-AssetGuard/1.0\r\n\r\n"
                ).encode("ascii")
                tls_sock.sendall(req)
                chunks: List[bytes] = []
                total = 0
                header_end = -1
                buf = bytearray()
                while True:
                    part = tls_sock.recv(65536)
                    if not part:
                        break
                    total += len(part)
                    if total > self.max_download_bytes + 65536:
                        raise ValueError("Remote asset exceeded max_download_bytes")
                    if header_end < 0:
                        buf.extend(part)
                        header_end = buf.find(b"\r\n\r\n")
                        if header_end >= 0:
                            hdr_blob = bytes(buf[:header_end]).decode("latin-1")
                            status_line = hdr_blob.splitlines()[0] if hdr_blob.splitlines() else ""
                            if " 200 " not in status_line:
                                raise RuntimeError(f"Unexpected HTTPS status for pinned fetch: {status_line}")
                            chunks.append(bytes(buf[header_end + 4 :]))
                    else:
                        chunks.append(part)
                body = b"".join(chunks)
                if len(body) > self.max_download_bytes:
                    raise ValueError("Remote asset body exceeded max_download_bytes")
        finally:
            try:
                raw_sock.close()
            except OSError as exc:
                _LOG.debug("Socket cleanup error after pinned HTTPS fetch: %s", exc)

        got = hashlib.sha256(body).hexdigest()
        if got != want:
            raise ValueError(f"Downloaded asset SHA-256 mismatch: expected {want}, got {got}")
        return body

    def resolve_and_load(
        self,
        uri_or_path: str,
        *,
        expected_sha256: str,
        timeout_s: float = 10.0,
    ) -> bytes:
        want = self._validate_digest_format(expected_sha256)
        raw = str(uri_or_path or "").strip()
        if "://" not in raw or raw.lower().startswith("file://"):
            path = self.resolve_local_path(raw, expected_sha256=want)
            return path.read_bytes()
        parsed = urlparse(raw)
        sch = parsed.scheme.lower()
        if sch not in self.allowed_schemes:
            raise PermissionError(f"URI scheme {sch!r} not in allowed_schemes {sorted(self.allowed_schemes)}")
        if sch == "https":
            return self.fetch_https_pinned(raw, expected_sha256=want, timeout_s=timeout_s)
        handler = self._custom_schemes.get(sch)
        if handler is None:
            raise PermissionError(f"No handler registered for scheme {sch!r}")
        data = bytes(handler(raw, want))
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            raise ValueError(f"Custom scheme asset SHA-256 mismatch: expected {want}, got {got}")
        return data


__all__ = [
    "ContentAddressedAssetResolver",
    "coerce_ed25519_key_bytes",
    "ed25519_is_small_order_point",
    "ed25519_public_key_from_seed",
    "ed25519_public_key_native",
    "ed25519_public_key_python",
    "ed25519_sign",
    "ed25519_sign_native",
    "ed25519_sign_python",
    "ed25519_validate_public_key",
    "ed25519_validate_public_key_native",
    "ed25519_validate_public_key_python",
    "ed25519_verify",
    "ed25519_verify_native",
    "ed25519_verify_python",
]
