"""Out-of-Band Secret Vault Broker for Aetheris MCP Gateway (stdlib-only, network-free).

Ensures raw API tokens and credentials stay in an operator-managed vault outside
the LLM's context window:
  1. The agent passes opaque handles (`$SECRET:<NAME>` or `{{aetheris_secret:<NAME>}}`).
  2. The broker enforces per-server and per-tool authorization scopes before resolution.
  3. Resolved secret values are injected ONLY into the outbound downstream call payload
     and stripped (raw, base64, and URL-encoded forms) from any returned response text.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote as _url_quote

from .atomic import atomic_replace
from .runtime_paths import file_lock, get_state_dir

_LOG = logging.getLogger(__name__)

_VAULT_ENVELOPE_VERSION = 2
_VAULT_PBKDF2_ITERATIONS = 200_000


def _vault_keystream_xor(key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    offset = 0
    blk = 0
    while offset < len(data):
        pad = hashlib.sha256(key + b":vault-ctr:" + nonce + blk.to_bytes(4, "big")).digest()
        n = min(len(pad), len(data) - offset)
        for i in range(n):
            out[offset + i] = data[offset + i] ^ pad[i]
        offset += n
        blk += 1
    return bytes(out)

_SECRET_HANDLE_RE = re.compile(
    r"\$SECRET:([A-Za-z_][A-Za-z0-9_]*)|\{\{aetheris_secret:([A-Za-z_][A-Za-z0-9_]*)\}\}"
)


@dataclass
class SecretSpec:
    """Vault entry binding a secret handle name to a static value or env var + scope."""

    name: str
    value: Optional[str] = None
    env_var: Optional[str] = None
    allowed_servers: Tuple[str, ...] = ()
    allowed_tools: Tuple[str, ...] = ()

    def resolve_value(self) -> Optional[str]:
        if self.value is not None and str(self.value) != "":
            return str(self.value)
        if self.env_var:
            val = os.environ.get(str(self.env_var))
            if val:
                return val
        return None


def _atomic_write_json(target: Path, data: Dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
        if os.name != "nt":
            try:
                os.chmod(tmp_name, 0o600)
            except OSError:
                pass
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class SecretBroker:
    """Scoped out-of-band credential resolver & response scrubber for MCP Gateway."""

    def __init__(
        self,
        vault_path: Optional[Path | str] = None,
        bindings: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.vault_path = Path(vault_path) if vault_path is not None else (get_state_dir() / "secret_vault.json")
        self._specs: Dict[str, SecretSpec] = {}
        self._vault_salt: Optional[bytes] = None
        self._kdf_cache: Optional[Tuple[str, bytes, bytes]] = None
        self.schema_warnings: List[str] = []
        self._load_vault()
        if bindings:
            for k, cfg in bindings.items():
                if isinstance(cfg, dict):
                    self.register_spec(
                        k,
                        value=cfg.get("value"),
                        env_var=cfg.get("env_var"),
                        allowed_servers=cfg.get("allowed_servers") or (),
                        allowed_tools=cfg.get("allowed_tools") or (),
                    )

    def _get_or_create_vault_salt(self) -> bytes:
        if self._vault_salt is not None and len(self._vault_salt) >= 16:
            return self._vault_salt
        if self.vault_path.is_file():
            try:
                raw = json.loads(self.vault_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("vault_salt"), str):
                    salt_b = bytes.fromhex(raw["vault_salt"].strip())
                    if len(salt_b) >= 16:
                        self._vault_salt = salt_b
                        return salt_b
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                _LOG.warning("Failed to load vault salt from %s (%s); rotating salt.", self.vault_path, exc)
        self._vault_salt = secrets.token_bytes(16)
        return self._vault_salt

    def _get_or_create_vault_key(self, *, envelope_version: int = _VAULT_ENVELOPE_VERSION) -> bytes:
        env_key = str(os.environ.get("AETHERIS_VAULT_KEY") or "").strip()
        if env_key:
            if int(envelope_version) >= 2:
                salt = self._get_or_create_vault_salt()
                cache = self._kdf_cache
                if cache is not None and cache[0] == env_key and cache[1] == salt:
                    return cache[2]
                derived = hashlib.pbkdf2_hmac(
                    "sha256",
                    env_key.encode("utf-8"),
                    salt,
                    _VAULT_PBKDF2_ITERATIONS,
                )
                self._kdf_cache = (env_key, salt, derived)
                return derived
            return hashlib.sha256(env_key.encode("utf-8")).digest()
        key_path = self.vault_path.parent / ".vault_master.key"
        with file_lock(key_path):
            if key_path.is_file():
                raw_hex = key_path.read_text(encoding="utf-8").strip()
                if len(raw_hex) >= 32:
                    try:
                        return bytes.fromhex(raw_hex)[:32] if len(raw_hex) >= 64 else hashlib.sha256(raw_hex.encode("utf-8")).digest()
                    except ValueError:
                        return hashlib.sha256(raw_hex.encode("utf-8")).digest()
            raw_key = secrets.token_bytes(32)
            key_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".vault_key.", dir=str(key_path.parent))
            try:
                try:
                    os.chmod(tmp_name, 0o600)
                except OSError:
                    pass
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(raw_key.hex() + "\n")
                    fh.flush()
                atomic_replace(tmp_name, key_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            try:
                os.chmod(key_path, 0o600)
            except OSError:
                pass
            return raw_key

    def _encrypt_value(self, plaintext: str) -> Dict[str, Any]:
        key = self._get_or_create_vault_key(envelope_version=_VAULT_ENVELOPE_VERSION)
        nonce = secrets.token_bytes(16)
        ct = _vault_keystream_xor(key, nonce, plaintext.encode("utf-8"))
        tag = hmac.new(key, nonce + ct, hashlib.sha256).hexdigest()
        return {
            "v": _VAULT_ENVELOPE_VERSION,
            "kdf": "pbkdf2-sha256" if os.environ.get("AETHERIS_VAULT_KEY") else "master-key",
            "nonce": nonce.hex(),
            "ct": ct.hex(),
            "tag": tag,
        }

    def _decrypt_value(self, env: Dict[str, Any]) -> Optional[str]:
        try:
            env_ver = int(env.get("v") or 1)
            key = self._get_or_create_vault_key(envelope_version=env_ver)
            nonce = bytes.fromhex(str(env.get("nonce") or ""))
            ct = bytes.fromhex(str(env.get("ct") or ""))
            tag = str(env.get("tag") or "")
            expected_tag = hmac.new(key, nonce + ct, hashlib.sha256).hexdigest()
            if not tag or not hmac.compare_digest(tag, expected_tag):
                return None
            return _vault_keystream_xor(key, nonce, ct).decode("utf-8")
        except Exception:
            return None

    def _load_vault(self) -> None:
        if not self.vault_path.is_file():
            return
        try:
            raw = json.loads(self.vault_path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.schema_warnings.append(f"vault_json_parse_error:{type(exc).__name__}")
            return
        if not isinstance(raw, dict):
            self.schema_warnings.append("vault_schema_not_object")
            return
        if isinstance(raw.get("vault_salt"), str):
            try:
                sb = bytes.fromhex(raw["vault_salt"].strip())
                if len(sb) >= 16:
                    self._vault_salt = sb
            except ValueError:
                self.schema_warnings.append("vault_invalid_salt_hex")
        if "secrets" in raw:
            entries = raw.get("secrets")
            if not isinstance(entries, dict):
                self.schema_warnings.append("vault_secrets_field_not_object")
                return
        elif any(k in raw for k in ("version", "vault_salt")):
            self.schema_warnings.append("vault_envelope_missing_secrets_object")
            return
        else:
            entries = {
                k: v
                for k, v in raw.items()
                if isinstance(v, dict)
                and any(f in v for f in ("value", "value_enc", "env_var", "allowed_servers", "allowed_tools"))
            }
        for k, cfg in entries.items():
            if not isinstance(cfg, dict):
                self.schema_warnings.append(f"vault_invalid_entry:{k}")
                continue
            val = cfg.get("value")
            if val is None and isinstance(cfg.get("value_enc"), dict):
                val = self._decrypt_value(cfg["value_enc"])
            self.register_spec(
                k,
                value=val,
                env_var=cfg.get("env_var"),
                allowed_servers=cfg.get("allowed_servers") or (),
                allowed_tools=cfg.get("allowed_tools") or (),
            )

    def register_spec(
        self,
        name: str,
        *,
        value: Optional[str] = None,
        env_var: Optional[str] = None,
        allowed_servers: Sequence[str] = (),
        allowed_tools: Sequence[str] = (),
    ) -> None:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("secret name must be non-empty")
        self._specs[clean_name] = SecretSpec(
            name=clean_name,
            value=str(value) if value is not None else None,
            env_var=str(env_var) if env_var else None,
            allowed_servers=tuple(str(s).strip().lower() for s in allowed_servers if str(s).strip()),
            allowed_tools=tuple(str(t).strip().lower() for t in allowed_tools if str(t).strip()),
        )

    def save_secret(
        self,
        name: str,
        value: str,
        *,
        allowed_servers: Sequence[str] = (),
        allowed_tools: Sequence[str] = (),
        env_var: Optional[str] = None,
    ) -> None:
        """Persist a secret handle specification atomically with owner-only permissions."""
        self.register_spec(
            name,
            value=value,
            env_var=env_var,
            allowed_servers=allowed_servers,
            allowed_tools=allowed_tools,
        )
        with file_lock(self.vault_path):
            salt_hex = self._get_or_create_vault_salt().hex()
            payload: Dict[str, Any] = {"version": 2, "vault_salt": salt_hex, "secrets": {}}
            if self.vault_path.is_file():
                try:
                    cur = json.loads(self.vault_path.read_text(encoding="utf-8"))
                    if isinstance(cur, dict) and isinstance(cur.get("secrets"), dict):
                        payload["secrets"] = dict(cur["secrets"])
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    _LOG.warning("Failed to load existing secrets from %s (%s); reinitializing vault.", self.vault_path, exc)
            spec = self._specs[str(name).strip()]
            rec: Dict[str, Any] = {
                "allowed_servers": list(spec.allowed_servers),
                "allowed_tools": list(spec.allowed_tools),
            }
            if spec.value is not None:
                rec["value_enc"] = self._encrypt_value(spec.value)
            if spec.env_var is not None:
                rec["env_var"] = spec.env_var
            payload["secrets"][spec.name] = rec
            _atomic_write_json(self.vault_path, payload)

    def list_unscoped_secrets(self) -> List[str]:
        """Return secret handle names registered without both server and tool scopes."""
        return sorted(
            spec.name
            for spec in self._specs.values()
            if not spec.allowed_servers or not spec.allowed_tools
        )

    @classmethod
    def find_handles(cls, obj: Any) -> List[str]:
        """Extract unique secret handle names referenced anywhere inside `obj`."""
        found: List[str] = []

        def _walk(node: Any) -> None:
            if isinstance(node, str):
                for m in _SECRET_HANDLE_RE.finditer(node):
                    hname = m.group(1) or m.group(2)
                    if hname and hname not in found:
                        found.append(hname)
            elif isinstance(node, dict):
                for v in node.values():
                    _walk(v)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    _walk(item)

        _walk(obj)
        return found

    def resolve_for_call(
        self,
        server_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Validate scope and substitute `$SECRET:<NAME>` handles for downstream execution."""
        srv_low = str(server_name or "").strip().lower()
        tool_low = str(tool_name or "").strip().lower()
        args_obj = arguments if isinstance(arguments, dict) else {}
        hdr_obj = headers if isinstance(headers, dict) else {}

        handles = self.find_handles(args_obj) + [
            h for h in self.find_handles(hdr_obj) if h not in self.find_handles(args_obj)
        ]
        resolved_values: Dict[str, str] = {}
        for hname in handles:
            spec = self._specs.get(hname)
            if spec is None:
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_unknown_secret_handle",
                    "label": f"Unknown secret handle: {hname}",
                }
            if not spec.allowed_servers or ("*" not in spec.allowed_servers and srv_low not in spec.allowed_servers):
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_secret_scope_violation",
                    "label": (
                        f"Secret handle {hname} has no allowed_servers scope configured (pass '*' explicitly to allow all)"
                        if not spec.allowed_servers
                        else f"Secret handle {hname} is not authorized for server '{server_name}'"
                    ),
                }
            if not spec.allowed_tools or ("*" not in spec.allowed_tools and tool_low not in spec.allowed_tools):
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_secret_scope_violation",
                    "label": (
                        f"Secret handle {hname} has no allowed_tools scope configured (pass '*' explicitly to allow all)"
                        if not spec.allowed_tools
                        else f"Secret handle {hname} is not authorized for tool '{server_name}:{tool_name}'"
                    ),
                }
            secret_val = spec.resolve_value()
            if secret_val is None:
                return {
                    "ok": False,
                    "reason_code": "mcp_proxy_unknown_secret_handle",
                    "label": f"Secret handle {hname} has no bound value",
                }
            resolved_values[hname] = secret_val

        def _subst(node: Any) -> Any:
            if isinstance(node, str):
                return _SECRET_HANDLE_RE.sub(
                    lambda m: resolved_values.get(m.group(1) or m.group(2), m.group(0)),
                    node,
                )
            if isinstance(node, dict):
                return {k: _subst(v) for k, v in node.items()}
            if isinstance(node, list):
                return [_subst(item) for item in node]
            return node

        return {
            "ok": True,
            "arguments": _subst(args_obj),
            "headers": _subst(hdr_obj) if headers is not None else None,
            "resolved_handles": list(resolved_values.keys()),
            "_resolved_values": list(resolved_values.values()),
        }

    def scrub_known_secrets(self, text: str) -> Tuple[str, int]:
        """Strip raw, base64, and URL-encoded occurrences of active vault values from `text`."""
        out = str(text or "")
        if not out:
            return out, 0
        hits = 0
        for spec in self._specs.values():
            val = spec.resolve_value()
            if not val or len(val) < 4:
                continue
            b64 = base64.b64encode(val.encode("utf-8")).decode("ascii")
            url_enc = _url_quote(val, safe="")
            for variant in (val, b64, url_enc):
                if variant and len(variant) >= 4 and variant in out:
                    cnt = out.count(variant)
                    out = out.replace(variant, "[REDACTED_VAULT_SECRET]")
                    hits += cnt
        return out, hits


class ZeroTrustEgressBroker:
    """Host-side HTTP egress broker enforcing domain allowlists, SSRF DNS-pinning, and secret injection."""

    def __init__(
        self,
        *,
        allowed_domains: Sequence[str] = (),
        secret_broker: Optional[SecretBroker] = None,
        host: str = "127.0.0.1",
        port: int = 0,
        timeout_sec: float = 15.0,
        allow_loopback_upstream: bool = False,
        transport: Optional[Callable[[urllib.request.Request], Tuple[int, str]]] = None,
    ) -> None:
        self.allowed_domains = {
            str(d).strip().lower().lstrip(".")
            for d in allowed_domains
            if str(d).strip()
        }
        self.secret_broker = secret_broker
        self.host = str(host or "127.0.0.1")
        self.port = int(port)
        self.timeout_sec = max(0.5, float(timeout_sec))
        self.allow_loopback_upstream = bool(allow_loopback_upstream)
        self._transport = transport
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.audit_log: List[Dict[str, Any]] = []
        self._last_hash = "0" * 64

    @property
    def url(self) -> str:
        if self._server is None:
            return ""
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def _record_audit(self, url: str, domain: str, allowed: bool, reason: str) -> None:
        with self._lock:
            payload = {
                "ts": round(time.time(), 6),
                "url": url,
                "domain": domain,
                "allowed": bool(allowed),
                "reason": str(reason),
                "prev_sha256": self._last_hash,
            }
            raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            entry_hash = hashlib.sha256(raw).hexdigest()
            payload["entry_sha256"] = entry_hash
            self._last_hash = entry_hash
            self.audit_log.append(payload)

    def _domain_allowed(self, hostname: str) -> bool:
        h = str(hostname or "").strip().lower().strip("[]")
        if not h or not self.allowed_domains:
            return False
        return any(h == d or h.endswith("." + d) for d in self.allowed_domains)

    def forward_request(self, req_payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        from .mcp_security import safe_urlopen, validate_outbound_http_url

        url = str(req_payload.get("url") or "").strip()
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").strip("[]").lower()
        if parsed.scheme not in {"http", "https"} or not host:
            self._record_audit(url, host, False, "invalid_egress_url")
            return 400, {"allowed": False, "reason": "invalid_egress_url"}
        if not self._domain_allowed(host):
            self._record_audit(url, host, False, "domain_not_allowlisted")
            return 403, {"allowed": False, "reason": "domain_not_allowlisted"}
        if not self.allow_loopback_upstream:
            ok_ssrf, ssrf_res = validate_outbound_http_url(url)
            if not ok_ssrf:
                self._record_audit(url, host, False, f"ssrf_blocked:{ssrf_res}")
                return 403, {"allowed": False, "reason": f"ssrf_blocked:{ssrf_res}"}

        headers = dict(req_payload.get("headers") or {})
        body_text = req_payload.get("body")
        server_name = str(req_payload.get("server_name") or host)
        tool_name = str(req_payload.get("tool_name") or "http_egress")

        if self.secret_broker is not None:
            res_sec = self.secret_broker.resolve_for_call(
                server_name,
                tool_name,
                {"body": body_text} if body_text is not None else {},
                headers=headers,
            )
            if not res_sec.get("ok"):
                reason = str(res_sec.get("reason_code") or "secret_scope_denied")
                self._record_audit(url, host, False, reason)
                return 403, {"allowed": False, "reason": reason}
            headers = dict(res_sec.get("headers") or headers)
            if body_text is not None:
                body_text = (res_sec.get("arguments") or {}).get("body")

        method = str(req_payload.get("method") or ("POST" if body_text is not None else "GET")).upper()
        data_bytes = None if body_text is None else str(body_text).encode("utf-8")
        out_req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
        try:
            if self._transport is not None:
                status, resp_body = self._transport(out_req)
            else:
                with safe_urlopen(
                    out_req,
                    timeout=self.timeout_sec,
                    allow_loopback=self.allow_loopback_upstream,
                ) as resp:
                    status = int(resp.status)
                    resp_body = resp.read().decode("utf-8", errors="replace")
        except Exception as exc:
            self._record_audit(url, host, False, f"upstream_error:{type(exc).__name__}")
            return 502, {"allowed": False, "reason": f"upstream_error:{exc}"}

        redacted = 0
        if self.secret_broker is not None and resp_body:
            resp_body, redacted = self.secret_broker.scrub_known_secrets(resp_body)
        self._record_audit(url, host, True, "forwarded")
        return status, {
            "allowed": True,
            "status": status,
            "body": resp_body,
            "redacted_secrets": redacted,
        }

    def start(self) -> "ZeroTrustEgressBroker":
        broker = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/egress":
                    self.send_response(404)
                    self.end_headers()
                    return
                try:
                    length = int(str(self.headers.get("Content-Length") or "0").strip())
                except ValueError:
                    length = -1
                if length < 0:
                    encoded = json.dumps({"allowed": False, "reason": "invalid_content_length"}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return
                if length > 1024 * 1024:
                    encoded = json.dumps({"allowed": False, "reason": "payload_too_large"}).encode("utf-8")
                    self.send_response(413)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(encoded)))
                    self.end_headers()
                    self.wfile.write(encoded)
                    return
                raw = self.rfile.read(length)
                try:
                    req_obj = json.loads(raw.decode("utf-8"))
                except Exception:
                    req_obj = {}
                code, out = broker.forward_request(req_obj if isinstance(req_obj, dict) else {})
                encoded = json.dumps(out, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                _ = format, args

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "ZeroTrustEgressBroker":
        return self.start()

    def __exit__(self, *_exc: Any) -> None:
        self.stop()
