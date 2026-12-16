"""Rust `aetheris-gate` fast-path binary locator, command builder, and stdlib ctypes RT FFI shim."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_F64_PTR = ctypes.POINTER(ctypes.c_double)
_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_I8_PTR = ctypes.POINTER(ctypes.c_int8)
_I32_PTR = ctypes.POINTER(ctypes.c_int32)
_U64_PTR = ctypes.POINTER(ctypes.c_uint64)
_USIZE_PTR = ctypes.POINTER(ctypes.c_size_t)

_NATIVE_BYTEORDERS = ("=", "|", "<" if sys.byteorder == "little" else ">")

_STATUS_CODE_TO_STR: Dict[int, str] = {
    0: "safe",
    1: "unsafe_no_solution",
    2: "simplex_braking_engaged",
    -1: "invalid_input",
    -2: "dim_mismatch",
}

_LOCK = threading.Lock()
_CDLL_CACHE: Dict[str, ctypes.CDLL] = {}
_DEFAULT_INSTANCE: Optional["NativeRTGateLib"] = None


def find_aetheris_gate(repo_root: Optional[Path] = None) -> Optional[str]:
    """Locate the native ``aetheris-gate`` binary if installed or built locally."""
    env_bin = str(os.getenv("AETHERIS_GATE_BIN") or "").strip()
    if env_bin:
        cand = Path(env_bin).expanduser()
        if cand.is_file():
            return str(cand)

    on_path = shutil.which("aetheris-gate")
    if on_path:
        return on_path

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    exe_name = "aetheris-gate.exe" if os.name == "nt" else "aetheris-gate"
    pkg_bin = Path(__file__).resolve().parents[1] / "_bin" / exe_name
    if pkg_bin.is_file():
        return str(pkg_bin)
    for profile_dir in ("release", "debug"):
        local_bin = root / "rust" / "aetheris-gate" / "target" / profile_dir / exe_name
        if local_bin.is_file():
            return str(local_bin)
    return None


def find_aetheris_gate_cdylib(repo_root: Optional[Path] = None) -> Optional[str]:
    """Locate the native ``aetheris_gate`` shared library (``.dll`` / ``.dylib`` / ``.so``)."""
    env_lib = str(os.getenv("AETHERIS_GATE_CDYLIB") or "").strip()
    if env_lib:
        cand = Path(env_lib).expanduser()
        if cand.is_file():
            return str(cand)

    if os.name == "nt":
        lib_name = "aetheris_gate.dll"
    elif sys.platform == "darwin":
        lib_name = "libaetheris_gate.dylib"
    else:
        lib_name = "libaetheris_gate.so"

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    pkg_lib = Path(__file__).resolve().parents[1] / "_bin" / lib_name
    if pkg_lib.is_file():
        return str(pkg_lib)
    for profile_dir in ("release", "debug"):
        local_lib = root / "rust" / "aetheris-gate" / "target" / profile_dir / lib_name
        if local_lib.is_file():
            return str(local_lib)
    return None


def _packaged_gate_available() -> bool:
    """True when this distribution ships the native gate in ``_bin`` (not just a dev build)."""
    if os.name == "nt":
        lib_name = "aetheris_gate.dll"
    elif sys.platform == "darwin":
        lib_name = "libaetheris_gate.dylib"
    else:
        lib_name = "libaetheris_gate.so"
    return (Path(__file__).resolve().parents[1] / "_bin" / lib_name).is_file()


def build_hook_command(
    host: str,
    *,
    event_args: List[str],
    extra_args: List[str],
    use_rust_shim: Optional[bool] = None,
    auto_daemon: bool = True,
    repo_root: Optional[Path] = None,
) -> Tuple[str, List[str]]:
    """Build ``(executable, argv)`` preferring ``aetheris-gate --auto-daemon`` when enabled.

    ``use_rust_shim=None`` (the default) is Rust-first *only when the native
    gate is actually shipped in this distribution's ``_bin`` directory*; a
    development checkout without it keeps using the Python hook. Explicit
    ``True``/``False`` always wins. Python is invoked with ``-I`` to prevent
    CWD shadowing.
    """
    if use_rust_shim is None:
        use_rust_shim = _packaged_gate_available()
    if use_rust_shim:
        gate_bin = find_aetheris_gate(repo_root=repo_root)
        if gate_bin:
            args = ["--auto-daemon"] if auto_daemon else []
            args.extend(["--host", host, *event_args, *extra_args])
            return gate_bin, args

    py = sys.executable.replace("\\", "/")
    return py, ["-I", "-m", "aetheris_microbrains.hook", "--host", host, *event_args, *extra_args]


def _is_c_contiguous_dtype(obj: Any, expected_name: str, expected_itemsize: int) -> bool:
    """Duck-typed check for C-contiguous native-endian buffer objects exposing ``.ctypes``."""
    ctypes_attr = getattr(obj, "ctypes", None)
    flags = getattr(obj, "flags", None)
    dtype = getattr(obj, "dtype", None)
    if ctypes_attr is None or flags is None or dtype is None:
        return False
    if not getattr(flags, "c_contiguous", False):
        return False
    if getattr(dtype, "name", None) != expected_name:
        return False
    if int(getattr(dtype, "itemsize", 0)) != expected_itemsize:
        return False
    if getattr(dtype, "byteorder", "=") not in _NATIVE_BYTEORDERS:
        return False
    return hasattr(ctypes_attr, "data_as")


def _as_f64_vec(vec: Any) -> Tuple[Any, int, Any]:
    """Return ``(c_double_ptr, length, keepalive)`` with zero-copy fast path for contiguous float64 arrays."""
    shape = getattr(vec, "shape", None)
    if shape is not None and _is_c_contiguous_dtype(vec, "float64", 8):
        if len(shape) == 1:
            n = int(shape[0])
            ptr = vec.ctypes.data_as(_F64_PTR) if n > 0 else None
            return ptr, n, vec
        if len(shape) == 2 and (shape[0] == 1 or shape[1] == 1):
            n = int(shape[0] * shape[1])
            ptr = vec.ctypes.data_as(_F64_PTR) if n > 0 else None
            return ptr, n, vec

    if shape is not None and len(shape) > 1 and hasattr(vec, "flat"):
        vals = [float(x) for x in vec.flat]
    else:
        vals = [float(x) for x in vec]
    n = len(vals)
    if n == 0:
        return None, 0, None
    buf = (ctypes.c_double * n)(*vals)
    return ctypes.cast(buf, _F64_PTR), n, buf


def _as_f64_matrix(
    a_rows: Any, expected_dim: int, expected_m: Optional[int] = None
) -> Tuple[Any, int, bool, Any]:
    """Return ``(c_double_ptr, m_barriers, dim_ok, keepalive)`` with zero-copy fast path for 2D float64 arrays."""
    if a_rows is None:
        return None, 0, True, None

    shape = getattr(a_rows, "shape", None)
    if shape is not None:
        if len(shape) == 2:
            m, cols = int(shape[0]), int(shape[1])
            if m == 0:
                return None, 0, (cols in (0, expected_dim)), None
            if cols != expected_dim:
                return None, m, False, None
            if _is_c_contiguous_dtype(a_rows, "float64", 8):
                return a_rows.ctypes.data_as(_F64_PTR), m, True, a_rows
            flat_vals = [float(x) for row in a_rows for x in row]
            buf = (ctypes.c_double * len(flat_vals))(*flat_vals)
            return ctypes.cast(buf, _F64_PTR), m, True, buf
        if len(shape) == 1:
            total = int(shape[0])
            if total == 0:
                return None, 0, True, None
            if expected_dim <= 0 or total % expected_dim != 0:
                return None, 0, False, None
            m = total // expected_dim
            if expected_m is not None and m != expected_m:
                return None, m, False, None
            if _is_c_contiguous_dtype(a_rows, "float64", 8):
                return a_rows.ctypes.data_as(_F64_PTR), m, True, a_rows
            flat_vals = [float(x) for x in a_rows]
            buf = (ctypes.c_double * total)(*flat_vals)
            return ctypes.cast(buf, _F64_PTR), m, True, buf
        return None, 0, False, None

    rows_seq = list(a_rows)
    if len(rows_seq) == 0:
        return None, 0, True, None

    first = rows_seq[0]
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        total = len(rows_seq)
        if expected_dim <= 0 or total % expected_dim != 0:
            return None, 0, False, None
        m = total // expected_dim
        if expected_m is not None and m != expected_m:
            return None, m, False, None
        vals = [float(x) for x in rows_seq]
        buf = (ctypes.c_double * total)(*vals)
        return ctypes.cast(buf, _F64_PTR), m, True, buf

    m = len(rows_seq)
    flat: List[float] = []
    for row in rows_seq:
        r_list = [float(x) for x in row]
        if len(r_list) != expected_dim:
            return None, m, False, None
        flat.extend(r_list)
    buf = (ctypes.c_double * len(flat))(*flat)
    return ctypes.cast(buf, _F64_PTR), m, True, buf


def _as_u8_buf(packed_bytes: Any) -> Tuple[Any, int, Any]:
    """Return ``(c_uint8_ptr, byte_len, keepalive)`` for bytes, bytearray, memoryview, or uint8 arrays."""
    if _is_c_contiguous_dtype(packed_bytes, "uint8", 1):
        n = int(getattr(packed_bytes, "size", len(packed_bytes)))
        ptr = packed_bytes.ctypes.data_as(_U8_PTR) if n > 0 else (ctypes.c_uint8 * 1)()
        return ctypes.cast(ptr, _U8_PTR), n, packed_bytes

    if isinstance(packed_bytes, bytearray):
        n = len(packed_bytes)
        buf = (ctypes.c_uint8 * max(n, 1)).from_buffer(packed_bytes) if n > 0 else (ctypes.c_uint8 * 1)()
        return ctypes.cast(buf, _U8_PTR), n, (packed_bytes, buf)

    if isinstance(packed_bytes, memoryview):
        raw = packed_bytes.tobytes()
        n = len(raw)
        buf = (ctypes.c_uint8 * max(n, 1)).from_buffer_copy(raw) if n > 0 else (ctypes.c_uint8 * 1)()
        return ctypes.cast(buf, _U8_PTR), n, buf

    if isinstance(packed_bytes, bytes):
        n = len(packed_bytes)
        buf = (ctypes.c_uint8 * max(n, 1)).from_buffer_copy(packed_bytes) if n > 0 else (ctypes.c_uint8 * 1)()
        return ctypes.cast(buf, _U8_PTR), n, buf

    vals = [int(b) & 0xFF for b in packed_bytes]
    n = len(vals)
    buf = (ctypes.c_uint8 * max(n, 1))(*vals) if n > 0 else (ctypes.c_uint8 * 1)()
    return ctypes.cast(buf, _U8_PTR), n, buf


def _as_i8_buf(x_int8: Any) -> Tuple[Any, int, Any]:
    """Return ``(c_int8_ptr, length, keepalive)`` with zero-copy fast path for contiguous int8 arrays."""
    if _is_c_contiguous_dtype(x_int8, "int8", 1):
        n = int(getattr(x_int8, "size", len(x_int8)))
        ptr = x_int8.ctypes.data_as(_I8_PTR) if n > 0 else (ctypes.c_int8 * 1)()
        return ctypes.cast(ptr, _I8_PTR), n, x_int8

    shape = getattr(x_int8, "shape", None)
    if shape is not None and len(shape) > 1 and hasattr(x_int8, "flat"):
        vals = [int(v) for v in x_int8.flat]
    else:
        vals = [int(v) for v in x_int8]
    n = len(vals)
    buf = (ctypes.c_int8 * max(n, 1))(*vals) if n > 0 else (ctypes.c_int8 * 1)()
    return ctypes.cast(buf, _I8_PTR), n, buf


def _coerce_u8_mut_ptr(buf_or_ptr: Any, buf_len: int) -> Tuple[Any, Any]:
    """Return ``(c_uint8_ptr, keepalive)`` for a ctypes pointer/array, address int, or writable buffer."""
    if buf_or_ptr is None:
        return None, None
    if isinstance(buf_or_ptr, int):
        return ctypes.cast(ctypes.c_void_p(buf_or_ptr), _U8_PTR), None
    if isinstance(buf_or_ptr, ctypes.Array):
        return ctypes.cast(buf_or_ptr, _U8_PTR), buf_or_ptr
    if isinstance(buf_or_ptr, ctypes._Pointer) or hasattr(buf_or_ptr, "contents"):
        return ctypes.cast(buf_or_ptr, _U8_PTR), buf_or_ptr
    if isinstance(buf_or_ptr, (bytearray, memoryview)):
        n = max(int(buf_len), 0)
        arr = (ctypes.c_uint8 * max(n, 1)).from_buffer(buf_or_ptr)
        return ctypes.cast(arr, _U8_PTR), arr
    ptr, _len, keep = _as_u8_buf(buf_or_ptr)
    return ptr, keep


def _configure_cdll_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    """Bind exact C-ABI ``argtypes`` and ``restype`` declarations on ``lib``."""
    lib.aetheris_rt_cbf_project.argtypes = [
        _F64_PTR,
        _F64_PTR,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _F64_PTR,
        _F64_PTR,
        _F64_PTR,
        ctypes.c_size_t,
        ctypes.c_double,
        _F64_PTR,
        _F64_PTR,
        _USIZE_PTR,
    ]
    lib.aetheris_rt_cbf_project.restype = ctypes.c_int32

    lib.aetheris_rt_cbf_filter_or_brake.argtypes = [
        _F64_PTR,
        _F64_PTR,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _F64_PTR,
        _F64_PTR,
        _F64_PTR,
        _F64_PTR,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_double,
        _F64_PTR,
        _F64_PTR,
        _USIZE_PTR,
    ]
    lib.aetheris_rt_cbf_filter_or_brake.restype = ctypes.c_int32

    lib.aetheris_rt_cbf_watchdog_scale.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
    ]
    lib.aetheris_rt_cbf_watchdog_scale.restype = ctypes.c_double

    lib.aetheris_rt_pd_cbf_clamp.argtypes = [
        _F64_PTR, _F64_PTR, ctypes.c_size_t, ctypes.c_size_t,
        _F64_PTR, _F64_PTR, _F64_PTR, _F64_PTR, _F64_PTR,
        _F64_PTR, _F64_PTR, _F64_PTR, _F64_PTR, _F64_PTR,
        _F64_PTR, _F64_PTR, ctypes.c_double, ctypes.c_size_t, ctypes.c_double,
        _F64_PTR, _F64_PTR, _USIZE_PTR,
    ]
    lib.aetheris_rt_pd_cbf_clamp.restype = ctypes.c_int32

    lib.aetheris_rt_ternary_matvec_i8.argtypes = [
        _U8_PTR,
        ctypes.c_size_t,
        _I8_PTR,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _I32_PTR,
    ]
    lib.aetheris_rt_ternary_matvec_i8.restype = ctypes.c_int32

    if hasattr(lib, "aetheris_rt_fk_min_clearance"):
        lib.aetheris_rt_fk_min_clearance.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_double,
        ]
        lib.aetheris_rt_fk_min_clearance.restype = ctypes.c_double

    if hasattr(lib, "aetheris_rt_fk_self_collision_clearance"):
        lib.aetheris_rt_fk_self_collision_clearance.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
        ]
        lib.aetheris_rt_fk_self_collision_clearance.restype = ctypes.c_double

    if hasattr(lib, "aetheris_rt_fk_floor_clearance"):
        lib.aetheris_rt_fk_floor_clearance.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_double,
        ]
        lib.aetheris_rt_fk_floor_clearance.restype = ctypes.c_double

    if hasattr(lib, "aetheris_rt_fk_tree_self_collision"):
        lib.aetheris_rt_fk_tree_self_collision.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _I32_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
        ]
        lib.aetheris_rt_fk_tree_self_collision.restype = ctypes.c_double

    if hasattr(lib, "aetheris_rt_fk_tree_self_collision_with_origins"):
        lib.aetheris_rt_fk_tree_self_collision_with_origins.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _I32_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
        ]
        lib.aetheris_rt_fk_tree_self_collision_with_origins.restype = ctypes.c_double

    if hasattr(lib, "aetheris_rt_fk_tree_obstacle_clearance"):
        lib.aetheris_rt_fk_tree_obstacle_clearance.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _I32_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_double,
        ]
        lib.aetheris_rt_fk_tree_obstacle_clearance.restype = ctypes.c_double

    try:
        lib.aetheris_rt_cbf_weighted_qp.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _U8_PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _USIZE_PTR,
        ]
        lib.aetheris_rt_cbf_weighted_qp.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_gjk_distance.argtypes = [
            _F64_PTR,
            ctypes.c_size_t,
            _F64_PTR,
            ctypes.c_size_t,
            _F64_PTR,
            _I32_PTR,
            _F64_PTR,
        ]
        lib.aetheris_rt_gjk_distance.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_esdf_query.argtypes = [
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _I32_PTR,
        ]
        lib.aetheris_rt_esdf_query.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_asmb_atomic_write.argtypes = [
            _U8_PTR,
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _F64_PTR,
            ctypes.c_size_t,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            _U64_PTR,
        ]
        lib.aetheris_rt_asmb_atomic_write.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_asmb_atomic_read.argtypes = [
            _U8_PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _U64_PTR,
            _U64_PTR,
            _U64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
        ]
        lib.aetheris_rt_asmb_atomic_read.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_swarm_cbf_filter.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            ctypes.c_double,
            ctypes.c_size_t,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            _USIZE_PTR,
        ]
        lib.aetheris_rt_swarm_cbf_filter.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_bus_current.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.aetheris_rt_bus_current.restype = ctypes.c_double
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_scale_bus_torques.argtypes = [
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _F64_PTR,
            _U8_PTR,
            ctypes.c_size_t,
            _F64_PTR,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            _F64_PTR,
            _F64_PTR,
            _I32_PTR,
        ]
        lib.aetheris_rt_scale_bus_torques.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_ed25519_verify.argtypes = [
            _U8_PTR,
            _U8_PTR,
            ctypes.c_size_t,
            _U8_PTR,
        ]
        lib.aetheris_rt_ed25519_verify.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_ed25519_validate_pubkey.argtypes = [_U8_PTR]
        lib.aetheris_rt_ed25519_validate_pubkey.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_ed25519_pubkey.argtypes = [_U8_PTR, _U8_PTR]
        lib.aetheris_rt_ed25519_pubkey.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_ed25519_sign.argtypes = [
            _U8_PTR,
            _U8_PTR,
            ctypes.c_size_t,
            _U8_PTR,
        ]
        lib.aetheris_rt_ed25519_sign.restype = ctypes.c_int32
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_iso15066_ssm_speed.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.aetheris_rt_iso15066_ssm_speed.restype = ctypes.c_double
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_iso15066_pfl_speed.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.aetheris_rt_iso15066_pfl_speed.restype = ctypes.c_double
    except AttributeError:
        pass

    try:
        lib.aetheris_rt_raised_cosine_blend.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        lib.aetheris_rt_raised_cosine_blend.restype = ctypes.c_double
    except AttributeError:
        pass

    return lib


class NativeRTGateLib:
    """Pure-stdlib ``ctypes.CDLL`` wrapper around the native ``aetheris_gate`` real-time C-ABI."""

    def __init__(
        self,
        cdylib_path: Optional[Union[str, Path]] = None,
        repo_root: Optional[Path] = None,
    ) -> None:
        resolved = (
            str(Path(cdylib_path).expanduser().resolve())
            if cdylib_path is not None
            else find_aetheris_gate_cdylib(repo_root=repo_root)
        )
        if not resolved or not Path(resolved).is_file():
            raise FileNotFoundError(
                "Could not locate native `aetheris_gate` shared library; build with "
                "`cargo build --release` in `rust/aetheris-gate` or set AETHERIS_GATE_CDYLIB."
            )
        norm_key = str(Path(resolved).resolve())
        with _LOCK:
            cached = _CDLL_CACHE.get(norm_key)
            if cached is None:
                cached = _configure_cdll_signatures(ctypes.CDLL(norm_key))
                _CDLL_CACHE[norm_key] = cached
        self.path: str = norm_key
        self._lib: ctypes.CDLL = cached

    @classmethod
    def get(cls, repo_root: Optional[Path] = None) -> Optional["NativeRTGateLib"]:
        """Return a cached singleton ``NativeRTGateLib`` if available, or ``None``."""
        global _DEFAULT_INSTANCE
        if repo_root is None and _DEFAULT_INSTANCE is not None and os.getenv("AETHERIS_GATE_CDYLIB") is None:
            return _DEFAULT_INSTANCE
        lib_path = find_aetheris_gate_cdylib(repo_root=repo_root)
        if not lib_path:
            return None
        try:
            inst = cls(cdylib_path=lib_path, repo_root=repo_root)
        except OSError:
            return None
        if repo_root is None and os.getenv("AETHERIS_GATE_CDYLIB") is None:
            with _LOCK:
                _DEFAULT_INSTANCE = inst
        return inst

    @classmethod
    def is_available(cls, repo_root: Optional[Path] = None) -> bool:
        """Return ``True`` when the native ``aetheris_gate`` shared library can be loaded."""
        return cls.get(repo_root=repo_root) is not None

    @property
    def has_weighted_qp(self) -> bool:
        """Return ``True`` when ``aetheris_rt_cbf_weighted_qp`` is exported by the loaded cdylib."""
        return hasattr(self._lib, "aetheris_rt_cbf_weighted_qp")

    @property
    def has_perception_3d(self) -> bool:
        """Return ``True`` when ``aetheris_rt_gjk_distance`` and ``aetheris_rt_esdf_query`` are exported."""
        return hasattr(self._lib, "aetheris_rt_gjk_distance") and hasattr(
            self._lib, "aetheris_rt_esdf_query"
        )

    @property
    def has_atomic_asmb(self) -> bool:
        """Return ``True`` when atomic ASMB Seqlock read/write symbols are exported."""
        return hasattr(self._lib, "aetheris_rt_asmb_atomic_write") and hasattr(
            self._lib, "aetheris_rt_asmb_atomic_read"
        )

    def cbf_project(
        self,
        A_rows: Any,
        b_vec: Any,
        u_nominal: Any,
        u_min: Any = None,
        u_max: Any = None,
        max_iters: int = 200,
        tol: float = 1e-9,
    ) -> Dict[str, Any]:
        """Project ``u_nominal`` onto ``{ A u >= b } ∩ [u_min, u_max]`` via zero-alloc native Dykstra."""
        u_ptr, dim, u_keep = _as_f64_vec(u_nominal)
        if dim == 0:
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "u_filtered": [],
                "min_barrier_slack": -1.0,
                "iterations": 0,
            }

        if b_vec is None:
            b_ptr, b_len, b_keep = None, 0, None
        else:
            b_ptr, b_len, b_keep = _as_f64_vec(b_vec)

        a_ptr, m_barriers, a_dim_ok, a_keep = _as_f64_matrix(
            A_rows, expected_dim=dim, expected_m=(b_len if b_len > 0 else None)
        )
        if not a_dim_ok or (m_barriers != b_len):
            u_fallback = [float(u_ptr[i]) for i in range(dim)]
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "u_filtered": u_fallback,
                "min_barrier_slack": -1.0,
                "iterations": 0,
            }

        if u_min is None:
            lo_ptr, lo_keep = None, None
        else:
            lo_ptr, lo_len, lo_keep = _as_f64_vec(u_min)
            if lo_len != dim:
                return {
                    "status": "dim_mismatch",
                    "status_code": -2,
                    "verified_safe": False,
                    "u_filtered": [float(u_ptr[i]) for i in range(dim)],
                    "min_barrier_slack": -1.0,
                    "iterations": 0,
                }

        if u_max is None:
            hi_ptr, hi_keep = None, None
        else:
            hi_ptr, hi_len, hi_keep = _as_f64_vec(u_max)
            if hi_len != dim:
                return {
                    "status": "dim_mismatch",
                    "status_code": -2,
                    "verified_safe": False,
                    "u_filtered": [float(u_ptr[i]) for i in range(dim)],
                    "min_barrier_slack": -1.0,
                    "iterations": 0,
                }

        u_out = (ctypes.c_double * dim)()
        out_slack = ctypes.c_double(0.0)
        out_iters = ctypes.c_size_t(0)

        rc = int(
            self._lib.aetheris_rt_cbf_project(
                a_ptr,
                b_ptr,
                ctypes.c_size_t(m_barriers),
                ctypes.c_size_t(dim),
                u_ptr,
                lo_ptr,
                hi_ptr,
                ctypes.c_size_t(max(0, int(max_iters))),
                ctypes.c_double(float(tol)),
                ctypes.cast(u_out, _F64_PTR),
                ctypes.byref(out_slack),
                ctypes.byref(out_iters),
            )
        )
        # Ensure zero-copy buffers stay alive across the C-ABI call
        _ = (u_keep, b_keep, a_keep, lo_keep, hi_keep)

        return {
            "status": _STATUS_CODE_TO_STR.get(rc, "invalid_input"),
            "status_code": rc,
            "verified_safe": rc == 0,
            "u_filtered": [float(u_out[i]) for i in range(dim)],
            "min_barrier_slack": float(out_slack.value) if rc in (0, 1, 2) else -1.0,
            "iterations": int(out_iters.value) if rc in (0, 1, 2) else 0,
        }

    def cbf_filter_or_brake(
        self,
        A_rows: Any,
        b_vec: Any,
        u_nominal: Any,
        u_min: Any = None,
        u_max: Any = None,
        q_dot: Any = None,
        kd: float = 2.0,
        max_iters: int = 200,
        tol: float = 1e-9,
    ) -> Dict[str, Any]:
        """Run native Dykstra CBF-QP projection with Simplex damping fallback (``-kd * q_dot``)."""
        u_ptr, dim, u_keep = _as_f64_vec(u_nominal)
        if dim == 0:
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "backup_engaged": False,
                "u_filtered": [],
                "min_barrier_slack": -1.0,
                "iterations": 0,
            }

        if b_vec is None:
            b_ptr, b_len, b_keep = None, 0, None
        else:
            b_ptr, b_len, b_keep = _as_f64_vec(b_vec)

        a_ptr, m_barriers, a_dim_ok, a_keep = _as_f64_matrix(
            A_rows, expected_dim=dim, expected_m=(b_len if b_len > 0 else None)
        )
        if not a_dim_ok or (m_barriers != b_len):
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "backup_engaged": False,
                "u_filtered": [float(u_ptr[i]) for i in range(dim)],
                "min_barrier_slack": -1.0,
                "iterations": 0,
            }

        if u_min is None:
            lo_ptr, lo_keep = None, None
        else:
            lo_ptr, lo_len, lo_keep = _as_f64_vec(u_min)
            if lo_len != dim:
                return {
                    "status": "dim_mismatch",
                    "status_code": -2,
                    "verified_safe": False,
                    "backup_engaged": False,
                    "u_filtered": [float(u_ptr[i]) for i in range(dim)],
                    "min_barrier_slack": -1.0,
                    "iterations": 0,
                }

        if u_max is None:
            hi_ptr, hi_keep = None, None
        else:
            hi_ptr, hi_len, hi_keep = _as_f64_vec(u_max)
            if hi_len != dim:
                return {
                    "status": "dim_mismatch",
                    "status_code": -2,
                    "verified_safe": False,
                    "backup_engaged": False,
                    "u_filtered": [float(u_ptr[i]) for i in range(dim)],
                    "min_barrier_slack": -1.0,
                    "iterations": 0,
                }

        if q_dot is None:
            q_zero = (ctypes.c_double * dim)()
            qd_ptr, qd_keep = ctypes.cast(q_zero, _F64_PTR), q_zero
        else:
            qd_ptr, qd_len, qd_keep = _as_f64_vec(q_dot)
            if qd_len != dim:
                return {
                    "status": "dim_mismatch",
                    "status_code": -2,
                    "verified_safe": False,
                    "backup_engaged": False,
                    "u_filtered": [float(u_ptr[i]) for i in range(dim)],
                    "min_barrier_slack": -1.0,
                    "iterations": 0,
                }

        u_out = (ctypes.c_double * dim)()
        out_slack = ctypes.c_double(0.0)
        out_iters = ctypes.c_size_t(0)

        rc = int(
            self._lib.aetheris_rt_cbf_filter_or_brake(
                a_ptr,
                b_ptr,
                ctypes.c_size_t(m_barriers),
                ctypes.c_size_t(dim),
                u_ptr,
                lo_ptr,
                hi_ptr,
                qd_ptr,
                ctypes.c_double(float(kd)),
                ctypes.c_size_t(max(0, int(max_iters))),
                ctypes.c_double(float(tol)),
                ctypes.cast(u_out, _F64_PTR),
                ctypes.byref(out_slack),
                ctypes.byref(out_iters),
            )
        )
        _ = (u_keep, b_keep, a_keep, lo_keep, hi_keep, qd_keep)

        return {
            "status": _STATUS_CODE_TO_STR.get(rc, "invalid_input"),
            "status_code": rc,
            "verified_safe": rc == 0,
            "backup_engaged": rc == 2,
            "u_filtered": [float(u_out[i]) for i in range(dim)],
            "min_barrier_slack": float(out_slack.value) if rc in (0, 1, 2) else -1.0,
            "iterations": int(out_iters.value) if rc in (0, 1, 2) else 0,
        }

    def pd_cbf_clamp(
        self,
        *,
        a_tau_rows: Any,
        b_tau_vec: Any,
        q: Any,
        q_dot: Any,
        q_des_nom: Any,
        q_dot_des: Any,
        tau_ff: Any,
        kp: Any,
        kd: Any,
        q_min: Any,
        q_max: Any,
        tau_max: Any,
        q_des_prev: Any = None,
        dq_max: Any = None,
        dt: float = 0.002,
        max_iters: int = 200,
        tol: float = 1e-9,
    ) -> Dict[str, Any]:
        q_ptr, dim, q_keep = _as_f64_vec(q)
        if q_ptr is None or dim <= 0:
            return {"status": "dim_mismatch", "status_code": -2, "verified_safe": False, "q_des_safe": []}
        qd_ptr, _, qd_keep = _as_f64_vec(q_dot)
        qn_ptr, _, qn_keep = _as_f64_vec(q_des_nom)
        qdn_ptr, _, qdn_keep = _as_f64_vec(q_dot_des)
        tff_ptr, _, tff_keep = _as_f64_vec(tau_ff)
        kp_ptr, _, kp_keep = _as_f64_vec(kp)
        kd_ptr, _, kd_keep = _as_f64_vec(kd)
        qlo_ptr, _, qlo_keep = _as_f64_vec(q_min)
        qhi_ptr, _, qhi_keep = _as_f64_vec(q_max)
        tmax_ptr, _, tmax_keep = _as_f64_vec(tau_max)
        qp_ptr, _, qp_keep = (None, 0, None) if q_des_prev is None else _as_f64_vec(q_des_prev)
        dqm_ptr, _, dqm_keep = (None, 0, None) if dq_max is None else _as_f64_vec(dq_max)
        b_ptr, m_b, b_keep = (None, 0, None) if b_tau_vec is None else _as_f64_vec(b_tau_vec)
        a_ptr, m_a, a_ok, a_keep = _as_f64_matrix(a_tau_rows, dim, expected_m=m_b if b_ptr is not None else None)
        if not a_ok or m_a != m_b:
            return {"status": "dim_mismatch", "status_code": -2, "verified_safe": False, "q_des_safe": []}

        q_out = (ctypes.c_double * dim)()
        out_slack = ctypes.c_double(0.0)
        out_iters = ctypes.c_size_t(0)
        rc = int(
            self._lib.aetheris_rt_pd_cbf_clamp(
                a_ptr, b_ptr, ctypes.c_size_t(m_a), ctypes.c_size_t(dim),
                q_ptr, qd_ptr, qn_ptr, qdn_ptr, tff_ptr, kp_ptr, kd_ptr,
                qlo_ptr, qhi_ptr, tmax_ptr, qp_ptr, dqm_ptr,
                ctypes.c_double(float(dt)), ctypes.c_size_t(max(0, int(max_iters))), ctypes.c_double(float(tol)),
                ctypes.cast(q_out, _F64_PTR), ctypes.byref(out_slack), ctypes.byref(out_iters),
            )
        )
        _ = (q_keep, qd_keep, qn_keep, qdn_keep, tff_keep, kp_keep, kd_keep, qlo_keep, qhi_keep, tmax_keep, qp_keep, dqm_keep, b_keep, a_keep)
        return {
            "status": _STATUS_CODE_TO_STR.get(rc, "invalid_input"),
            "status_code": rc,
            "verified_safe": rc == 0,
            "q_des_safe": [float(q_out[i]) for i in range(dim)],
            "min_barrier_slack": float(out_slack.value) if rc in (0, 1, 2) else -1.0,
            "iterations": int(out_iters.value) if rc in (0, 1, 2) else 0,
        }

    def watchdog_scale(self, age_ms: float, ttl_ms: float, ramp_ms: float) -> float:
        """Compute dead-man watchdog authority factor in ``[0.0, 1.0]``."""
        return float(
            self._lib.aetheris_rt_cbf_watchdog_scale(
                ctypes.c_double(float(age_ms)),
                ctypes.c_double(float(ttl_ms)),
                ctypes.c_double(float(ramp_ms)),
            )
        )

    def ternary_matvec_i8(
        self,
        packed_bytes: Any,
        x_int8: Any,
        out_features: int,
        in_features: int,
    ) -> List[int]:
        """Compute exact ``int32`` 2-bit packed ternary matrix-vector product via native C-ABI."""
        out_f = int(out_features)
        in_f = int(in_features)
        if out_f < 0 or in_f < 0:
            raise ValueError(f"Negative dimensions not allowed: ({out_f}, {in_f})")

        p_ptr, p_len, p_keep = _as_u8_buf(packed_bytes)
        x_ptr, x_len, x_keep = _as_i8_buf(x_int8)
        if x_len < in_f:
            raise ValueError(f"x_int8 length {x_len} is smaller than in_features={in_f}")

        out_buf = (ctypes.c_int32 * max(out_f, 1))()
        rc = int(
            self._lib.aetheris_rt_ternary_matvec_i8(
                p_ptr,
                ctypes.c_size_t(p_len),
                x_ptr,
                ctypes.c_size_t(in_f),
                ctypes.c_size_t(out_f),
                ctypes.cast(out_buf, _I32_PTR),
            )
        )
        _ = (p_keep, x_keep)
        if rc != 0:
            raise ValueError(
                f"aetheris_rt_ternary_matvec_i8 failed (rc={rc}) for shape=({out_f}, {in_f}), packed_len={p_len}"
            )
        return [int(out_buf[i]) for i in range(out_f)]

    def fk_min_clearance(
        self,
        offsets: Any,
        axes: Any,
        q: Any,
        link_radii: Any,
        obs_p0: Any,
        obs_p1: Any,
        obs_r: float,
    ) -> float:
        """Compute exact serial-chain FK + minimum capsule clearance via native Rust C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_fk_min_clearance"):
            raise AttributeError("cdylib missing aetheris_rt_fk_min_clearance; rebuild release cdylib")
        q_ptr, n_joints, q_keep = _as_f64_vec(q)
        r_ptr, r_len, r_keep = _as_f64_vec(link_radii)
        if n_joints == 0 or r_len != n_joints:
            return float("nan")
        off_ptr, off_rows, off_ok, off_keep = _as_f64_matrix(offsets, expected_dim=3, expected_m=n_joints)
        ax_ptr, ax_rows, ax_ok, ax_keep = _as_f64_matrix(axes, expected_dim=3, expected_m=n_joints)
        op0_ptr, op0_len, op0_keep = _as_f64_vec(obs_p0)
        op1_ptr, op1_len, op1_keep = _as_f64_vec(obs_p1)
        if not (off_ok and ax_ok and off_rows == n_joints and ax_rows == n_joints and op0_len == 3 and op1_len == 3):
            return float("nan")
        res = float(
            self._lib.aetheris_rt_fk_min_clearance(
                off_ptr,
                ax_ptr,
                q_ptr,
                r_ptr,
                ctypes.c_size_t(n_joints),
                op0_ptr,
                op1_ptr,
                ctypes.c_double(float(obs_r)),
            )
        )
        _ = (q_keep, r_keep, off_keep, ax_keep, op0_keep, op1_keep)
        return res

    def fk_self_collision_clearance(
        self,
        offsets: Any,
        axes: Any,
        q: Any,
        link_radii: Any,
    ) -> float:
        """Compute exact non-adjacent link-pair self-collision clearance via native Rust C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_fk_self_collision_clearance"):
            raise AttributeError("cdylib missing aetheris_rt_fk_self_collision_clearance; rebuild release cdylib")
        q_ptr, n_joints, q_keep = _as_f64_vec(q)
        r_ptr, r_len, r_keep = _as_f64_vec(link_radii)
        if n_joints == 0 or r_len != n_joints:
            return float("nan")
        off_ptr, off_rows, off_ok, off_keep = _as_f64_matrix(offsets, expected_dim=3, expected_m=n_joints)
        ax_ptr, ax_rows, ax_ok, ax_keep = _as_f64_matrix(axes, expected_dim=3, expected_m=n_joints)
        if not (off_ok and ax_ok and off_rows == n_joints and ax_rows == n_joints):
            return float("nan")
        res = float(
            self._lib.aetheris_rt_fk_self_collision_clearance(
                off_ptr, ax_ptr, q_ptr, r_ptr, ctypes.c_size_t(n_joints)
            )
        )
        _ = (q_keep, r_keep, off_keep, ax_keep)
        return res

    def fk_floor_clearance(
        self,
        offsets: Any,
        axes: Any,
        q: Any,
        link_radii: Any,
        floor_z: float = 0.0,
    ) -> float:
        """Compute minimum link height clearance above `z = floor_z` via native Rust C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_fk_floor_clearance"):
            raise AttributeError("cdylib missing aetheris_rt_fk_floor_clearance; rebuild release cdylib")
        q_ptr, n_joints, q_keep = _as_f64_vec(q)
        r_ptr, r_len, r_keep = _as_f64_vec(link_radii)
        if n_joints == 0 or r_len != n_joints:
            return float("nan")
        off_ptr, off_rows, off_ok, off_keep = _as_f64_matrix(offsets, expected_dim=3, expected_m=n_joints)
        ax_ptr, ax_rows, ax_ok, ax_keep = _as_f64_matrix(axes, expected_dim=3, expected_m=n_joints)
        if not (off_ok and ax_ok and off_rows == n_joints and ax_rows == n_joints):
            return float("nan")
        res = float(
            self._lib.aetheris_rt_fk_floor_clearance(
                off_ptr, ax_ptr, q_ptr, r_ptr, ctypes.c_size_t(n_joints), ctypes.c_double(float(floor_z))
            )
        )
        _ = (q_keep, r_keep, off_keep, ax_keep)
        return res

    def fk_tree_self_collision(
        self,
        offsets: Any,
        axes: Any,
        parents: Sequence[int],
        q: Any,
        link_radii: Any,
    ) -> float:
        """Compute branched kinematic-tree self-collision clearance via native Rust C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_fk_tree_self_collision"):
            raise AttributeError("cdylib missing aetheris_rt_fk_tree_self_collision; rebuild release cdylib")
        q_ptr, n_joints, q_keep = _as_f64_vec(q)
        r_ptr, r_len, r_keep = _as_f64_vec(link_radii)
        if n_joints == 0 or r_len != n_joints or len(parents) != n_joints:
            return float("nan")
        off_ptr, off_rows, off_ok, off_keep = _as_f64_matrix(offsets, expected_dim=3, expected_m=n_joints)
        ax_ptr, ax_rows, ax_ok, ax_keep = _as_f64_matrix(axes, expected_dim=3, expected_m=n_joints)
        if not (off_ok and ax_ok and off_rows == n_joints and ax_rows == n_joints):
            return float("nan")
        par_buf = (ctypes.c_int32 * n_joints)(*(int(p) for p in parents))
        par_ptr = ctypes.cast(par_buf, _I32_PTR)
        res = float(
            self._lib.aetheris_rt_fk_tree_self_collision(
                off_ptr, ax_ptr, par_ptr, q_ptr, r_ptr, ctypes.c_size_t(n_joints)
            )
        )
        _ = (q_keep, r_keep, off_keep, ax_keep, par_buf)
        return res

    def fk_tree_self_collision_with_origins(
        self,
        joint_origins: Any,
        link_vectors: Any,
        axes: Any,
        parents: Sequence[int],
        q: Any,
        link_radii: Any,
    ) -> float:
        """Compute branched kinematic-tree self-collision clearance with separated joint origins via native Rust C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_fk_tree_self_collision_with_origins"):
            raise AttributeError("cdylib missing aetheris_rt_fk_tree_self_collision_with_origins; rebuild release cdylib")
        q_ptr, n_joints, q_keep = _as_f64_vec(q)
        r_ptr, r_len, r_keep = _as_f64_vec(link_radii)
        if n_joints == 0 or r_len != n_joints or len(parents) != n_joints:
            return float("nan")
        org_ptr, org_rows, org_ok, org_keep = _as_f64_matrix(joint_origins, expected_dim=3, expected_m=n_joints)
        vec_ptr, vec_rows, vec_ok, vec_keep = _as_f64_matrix(link_vectors, expected_dim=3, expected_m=n_joints)
        ax_ptr, ax_rows, ax_ok, ax_keep = _as_f64_matrix(axes, expected_dim=3, expected_m=n_joints)
        if not (org_ok and vec_ok and ax_ok and org_rows == n_joints and vec_rows == n_joints and ax_rows == n_joints):
            return float("nan")
        par_buf = (ctypes.c_int32 * n_joints)(*(int(p) for p in parents))
        par_ptr = ctypes.cast(par_buf, _I32_PTR)
        res = float(
            self._lib.aetheris_rt_fk_tree_self_collision_with_origins(
                org_ptr, vec_ptr, ax_ptr, par_ptr, q_ptr, r_ptr, ctypes.c_size_t(n_joints)
            )
        )
        _ = (q_keep, r_keep, org_keep, vec_keep, ax_keep, par_buf)
        return res

    def fk_tree_obstacle_clearance(
        self,
        offsets: Any,
        axes: Any,
        parents: Sequence[int],
        q: Any,
        link_radii: Any,
        obs_p0: Any,
        obs_p1: Any,
        obs_r: float,
    ) -> float:
        """Compute branched kinematic-tree obstacle clearance via native Rust C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_fk_tree_obstacle_clearance"):
            raise AttributeError("cdylib missing aetheris_rt_fk_tree_obstacle_clearance; rebuild release cdylib")
        q_ptr, n_joints, q_keep = _as_f64_vec(q)
        r_ptr, r_len, r_keep = _as_f64_vec(link_radii)
        if n_joints == 0 or r_len != n_joints or len(parents) != n_joints:
            return float("nan")
        off_ptr, off_rows, off_ok, off_keep = _as_f64_matrix(offsets, expected_dim=3, expected_m=n_joints)
        ax_ptr, ax_rows, ax_ok, ax_keep = _as_f64_matrix(axes, expected_dim=3, expected_m=n_joints)
        op0_ptr, op0_len, op0_keep = _as_f64_vec(obs_p0)
        op1_ptr, op1_len, op1_keep = _as_f64_vec(obs_p1)
        if not (off_ok and ax_ok and off_rows == n_joints and ax_rows == n_joints and op0_len == 3 and op1_len == 3):
            return float("nan")
        par_buf = (ctypes.c_int32 * n_joints)(*(int(p) for p in parents))
        par_ptr = ctypes.cast(par_buf, _I32_PTR)
        res = float(
            self._lib.aetheris_rt_fk_tree_obstacle_clearance(
                off_ptr, ax_ptr, par_ptr, q_ptr, r_ptr, ctypes.c_size_t(n_joints),
                op0_ptr, op1_ptr, ctypes.c_double(float(obs_r)),
            )
        )
        _ = (q_keep, r_keep, off_keep, ax_keep, par_buf, op0_keep, op1_keep)
        return res

    def weighted_qp_solve(
        self,
        h_diag: Any,
        c_vec: Any,
        a_rows: Any,
        b_vec: Any,
        hard_flags: Any,
        *,
        slack_weight: float = 50.0,
        u_min: Any = None,
        u_max: Any = None,
        max_iters: int = 200,
        tol: float = 1e-7,
    ) -> Dict[str, Any]:
        """Solve diagonal-weighted CBF-QP with hard/soft barrier slack priorities via native C-ABI."""
        if not self.has_weighted_qp:
            raise AttributeError("cdylib missing aetheris_rt_cbf_weighted_qp; rebuild release cdylib")

        h_ptr, dim, h_keep = _as_f64_vec(h_diag)
        if dim == 0:
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "u_filtered": [],
                "min_hard_slack": -1.0,
                "min_soft_slack": -1.0,
                "iterations": 0,
            }

        c_ptr, c_len, c_keep = _as_f64_vec(c_vec)
        if c_len != dim:
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "u_filtered": [],
                "min_hard_slack": -1.0,
                "min_soft_slack": -1.0,
                "iterations": 0,
            }

        if b_vec is None:
            b_ptr, b_len, b_keep = None, 0, None
        else:
            b_ptr, b_len, b_keep = _as_f64_vec(b_vec)

        a_ptr, m_barriers, a_dim_ok, a_keep = _as_f64_matrix(
            a_rows, expected_dim=dim, expected_m=(b_len if b_len > 0 else None)
        )
        if not a_dim_ok or (m_barriers != b_len):
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "u_filtered": [],
                "min_hard_slack": -1.0,
                "min_soft_slack": -1.0,
                "iterations": 0,
            }

        if hard_flags is None:
            hf_ptr, hf_len, hf_keep = None, 0, None
        else:
            hf_ptr, hf_len, hf_keep = _as_u8_buf(hard_flags)
            if m_barriers == 0 and hf_len == 0:
                hf_ptr = None
        if hf_len != m_barriers:
            return {
                "status": "dim_mismatch",
                "status_code": -2,
                "verified_safe": False,
                "u_filtered": [],
                "min_hard_slack": -1.0,
                "min_soft_slack": -1.0,
                "iterations": 0,
            }

        if u_min is None:
            lo_ptr, lo_keep = None, None
        else:
            lo_ptr, lo_len, lo_keep = _as_f64_vec(u_min)
            if lo_len != dim:
                return {
                    "status": "dim_mismatch",
                    "status_code": -2,
                    "verified_safe": False,
                    "u_filtered": [],
                    "min_hard_slack": -1.0,
                    "min_soft_slack": -1.0,
                    "iterations": 0,
                }

        if u_max is None:
            hi_ptr, hi_keep = None, None
        else:
            hi_ptr, hi_len, hi_keep = _as_f64_vec(u_max)
            if hi_len != dim:
                return {
                    "status": "dim_mismatch",
                    "status_code": -2,
                    "verified_safe": False,
                    "u_filtered": [],
                    "min_hard_slack": -1.0,
                    "min_soft_slack": -1.0,
                    "iterations": 0,
                }

        u_out = (ctypes.c_double * dim)()
        out_hard_slack = ctypes.c_double(0.0)
        out_soft_slack = ctypes.c_double(0.0)
        out_iters = ctypes.c_size_t(0)

        rc = int(
            self._lib.aetheris_rt_cbf_weighted_qp(
                h_ptr,
                c_ptr,
                a_ptr,
                b_ptr,
                hf_ptr,
                ctypes.c_size_t(m_barriers),
                ctypes.c_size_t(dim),
                ctypes.c_double(float(slack_weight)),
                lo_ptr,
                hi_ptr,
                ctypes.c_size_t(max(0, int(max_iters))),
                ctypes.c_double(float(tol)),
                ctypes.cast(u_out, _F64_PTR),
                ctypes.byref(out_hard_slack),
                ctypes.byref(out_soft_slack),
                ctypes.byref(out_iters),
            )
        )
        _ = (h_keep, c_keep, b_keep, a_keep, hf_keep, lo_keep, hi_keep)

        return {
            "status": _STATUS_CODE_TO_STR.get(rc, "invalid_input"),
            "status_code": rc,
            "verified_safe": rc == 0,
            "u_filtered": [float(u_out[i]) for i in range(dim)] if rc in (0, 1, 2) else [],
            "min_hard_slack": float(out_hard_slack.value) if rc in (0, 1, 2) else -1.0,
            "min_soft_slack": float(out_soft_slack.value) if rc in (0, 1, 2) else -1.0,
            "iterations": int(out_iters.value) if rc in (0, 1, 2) else 0,
        }

    def gjk_distance(self, verts_a: Any, verts_b: Any) -> Dict[str, Any]:
        """Compute 3D GJK convex-polytope distance and separating unit normal via native C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_gjk_distance"):
            raise AttributeError("cdylib missing aetheris_rt_gjk_distance; rebuild release cdylib")

        a_ptr, n_a, a_ok, a_keep = _as_f64_matrix(verts_a, expected_dim=3)
        b_ptr, n_b, b_ok, b_keep = _as_f64_matrix(verts_b, expected_dim=3)
        if not (a_ok and b_ok) or n_a == 0 or n_b == 0:
            return {
                "status": "dim_mismatch",
                "distance": 0.0,
                "intersecting": True,
                "normal": [0.0, 0.0, 1.0],
            }

        out_dist = ctypes.c_double(0.0)
        out_inter = ctypes.c_int32(1)
        out_norm = (ctypes.c_double * 3)(0.0, 0.0, 1.0)
        rc = int(
            self._lib.aetheris_rt_gjk_distance(
                a_ptr,
                ctypes.c_size_t(n_a),
                b_ptr,
                ctypes.c_size_t(n_b),
                ctypes.byref(out_dist),
                ctypes.byref(out_inter),
                ctypes.cast(out_norm, _F64_PTR),
            )
        )
        _ = (a_keep, b_keep)
        if rc != 0:
            return {
                "status": "dim_mismatch" if rc == -2 else "invalid_input",
                "distance": 0.0,
                "intersecting": True,
                "normal": [0.0, 0.0, 1.0],
            }
        return {
            "status": "ok",
            "distance": float(out_dist.value),
            "intersecting": bool(out_inter.value != 0),
            "normal": [float(out_norm[0]), float(out_norm[1]), float(out_norm[2])],
        }

    def esdf_query(
        self,
        grid_flat: Any,
        nx: int,
        ny: int,
        nz: int,
        voxel_size: float,
        origin: Any,
        point: Any,
    ) -> Dict[str, Any]:
        """Query trilinear 3D ESDF distance and unit gradient via native C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_esdf_query"):
            raise AttributeError("cdylib missing aetheris_rt_esdf_query; rebuild release cdylib")

        nx_i = int(nx)
        ny_i = int(ny)
        nz_i = int(nz)
        g_ptr, g_len, g_keep = _as_f64_vec(grid_flat)
        o_ptr, o_len, o_keep = _as_f64_vec(origin)
        p_ptr, p_len, p_keep = _as_f64_vec(point)
        if nx_i <= 0 or ny_i <= 0 or nz_i <= 0 or g_len < nx_i * ny_i * nz_i or o_len != 3 or p_len != 3:
            return {
                "status": "dim_mismatch",
                "distance": 0.0,
                "gradient": [0.0, 0.0, 1.0],
                "in_bounds": False,
            }

        out_dist = ctypes.c_double(0.0)
        out_grad = (ctypes.c_double * 3)(0.0, 0.0, 1.0)
        out_inb = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_esdf_query(
                g_ptr,
                ctypes.c_size_t(nx_i),
                ctypes.c_size_t(ny_i),
                ctypes.c_size_t(nz_i),
                ctypes.c_double(float(voxel_size)),
                o_ptr,
                p_ptr,
                ctypes.byref(out_dist),
                ctypes.cast(out_grad, _F64_PTR),
                ctypes.byref(out_inb),
            )
        )
        _ = (g_keep, o_keep, p_keep)
        if rc != 0:
            return {
                "status": "dim_mismatch" if rc == -2 else "invalid_input",
                "distance": 0.0,
                "gradient": [0.0, 0.0, 1.0],
                "in_bounds": False,
            }
        return {
            "status": "ok",
            "distance": float(out_dist.value),
            "gradient": [float(out_grad[0]), float(out_grad[1]), float(out_grad[2])],
            "in_bounds": bool(out_inb.value != 0),
        }

    def asmb_atomic_write(
        self,
        shm_buf_ptr: Any,
        shm_len: int,
        timestamp_ns: int,
        min_slack: float,
        tank_energy: float,
        watchdog_scale: float,
        state: Any,
        u_nominal: Any,
        u_filtered: Any,
    ) -> Dict[str, Any]:
        """Write one ASMB sensorimotor frame using atomic ``AtomicU64`` Release Seqlock semantics."""
        if not hasattr(self._lib, "aetheris_rt_asmb_atomic_write"):
            raise AttributeError("cdylib missing aetheris_rt_asmb_atomic_write; rebuild release cdylib")

        s_ptr, s_dim, s_keep = _as_f64_vec(state)
        un_ptr, c_dim1, un_keep = _as_f64_vec(u_nominal)
        uf_ptr, c_dim2, uf_keep = _as_f64_vec(u_filtered)
        if s_dim == 0 or c_dim1 == 0 or c_dim1 != c_dim2:
            return {"status": "dim_mismatch", "status_code": -2, "ok": False, "seq": 0}

        shm_len_i = max(0, int(shm_len))
        shm_ptr, shm_keep = _coerce_u8_mut_ptr(shm_buf_ptr, shm_len_i)
        out_seq = ctypes.c_uint64(0)
        try:
            rc = int(
                self._lib.aetheris_rt_asmb_atomic_write(
                    shm_ptr,
                    ctypes.c_size_t(shm_len_i),
                    ctypes.c_uint64(int(timestamp_ns)),
                    ctypes.c_double(float(min_slack)),
                    ctypes.c_double(float(tank_energy)),
                    ctypes.c_double(float(watchdog_scale)),
                    s_ptr,
                    ctypes.c_size_t(s_dim),
                    un_ptr,
                    uf_ptr,
                    ctypes.c_size_t(c_dim1),
                    ctypes.byref(out_seq),
                )
            )
        finally:
            shm_keep = None
            _ = (s_keep, un_keep, uf_keep, shm_keep)

        return {
            "status": "ok" if rc == 0 else ("dim_mismatch" if rc == -2 else "invalid_input"),
            "status_code": rc,
            "ok": rc == 0,
            "seq": int(out_seq.value) if rc == 0 else 0,
        }

    def asmb_atomic_read(
        self,
        shm_buf_ptr: Any,
        shm_len: int,
        state_dim: int,
        control_dim: int,
        max_retries: int = 64,
    ) -> Optional[Dict[str, Any]]:
        """Read the latest consistent ASMB sensorimotor frame using atomic ``AtomicU64`` Acquire Seqlock."""
        if not hasattr(self._lib, "aetheris_rt_asmb_atomic_read"):
            raise AttributeError("cdylib missing aetheris_rt_asmb_atomic_read; rebuild release cdylib")

        sdim = int(state_dim)
        cdim = int(control_dim)
        if sdim <= 0 or cdim <= 0:
            raise ValueError(f"state_dim and control_dim must be >= 1, got ({sdim}, {cdim})")

        shm_len_i = max(0, int(shm_len))
        shm_ptr, shm_keep = _coerce_u8_mut_ptr(shm_buf_ptr, shm_len_i)
        out_seq = ctypes.c_uint64(0)
        out_frame_index = ctypes.c_uint64(0)
        out_ts = ctypes.c_uint64(0)
        out_slack = ctypes.c_double(0.0)
        out_tank = ctypes.c_double(0.0)
        out_wd = ctypes.c_double(0.0)
        out_state = (ctypes.c_double * sdim)()
        out_unom = (ctypes.c_double * cdim)()
        out_ufilt = (ctypes.c_double * cdim)()
        try:
            rc = int(
                self._lib.aetheris_rt_asmb_atomic_read(
                    shm_ptr,
                    ctypes.c_size_t(shm_len_i),
                    ctypes.c_size_t(sdim),
                    ctypes.c_size_t(cdim),
                    ctypes.c_size_t(max(1, int(max_retries))),
                    ctypes.byref(out_seq),
                    ctypes.byref(out_frame_index),
                    ctypes.byref(out_ts),
                    ctypes.byref(out_slack),
                    ctypes.byref(out_tank),
                    ctypes.byref(out_wd),
                    ctypes.cast(out_state, _F64_PTR),
                    ctypes.cast(out_unom, _F64_PTR),
                    ctypes.cast(out_ufilt, _F64_PTR),
                )
            )
        finally:
            shm_keep = None
            _ = shm_keep

        if rc == 1:
            return None
        if rc < 0:
            raise ValueError(f"aetheris_rt_asmb_atomic_read failed (rc={rc})")
        return {
            "status": "ok",
            "status_code": 0,
            "seq": int(out_seq.value),
            "frame_index": int(out_frame_index.value),
            "timestamp_ns": int(out_ts.value),
            "min_barrier_slack": float(out_slack.value),
            "tank_energy": float(out_tank.value),
            "watchdog_scale": float(out_wd.value),
            "state": [float(out_state[i]) for i in range(sdim)],
            "u_nominal": [float(out_unom[i]) for i in range(cdim)],
            "u_filtered": [float(out_ufilt[i]) for i in range(cdim)],
        }

    def swarm_cbf_filter(
        self,
        ego_pos: Sequence[float],
        ego_vel: Sequence[float],
        u_nominal: Sequence[float],
        *,
        ego_radius: float = 0.25,
        ego_priority: float = 1.0,
        neighbors: Sequence[Sequence[float]] = (),
        alpha: float = 2.0,
        u_min: Optional[Sequence[float]] = None,
        u_max: Optional[Sequence[float]] = None,
        kd: float = 2.0,
        max_iters: int = 200,
        tol: float = 1e-9,
    ) -> Dict[str, Any]:
        """Invoke native ``aetheris_rt_swarm_cbf_filter`` when exported by the cdylib."""
        if not hasattr(self._lib, "aetheris_rt_swarm_cbf_filter"):
            return swarm_cbf_filter_stdlib(
                ego_pos,
                ego_vel,
                u_nominal,
                ego_radius=ego_radius,
                ego_priority=ego_priority,
                neighbors=neighbors,
                alpha=alpha,
                u_min=u_min,
                u_max=u_max,
                kd=kd,
                max_iters=max_iters,
                tol=tol,
            )
        dim = len(ego_pos)
        if dim not in (2, 3) or len(ego_vel) != dim or len(u_nominal) != dim:
            raise ValueError(f"ego_pos/ego_vel/u_nominal must share dimension 2 or 3, got {dim}")
        n_neigh = len(neighbors)
        flat_n: List[float] = []
        for row in neighbors:
            vals = [float(x) for x in row]
            if len(vals) == 8:
                flat_n.extend(vals)
            elif len(vals) == 6 and dim == 2:
                flat_n.extend([vals[0], vals[1], 0.0, vals[2], vals[3], 0.0, vals[4], vals[5]])
            else:
                raise ValueError(f"Each neighbor row must have 8 floats (or 6 for 2D), got {len(vals)}")
        pos_arr = (ctypes.c_double * dim)(*(float(x) for x in ego_pos))
        vel_arr = (ctypes.c_double * dim)(*(float(x) for x in ego_vel))
        unom_arr = (ctypes.c_double * dim)(*(float(x) for x in u_nominal))
        n_arr = (ctypes.c_double * len(flat_n))(*flat_n) if flat_n else None
        umin_arr = (ctypes.c_double * dim)(*(float(x) for x in u_min)) if u_min is not None else None
        umax_arr = (ctypes.c_double * dim)(*(float(x) for x in u_max)) if u_max is not None else None
        uout_arr = (ctypes.c_double * dim)()
        out_slack = ctypes.c_double(0.0)
        out_iters = ctypes.c_size_t(0)
        rc = int(
            self._lib.aetheris_rt_swarm_cbf_filter(
                ctypes.cast(pos_arr, _F64_PTR),
                ctypes.cast(vel_arr, _F64_PTR),
                ctypes.cast(unom_arr, _F64_PTR),
                ctypes.c_size_t(dim),
                ctypes.c_double(float(ego_radius)),
                ctypes.c_double(float(ego_priority)),
                ctypes.cast(n_arr, _F64_PTR) if n_arr is not None else _F64_PTR(),
                ctypes.c_size_t(n_neigh),
                ctypes.c_double(float(alpha)),
                ctypes.cast(umin_arr, _F64_PTR) if umin_arr is not None else _F64_PTR(),
                ctypes.cast(umax_arr, _F64_PTR) if umax_arr is not None else _F64_PTR(),
                ctypes.c_double(float(kd)),
                ctypes.c_size_t(int(max_iters)),
                ctypes.c_double(float(tol)),
                ctypes.cast(uout_arr, _F64_PTR),
                ctypes.byref(out_slack),
                ctypes.byref(out_iters),
            )
        )
        return {
            "status": _STATUS_CODE_TO_STR.get(rc, "invalid_input"),
            "status_code": rc,
            "verified_safe": rc == 0,
            "u_filtered": [float(uout_arr[i]) for i in range(dim)],
            "min_barrier_slack": float(out_slack.value),
            "iterations": int(out_iters.value),
            "used_native_rust": True,
        }

    def bus_current(self, tau: float, omega: float, a: float, n: float, eta: float, v_bus: float) -> float:
        """Invoke zero-alloc ``aetheris_rt_bus_current`` C-ABI symbol."""
        if not hasattr(self._lib, "aetheris_rt_bus_current"):
            raise AttributeError("cdylib missing aetheris_rt_bus_current; rebuild release cdylib")
        return float(
            self._lib.aetheris_rt_bus_current(
                ctypes.c_double(float(tau)),
                ctypes.c_double(float(omega)),
                ctypes.c_double(float(a)),
                ctypes.c_double(float(n)),
                ctypes.c_double(float(eta)),
                ctypes.c_double(float(v_bus)),
            )
        )

    def iso15066_ssm_speed(
        self,
        sep_dist_m: float,
        v_human_mps: float,
        t_reaction_s: float,
        t_stop_s: float,
        a_max_brake_mps2: float,
        c_intrusion_m: float = 0.0,
        z_sensor_err_m: float = 0.0,
    ) -> float:
        """Invoke ``aetheris_rt_iso15066_ssm_speed`` C-ABI symbol."""
        if not hasattr(self._lib, "aetheris_rt_iso15066_ssm_speed"):
            raise AttributeError("cdylib missing aetheris_rt_iso15066_ssm_speed; rebuild release cdylib")
        return float(
            self._lib.aetheris_rt_iso15066_ssm_speed(
                ctypes.c_double(float(sep_dist_m)),
                ctypes.c_double(float(v_human_mps)),
                ctypes.c_double(float(t_reaction_s)),
                ctypes.c_double(float(t_stop_s)),
                ctypes.c_double(float(a_max_brake_mps2)),
                ctypes.c_double(float(c_intrusion_m)),
                ctypes.c_double(float(z_sensor_err_m)),
            )
        )

    def iso15066_pfl_speed(
        self,
        robot_eff_mass_kg: float,
        human_eff_mass_kg: float,
        max_energy_j: float,
    ) -> float:
        """Invoke ``aetheris_rt_iso15066_pfl_speed`` C-ABI symbol."""
        if not hasattr(self._lib, "aetheris_rt_iso15066_pfl_speed"):
            raise AttributeError("cdylib missing aetheris_rt_iso15066_pfl_speed; rebuild release cdylib")
        return float(
            self._lib.aetheris_rt_iso15066_pfl_speed(
                ctypes.c_double(float(robot_eff_mass_kg)),
                ctypes.c_double(float(human_eff_mass_kg)),
                ctypes.c_double(float(max_energy_j)),
            )
        )

    def raised_cosine_blend(self, step: int, total_steps: int) -> float:
        """Invoke ``aetheris_rt_raised_cosine_blend`` C-ABI symbol."""
        if not hasattr(self._lib, "aetheris_rt_raised_cosine_blend"):
            raise AttributeError("cdylib missing aetheris_rt_raised_cosine_blend; rebuild release cdylib")
        return float(
            self._lib.aetheris_rt_raised_cosine_blend(
                ctypes.c_uint32(max(0, int(step))),
                ctypes.c_uint32(max(0, int(total_steps))),
            )
        )

    def scale_bus_torques(
        self,
        tau_nom: Sequence[float],
        omega: Sequence[float],
        a: Sequence[float],
        n: Sequence[float],
        eta: Sequence[float],
        bus_id: Sequence[int],
        bus_limits_a: Sequence[float],
        *,
        v_bus: float,
        idle_current_a: float = 0.0,
        max_total_current_a: float = 1e9,
    ) -> Tuple[List[float], float, bool]:
        """Invoke zero-alloc ``aetheris_rt_scale_bus_torques`` C-ABI symbol."""
        if not hasattr(self._lib, "aetheris_rt_scale_bus_torques"):
            raise AttributeError("cdylib missing aetheris_rt_scale_bus_torques; rebuild release cdylib")
        nj = len(tau_nom)
        nb = len(bus_limits_a)
        if (
            nj == 0
            or nb == 0
            or len(omega) != nj
            or len(a) != nj
            or len(n) != nj
            or len(eta) != nj
            or len(bus_id) != nj
        ):
            raise ValueError("mismatched joint/branch dimensions for scale_bus_torques")
        t_arr = (ctypes.c_double * nj)(*(float(x) for x in tau_nom))
        w_arr = (ctypes.c_double * nj)(*(float(x) for x in omega))
        a_arr = (ctypes.c_double * nj)(*(float(x) for x in a))
        n_arr = (ctypes.c_double * nj)(*(float(x) for x in n))
        e_arr = (ctypes.c_double * nj)(*(float(x) for x in eta))
        b_arr = (ctypes.c_uint8 * nj)(*(int(x) for x in bus_id))
        bl_arr = (ctypes.c_double * nb)(*(float(x) for x in bus_limits_a))
        out_arr = (ctypes.c_double * nj)()
        out_scale = ctypes.c_double(0.0)
        out_int = ctypes.c_int32(0)
        rc = int(
            self._lib.aetheris_rt_scale_bus_torques(
                ctypes.cast(t_arr, _F64_PTR),
                ctypes.cast(w_arr, _F64_PTR),
                ctypes.cast(a_arr, _F64_PTR),
                ctypes.cast(n_arr, _F64_PTR),
                ctypes.cast(e_arr, _F64_PTR),
                ctypes.cast(b_arr, _U8_PTR),
                ctypes.c_size_t(nj),
                ctypes.cast(bl_arr, _F64_PTR),
                ctypes.c_size_t(nb),
                ctypes.c_double(float(v_bus)),
                ctypes.c_double(float(idle_current_a)),
                ctypes.c_double(float(max_total_current_a)),
                ctypes.cast(out_arr, _F64_PTR),
                ctypes.byref(out_scale),
                ctypes.byref(out_int),
            )
        )
        if rc != 0:
            raise ValueError(f"aetheris_rt_scale_bus_torques failed (rc={rc})")
        return [float(out_arr[i]) for i in range(nj)], float(out_scale.value), bool(out_int.value)

    def ed25519_verify(self, pubkey32: bytes, msg: bytes, sig64: bytes) -> bool:
        """Invoke strict RFC 8032 ``aetheris_rt_ed25519_verify`` C-ABI symbol."""
        if not hasattr(self._lib, "aetheris_rt_ed25519_verify"):
            raise AttributeError("cdylib missing aetheris_rt_ed25519_verify; rebuild release cdylib")
        if len(pubkey32) != 32 or len(sig64) != 64:
            return False
        pk_arr = (ctypes.c_uint8 * 32)(*pubkey32)
        sig_arr = (ctypes.c_uint8 * 64)(*sig64)
        msg_b = bytes(msg)
        if msg_b:
            msg_arr = (ctypes.c_uint8 * len(msg_b))(*msg_b)
            msg_ptr = ctypes.cast(msg_arr, _U8_PTR)
        else:
            msg_arr = None
            msg_ptr = _U8_PTR()
        rc = int(
            self._lib.aetheris_rt_ed25519_verify(
                ctypes.cast(pk_arr, _U8_PTR),
                msg_ptr,
                ctypes.c_size_t(len(msg_b)),
                ctypes.cast(sig_arr, _U8_PTR),
            )
        )
        _ = msg_arr
        return rc == 1

    def ed25519_validate_pubkey(self, pubkey32: bytes) -> bool:
        """Invoke strict prime-order subgroup ``aetheris_rt_ed25519_validate_pubkey`` C-ABI symbol."""
        if not hasattr(self._lib, "aetheris_rt_ed25519_validate_pubkey"):
            raise AttributeError("cdylib missing aetheris_rt_ed25519_validate_pubkey; rebuild release cdylib")
        if len(pubkey32) != 32:
            return False
        pk_arr = (ctypes.c_uint8 * 32)(*pubkey32)
        rc = int(self._lib.aetheris_rt_ed25519_validate_pubkey(ctypes.cast(pk_arr, _U8_PTR)))
        return rc == 1

    def ed25519_pubkey(self, seed32: bytes) -> bytes:
        """Derive 32-byte RFC 8032 Ed25519 public key via `#![no_std]` ``aetheris_rt_ed25519_pubkey`` C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_ed25519_pubkey"):
            raise AttributeError("cdylib missing aetheris_rt_ed25519_pubkey; rebuild release cdylib")
        if len(seed32) != 32:
            raise ValueError("seed32 must be 32 bytes")
        seed_arr = (ctypes.c_uint8 * 32)(*seed32)
        out_arr = (ctypes.c_uint8 * 32)()
        rc = int(self._lib.aetheris_rt_ed25519_pubkey(ctypes.cast(seed_arr, _U8_PTR), ctypes.cast(out_arr, _U8_PTR)))
        if rc != 0:
            raise ValueError(f"aetheris_rt_ed25519_pubkey failed (rc={rc})")
        return bytes(out_arr)

    def ed25519_sign(self, seed32: bytes, msg: bytes) -> bytes:
        """Sign message deterministically via `#![no_std]` ``aetheris_rt_ed25519_sign`` C-ABI."""
        if not hasattr(self._lib, "aetheris_rt_ed25519_sign"):
            raise AttributeError("cdylib missing aetheris_rt_ed25519_sign; rebuild release cdylib")
        if len(seed32) != 32:
            raise ValueError("seed32 must be 32 bytes")
        seed_arr = (ctypes.c_uint8 * 32)(*seed32)
        out_arr = (ctypes.c_uint8 * 64)()
        msg_b = bytes(msg)
        if msg_b:
            msg_arr = (ctypes.c_uint8 * len(msg_b))(*msg_b)
            msg_ptr = ctypes.cast(msg_arr, _U8_PTR)
        else:
            msg_arr = None
            msg_ptr = _U8_PTR()
        rc = int(
            self._lib.aetheris_rt_ed25519_sign(
                ctypes.cast(seed_arr, _U8_PTR),
                msg_ptr,
                ctypes.c_size_t(len(msg_b)),
                ctypes.cast(out_arr, _U8_PTR),
            )
        )
        _ = msg_arr
        if rc != 0:
            raise ValueError(f"aetheris_rt_ed25519_sign failed (rc={rc})")
        return bytes(out_arr)


def swarm_cbf_filter_stdlib(
    ego_pos: Sequence[float],
    ego_vel: Sequence[float],
    u_nominal: Sequence[float],
    *,
    ego_radius: float = 0.25,
    ego_priority: float = 1.0,
    neighbors: Sequence[Sequence[float]] = (),
    alpha: float = 2.0,
    u_min: Optional[Sequence[float]] = None,
    u_max: Optional[Sequence[float]] = None,
    kd: float = 2.0,
    max_iters: int = 200,
    tol: float = 1e-9,
    prefer_native_rust: bool = False,
) -> Dict[str, Any]:
    """Pure-stdlib zero-NumPy decentralized swarm separation CBF velocity filter."""
    import math

    if prefer_native_rust:
        lib = NativeRTGateLib.get()
        if lib is not None and hasattr(lib._lib, "aetheris_rt_swarm_cbf_filter"):
            return lib.swarm_cbf_filter(
                ego_pos,
                ego_vel,
                u_nominal,
                ego_radius=ego_radius,
                ego_priority=ego_priority,
                neighbors=neighbors,
                alpha=alpha,
                u_min=u_min,
                u_max=u_max,
                kd=kd,
                max_iters=max_iters,
                tol=tol,
            )

    dim = len(ego_pos)
    if dim not in (2, 3) or len(ego_vel) != dim or len(u_nominal) != dim:
        return {"status": "dim_mismatch", "status_code": -2, "verified_safe": False, "u_filtered": [0.0] * len(u_nominal), "min_barrier_slack": -1.0, "iterations": 0, "used_native_rust": False}

    def _finite_seq(seq: Sequence[float]) -> bool:
        return all(not isinstance(x, bool) and math.isfinite(float(x)) for x in seq)

    scalars = (ego_radius, ego_priority, alpha, kd, tol)
    if (
        not _finite_seq(ego_pos)
        or not _finite_seq(ego_vel)
        or not _finite_seq(u_nominal)
        or any(isinstance(x, bool) or not math.isfinite(float(x)) for x in scalars)
        or float(ego_radius) < 0.0
        or float(ego_priority) <= 0.0
        or float(alpha) <= 0.0
        or float(kd) < 0.0
        or float(tol) < 0.0
    ):
        return {"status": "invalid_input", "status_code": -1, "verified_safe": False, "u_filtered": [0.0] * dim, "min_barrier_slack": -1.0, "iterations": 0, "used_native_rust": False}

    pos = [float(x) for x in ego_pos]
    vel = [float(x) for x in ego_vel]
    u0 = [float(x) for x in u_nominal]
    lo = [float(x) for x in u_min] if u_min is not None else [-1e9] * dim
    hi = [float(x) for x in u_max] if u_max is not None else [1e9] * dim
    if len(lo) != dim or len(hi) != dim or any(lo[i] > hi[i] for i in range(dim)):
        return {"status": "invalid_input", "status_code": -1, "verified_safe": False, "u_filtered": [0.0] * dim, "min_barrier_slack": -1.0, "iterations": 0, "used_native_rust": False}

    a_rows: List[List[float]] = []
    b_vec: List[float] = []
    for raw_n in neighbors:
        vals = [float(x) for x in raw_n]
        if len(vals) == 6 and dim == 2:
            vals = [vals[0], vals[1], 0.0, vals[2], vals[3], 0.0, vals[4], vals[5]]
        elif len(vals) != 8:
            return {"status": "dim_mismatch", "status_code": -2, "verified_safe": False, "u_filtered": [0.0] * dim, "min_barrier_slack": -1.0, "iterations": 0, "used_native_rust": False}
        if not _finite_seq(vals) or vals[6] < 0.0 or vals[7] <= 0.0:
            return {"status": "invalid_input", "status_code": -1, "verified_safe": False, "u_filtered": [0.0] * dim, "min_barrier_slack": -1.0, "iterations": 0, "used_native_rust": False}
        dp = [pos[c] - vals[c] for c in range(dim)]
        dist_sq = sum(d * d for d in dp)
        r_safe = float(ego_radius) + vals[6]
        omega = vals[7] / (float(ego_priority) + vals[7])
        if dist_sq <= 1e-18:
            a_rows.append([1.0] + [0.0] * (dim - 1))
            b_vec.append(float(alpha) * omega * r_safe * r_safe)
        else:
            dp_v = sum(dp[c] * vals[3 + c] for c in range(dim))
            a_rows.append([2.0 * dp[c] for c in range(dim)])
            b_vec.append(-float(alpha) * omega * (dist_sq - r_safe * r_safe) + 2.0 * dp_v)

    m = len(a_rows)
    x = [max(lo[c], min(hi[c], u0[c])) for c in range(dim)]
    p_hs = [[0.0] * dim for _ in range(m)]
    p_box = [0.0] * dim
    iters_done = 0
    for it in range(1, max(1, int(max_iters)) + 1):
        iters_done = it
        max_delta = 0.0
        for j in range(m):
            a = a_rows[j]
            b = b_vec[j]
            y = [x[c] + p_hs[j][c] for c in range(dim)]
            n2 = sum(a[c] * a[c] for c in range(dim))
            dot = sum(a[c] * y[c] for c in range(dim))
            if n2 > 1e-18 and dot < b:
                step = (b - dot) / n2
                x_new = [y[c] + step * a[c] for c in range(dim)]
            else:
                x_new = y
            for c in range(dim):
                p_hs[j][c] = y[c] - x_new[c]
                max_delta = max(max_delta, abs(x_new[c] - x[c]))
            x = x_new
        y_box = [x[c] + p_box[c] for c in range(dim)]
        x_box = [max(lo[c], min(hi[c], y_box[c])) for c in range(dim)]
        for c in range(dim):
            p_box[c] = y_box[c] - x_box[c]
            max_delta = max(max_delta, abs(x_box[c] - x[c]))
        x = x_box
        if max_delta <= float(tol):
            break

    min_slack = math.inf
    for j in range(m):
        min_slack = min(min_slack, sum(a_rows[j][c] * x[c] for c in range(dim)) - b_vec[j])
    for c in range(dim):
        min_slack = min(min_slack, x[c] - lo[c], hi[c] - x[c])
    feasible = math.isfinite(min_slack) and min_slack >= -1e-6
    if feasible:
        return {
            "status": "safe",
            "status_code": 0,
            "verified_safe": True,
            "u_filtered": x,
            "min_barrier_slack": float(min_slack),
            "iterations": iters_done,
            "used_native_rust": False,
        }
    u_brake = [max(lo[c], min(hi[c], -float(kd) * vel[c])) for c in range(dim)]
    return {
        "status": "simplex_braking_engaged",
        "status_code": 2,
        "verified_safe": False,
        "u_filtered": u_brake,
        "min_barrier_slack": float(min_slack) if math.isfinite(min_slack) else -1.0,
        "iterations": iters_done,
        "used_native_rust": False,
    }


def get_native_rt_gate_lib(repo_root: Optional[Path] = None) -> Optional[NativeRTGateLib]:
    """Convenience helper returning the cached ``NativeRTGateLib`` instance if built."""
    return NativeRTGateLib.get(repo_root=repo_root)
