//! Library + WASM/C-ABI entrypoints for `aetheris_gate`.

pub mod capability;
pub mod dlp;
pub mod json;
pub mod layer0;
pub mod layer1_shell;
pub mod quota;
pub mod rt_cbf;
pub mod rt_fk;
pub mod ternary_simd;
pub mod trajectory;

#[cfg(not(target_arch = "wasm32"))]
pub mod can_bus;
#[cfg(not(target_arch = "wasm32"))]
pub mod ipc;
#[cfg(not(target_arch = "wasm32"))]
pub mod microkernel;
#[cfg(not(target_arch = "wasm32"))]
pub mod rtps_transport;
#[cfg(not(target_arch = "wasm32"))]
pub mod sandbox;

use crate::json::{obj, parse_json, to_json_string, JsonValue};
use crate::layer0::{
    canonicalize_host, extract_tool_and_input, fast_layer0_veto, first_cmd, is_protected_path,
    is_supported_host, resolved_tool_name, CliFlags,
};
use crate::layer1_shell::{analyze_shell_command, ShellDecision};

fn eval_response_json(
    decision: &str,
    reason_code: &str,
    label: &str,
    layer: i32,
    host: &str,
    profile: &str,
) -> String {
    to_json_string(&obj(vec![
        ("decision", JsonValue::Str(decision.to_string())),
        ("reason_code", JsonValue::Str(reason_code.to_string())),
        ("label", JsonValue::Str(label.to_string())),
        ("layer", JsonValue::Number(layer as f64)),
        ("host", JsonValue::Str(host.to_string())),
        ("profile", JsonValue::Str(profile.to_string())),
    ]))
}

/// Evaluate a PreToolUse JSON payload in-process (OS-independent, safe on `wasm32`).
pub fn evaluate_pretool_json(input_json: &str, host: &str, profile: &str) -> String {
    let host_low = host.trim().to_ascii_lowercase();
    let host_canon = canonicalize_host(&host_low);
    let resolved_host = if is_supported_host(host_canon) {
        host_canon.to_string()
    } else {
        "claude".to_string()
    };
    let prof_low = {
        let p = profile.trim().to_ascii_lowercase();
        if p.is_empty() {
            "dev".to_string()
        } else {
            p
        }
    };

    let payload = match parse_json(input_json.trim()) {
        Ok(v) if v.as_object().is_some() => v,
        _ => {
            return eval_response_json(
                "deny",
                "malformed_json",
                "invalid_json_payload",
                0,
                &resolved_host,
                &prof_low,
            );
        }
    };

    let flags = CliFlags {
        host: resolved_host.clone(),
        event: "pre-tool-use".to_string(),
        shadow: false,
        log_decisions: false,
        profile: Some(prof_low.clone()),
        ..CliFlags::default()
    };

    if let Some(veto) = fast_layer0_veto(&payload, &flags) {
        return eval_response_json(
            "deny",
            &veto.reason_code,
            &veto.label,
            veto.layer,
            &resolved_host,
            &prof_low,
        );
    }

    let (raw_tool, inp) = extract_tool_and_input(&payload);
    let tool = resolved_tool_name(&raw_tool, inp);

    if tool == "execute_shell" {
        if let Some(cmd) = first_cmd(inp) {
            let sh = analyze_shell_command(cmd);
            return match sh.decision {
                ShellDecision::Deny => eval_response_json(
                    "deny",
                    &sh.reason_code,
                    &sh.label,
                    1,
                    &resolved_host,
                    &prof_low,
                ),
                ShellDecision::Allow => eval_response_json(
                    "allow",
                    &sh.reason_code,
                    &sh.label,
                    1,
                    &resolved_host,
                    &prof_low,
                ),
                ShellDecision::Escalate => eval_response_json(
                    "escalate",
                    &sh.reason_code,
                    &sh.label,
                    1,
                    &resolved_host,
                    &prof_low,
                ),
            };
        }
    }

    if matches!(tool.as_str(), "read_file" | "search_code" | "list_dir") {
        if let Some(p) = crate::layer0::first_path(inp) {
            if is_protected_path(p) {
                return eval_response_json(
                    "escalate",
                    "layer0_protected_path_read_requires_confirmation",
                    "protected_read",
                    0,
                    &resolved_host,
                    &prof_low,
                );
            }
        }
        return eval_response_json(
            "allow",
            "layer0_readonly_allow",
            "readonly_tool",
            0,
            &resolved_host,
            &prof_low,
        );
    }

    if matches!(tool.as_str(), "write_file" | "edit_file") {
        return eval_response_json(
            "allow",
            "layer0_allow",
            "non_protected_write",
            0,
            &resolved_host,
            &prof_low,
        );
    }

    eval_response_json(
        "escalate",
        "layer0_defer_to_policy",
        "unclassified_tool",
        0,
        &resolved_host,
        &prof_low,
    )
}

/// Scan and redact secrets / detect prompt injection in `text`, returning JSON.
pub fn scrub_text_json(text: &str) -> String {
    dlp::scrub_text_json(text)
}

/// Allocate `len` bytes in linear/heap memory for WASM/C-ABI callers.
#[no_mangle]
pub extern "C" fn aetheris_wasm_alloc(len: usize) -> *mut u8 {
    let cap = len.max(1);
    let mut boxed = vec![0u8; cap].into_boxed_slice();
    let ptr = boxed.as_mut_ptr();
    core::mem::forget(boxed);
    ptr
}

/// Free a buffer previously allocated by `aetheris_wasm_alloc`.
///
/// # Safety
/// `ptr` must be null or have been returned by `aetheris_wasm_alloc(len)` and not previously freed.
#[no_mangle]
pub unsafe extern "C" fn aetheris_wasm_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    let cap = len.max(1);
    // SAFETY: Caller guarantees `ptr` was returned by `aetheris_wasm_alloc(len)` and is not double-freed.
    unsafe {
        let _ = Box::from_raw(core::ptr::slice_from_raw_parts_mut(ptr, cap));
    }
}

/// Converts a caller-supplied UTF-8 byte buffer pointer and length into a borrowed `Cow<str>`.
///
/// # Safety
/// When `ptr` is non-null and `len > 0`, `ptr` must be valid for reads of `len` bytes for lifetime `'a`.
unsafe fn read_utf8_cow<'a>(ptr: *const u8, len: usize) -> std::borrow::Cow<'a, str> {
    if ptr.is_null() || len == 0 {
        return std::borrow::Cow::Borrowed("");
    }
    // SAFETY: Non-null check and `len > 0` ensured above; caller upholds read validity for `'a`.
    let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
    String::from_utf8_lossy(slice)
}

fn write_output_buf(s: &str, out_len: *mut usize) -> *mut u8 {
    let bytes = s.as_bytes();
    let ptr = aetheris_wasm_alloc(bytes.len());
    if !ptr.is_null() && !bytes.is_empty() {
        // SAFETY: `aetheris_wasm_alloc` allocated `bytes.len()` writable bytes at `ptr`, disjoint from `bytes`.
        unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len());
        }
    }
    if !out_len.is_null() {
        // SAFETY: Caller guarantees non-null `out_len` is aligned and writable for one `usize`.
        unsafe {
            *out_len = bytes.len();
        }
    }
    ptr
}

/// WASM/C-ABI PreToolUse evaluator. Caller frees returned pointer via `aetheris_wasm_dealloc(ptr, out_len)`.
///
/// # Safety
/// All non-null input pointers must be valid for reads of their corresponding byte lengths; `out_len` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_wasm_eval_pretool(
    input_ptr: *const u8,
    input_len: usize,
    host_ptr: *const u8,
    host_len: usize,
    profile_ptr: *const u8,
    profile_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: Caller guarantees each non-null input buffer is readable for its stated byte length.
    let input = unsafe { read_utf8_cow(input_ptr, input_len) };
    // SAFETY: Caller guarantees `host_ptr` is null or readable for `host_len` bytes.
    let host = unsafe { read_utf8_cow(host_ptr, host_len) };
    // SAFETY: Caller guarantees `profile_ptr` is null or readable for `profile_len` bytes.
    let profile = unsafe { read_utf8_cow(profile_ptr, profile_len) };
    let res = evaluate_pretool_json(&input, &host, &profile);
    write_output_buf(&res, out_len)
}

/// WASM/C-ABI DLP text scrubber. Caller frees returned pointer via `aetheris_wasm_dealloc(ptr, out_len)`.
///
/// # Safety
/// `text_ptr` must be null or valid for reading `text_len` bytes; `out_len` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_wasm_scrub(
    text_ptr: *const u8,
    text_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: Caller guarantees `text_ptr` is null or readable for `text_len` bytes.
    let text = unsafe { read_utf8_cow(text_ptr, text_len) };
    let res = scrub_text_json(&text);
    write_output_buf(&res, out_len)
}

/// WASM/C-ABI HMAC-SHA256 Macaroon capability verifier. Caller frees returned pointer via `aetheris_wasm_dealloc`.
///
/// # Safety
/// `req_ptr` must be null or valid for reading `req_len` bytes; `out_len` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_wasm_verify_capability(
    req_ptr: *const u8,
    req_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: Caller guarantees `req_ptr` is null or readable for `req_len` bytes.
    let req = unsafe { read_utf8_cow(req_ptr, req_len) };
    let res = capability::verify_macaroon_json(&req);
    write_output_buf(&res, out_len)
}

/// WASM/C-ABI trajectory loop/churn/oscillation detector. Caller frees returned pointer via `aetheris_wasm_dealloc`.
///
/// # Safety
/// `req_ptr` must be null or valid for reading `req_len` bytes; `out_len` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_wasm_check_trajectory(
    req_ptr: *const u8,
    req_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: Caller guarantees `req_ptr` is null or readable for `req_len` bytes.
    let req = unsafe { read_utf8_cow(req_ptr, req_len) };
    let res = trajectory::check_trajectory_json(&req);
    write_output_buf(&res, out_len)
}

/// WASM/C-ABI zero-alloc Dykstra CBF-QP projection onto `{ A u >= b } ∩ [u_min, u_max]`.
///
/// Status return codes:
/// - `0` = `Safe`
/// - `1` = `UnsafeNoSolution`
/// - `2` = `SimplexFallback`
/// - `-1` = `InvalidInput` / `NullPtr`
/// - `-2` = `DimMismatch`
///
/// # Safety
/// All non-null input pointers must reference aligned readable `f64` buffers matching `m_barriers` and `dim`; `u_out_ptr` must be writable for `dim` elements and optional scalar out pointers must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_cbf_project(
    a_flat_ptr: *const f64,
    b_ptr: *const f64,
    m_barriers: usize,
    dim: usize,
    u_nom_ptr: *const f64,
    u_min_ptr: *const f64,
    u_max_ptr: *const f64,
    max_iters: usize,
    tol: f64,
    u_out_ptr: *mut f64,
    out_min_slack: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    if u_nom_ptr.is_null() || u_out_ptr.is_null() {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    if m_barriers > 0 && (a_flat_ptr.is_null() || b_ptr.is_null()) {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    if dim == 0 || dim > rt_cbf::MAX_DIM || m_barriers > rt_cbf::MAX_BARRIERS {
        return rt_cbf::CBF_STATUS_DIM_MISMATCH;
    }
    if !tol.is_finite() || tol < 0.0 {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }

    let a_flat: &[f64] = if m_barriers == 0 {
        &[]
    } else {
        // SAFETY: `a_flat_ptr` is checked non-null for `m_barriers > 0`; `m_barriers * dim` fits bounded `MAX_BARRIERS * MAX_DIM`.
        unsafe { core::slice::from_raw_parts(a_flat_ptr, m_barriers * dim) }
    };
    let b_vec: &[f64] = if m_barriers == 0 {
        &[]
    } else {
        // SAFETY: `b_ptr` is checked non-null and caller guarantees `m_barriers` readable `f64`s.
        unsafe { core::slice::from_raw_parts(b_ptr, m_barriers) }
    };
    // SAFETY: `u_nom_ptr` is checked non-null and caller guarantees `dim` readable `f64`s.
    let u_nom = unsafe { core::slice::from_raw_parts(u_nom_ptr, dim) };
    let u_min = if u_min_ptr.is_null() {
        None
    } else {
        // SAFETY: `u_min_ptr` is non-null and caller guarantees `dim` readable `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_min_ptr, dim) })
    };
    let u_max = if u_max_ptr.is_null() {
        None
    } else {
        // SAFETY: `u_max_ptr` is non-null and caller guarantees `dim` readable `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_max_ptr, dim) })
    };

    let res = rt_cbf::dykstra_cbf_project_flat(
        a_flat,
        b_vec,
        m_barriers,
        u_nom,
        &rt_cbf::SolverConfig {
            u_min,
            u_max,
            max_iters,
            tol,
        },
    );

    // SAFETY: `u_out_ptr` is checked non-null and caller guarantees `dim` uniquely writable `f64`s.
    let u_out = unsafe { core::slice::from_raw_parts_mut(u_out_ptr, dim) };
    u_out.copy_from_slice(&res.u_filtered[..dim]);
    if !out_min_slack.is_null() {
        // SAFETY: Caller guarantees non-null `out_min_slack` is aligned and writable.
        unsafe {
            *out_min_slack = res.min_barrier_slack;
        }
    }
    if !out_iters.is_null() {
        // SAFETY: Caller guarantees non-null `out_iters` is aligned and writable.
        unsafe {
            *out_iters = res.iterations;
        }
    }
    res.status.to_c_code()
}

/// WASM/C-ABI zero-alloc Dykstra CBF-QP filter with Simplex velocity-damping fallback (`-kd * q_dot`).
///
/// Status return codes:
/// - `0` = `Safe`
/// - `1` = `UnsafeNoSolution`
/// - `2` = `SimplexFallback`
/// - `-1` = `InvalidInput` / `NullPtr`
/// - `-2` = `DimMismatch`
///
/// # Safety
/// All non-null input pointers must reference aligned readable `f64` slices matching `m_barriers` and `dim`; `u_out_ptr` must be writable for `dim` elements and optional scalar out pointers must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_cbf_filter_or_brake(
    a_flat_ptr: *const f64,
    b_ptr: *const f64,
    m_barriers: usize,
    dim: usize,
    u_nom_ptr: *const f64,
    u_min_ptr: *const f64,
    u_max_ptr: *const f64,
    q_dot_ptr: *const f64,
    kd: f64,
    max_iters: usize,
    tol: f64,
    u_out_ptr: *mut f64,
    out_min_slack: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    if u_nom_ptr.is_null() || u_out_ptr.is_null() || q_dot_ptr.is_null() {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    if m_barriers > 0 && (a_flat_ptr.is_null() || b_ptr.is_null()) {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    if dim == 0 || dim > rt_cbf::MAX_DIM || m_barriers > rt_cbf::MAX_BARRIERS {
        return rt_cbf::CBF_STATUS_DIM_MISMATCH;
    }
    if !tol.is_finite() || tol < 0.0 {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }

    let a_flat: &[f64] = if m_barriers == 0 {
        &[]
    } else {
        // SAFETY: `a_flat_ptr` is checked non-null for `m_barriers > 0` and covers `m_barriers * dim` bounded elements.
        unsafe { core::slice::from_raw_parts(a_flat_ptr, m_barriers * dim) }
    };
    let b_vec: &[f64] = if m_barriers == 0 {
        &[]
    } else {
        // SAFETY: `b_ptr` is checked non-null and caller guarantees `m_barriers` readable `f64`s.
        unsafe { core::slice::from_raw_parts(b_ptr, m_barriers) }
    };
    // SAFETY: `u_nom_ptr` is checked non-null and caller guarantees `dim` readable `f64`s.
    let u_nom = unsafe { core::slice::from_raw_parts(u_nom_ptr, dim) };
    let u_min = if u_min_ptr.is_null() {
        None
    } else {
        // SAFETY: `u_min_ptr` is non-null and caller guarantees `dim` readable `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_min_ptr, dim) })
    };
    let u_max = if u_max_ptr.is_null() {
        None
    } else {
        // SAFETY: `u_max_ptr` is non-null and caller guarantees `dim` readable `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_max_ptr, dim) })
    };
    // SAFETY: `q_dot_ptr` is checked non-null and caller guarantees `dim` readable `f64`s.
    let q_dot = unsafe { core::slice::from_raw_parts(q_dot_ptr, dim) };

    let res = rt_cbf::rt_cbf_filter_or_brake_flat(
        a_flat,
        b_vec,
        m_barriers,
        u_nom,
        q_dot,
        kd,
        &rt_cbf::SolverConfig {
            u_min,
            u_max,
            max_iters,
            tol,
        },
    );

    // SAFETY: `u_out_ptr` is checked non-null and caller guarantees `dim` uniquely writable `f64`s.
    let u_out = unsafe { core::slice::from_raw_parts_mut(u_out_ptr, dim) };
    u_out.copy_from_slice(&res.u_filtered[..dim]);
    if !out_min_slack.is_null() {
        // SAFETY: Caller guarantees non-null `out_min_slack` is aligned and writable.
        unsafe {
            *out_min_slack = res.min_barrier_slack;
        }
    }
    if !out_iters.is_null() {
        // SAFETY: Caller guarantees non-null `out_iters` is aligned and writable.
        unsafe {
            *out_iters = res.iterations;
        }
    }
    res.status.to_c_code()
}

fn cbf_json_response(
    status: &str,
    verified_safe: bool,
    u_filtered: &[f64],
    min_barrier_slack: f64,
    iterations: usize,
) -> String {
    let u_arr = JsonValue::Array(u_filtered.iter().map(|&v| JsonValue::Number(v)).collect());
    to_json_string(&obj(vec![
        ("status", JsonValue::Str(status.to_string())),
        ("verified_safe", JsonValue::Bool(verified_safe)),
        ("u_filtered", u_arr),
        ("min_barrier_slack", JsonValue::Number(min_barrier_slack)),
        ("iterations", JsonValue::Number(iterations as f64)),
    ]))
}

fn parse_f64_vec_fixed(
    val: &JsonValue,
    out: &mut [f64; rt_cbf::MAX_DIM],
) -> Result<usize, rt_cbf::CbfStatus> {
    match val {
        JsonValue::Array(items) => {
            if items.len() > rt_cbf::MAX_DIM {
                return Err(rt_cbf::CbfStatus::DimMismatch);
            }
            for (idx, item) in items.iter().enumerate() {
                match item {
                    JsonValue::Number(n) if n.is_finite() => out[idx] = *n,
                    _ => return Err(rt_cbf::CbfStatus::InvalidInput),
                }
            }
            Ok(items.len())
        }
        _ => Err(rt_cbf::CbfStatus::InvalidInput),
    }
}

/// Evaluate a real-time teleop CBF-QP JSON request (safe on `wasm32` and native).
pub fn filter_rt_cbf_json(input_json: &str) -> String {
    let payload = match parse_json(input_json.trim()) {
        Ok(v) if v.as_object().is_some() => v,
        _ => return cbf_json_response("malformed_json", false, &[], -1.0, 0),
    };

    let mut u_nom = [0.0_f64; rt_cbf::MAX_DIM];
    let dim = match payload.get("u_nominal") {
        Some(v) => match parse_f64_vec_fixed(v, &mut u_nom) {
            Ok(0) => return cbf_json_response("dim_mismatch", false, &[], -1.0, 0),
            Ok(d) => d,
            Err(st) => return cbf_json_response(st.as_str(), false, &[], -1.0, 0),
        },
        None => return cbf_json_response("invalid_input", false, &[], -1.0, 0),
    };

    let mut hs_buf = [rt_cbf::CbfHalfspace {
        a: [0.0_f64; rt_cbf::MAX_DIM],
        b: 0.0,
    }; rt_cbf::MAX_BARRIERS];
    let mut m_barriers = 0usize;

    match (payload.get("A"), payload.get("b")) {
        (None | Some(JsonValue::Null), None | Some(JsonValue::Null)) => {
            m_barriers = 0;
        }
        (None | Some(JsonValue::Null), Some(JsonValue::Array(b_items))) => {
            if !b_items.is_empty() {
                return cbf_json_response("dim_mismatch", false, &u_nom[..dim], -1.0, 0);
            }
        }
        (None | Some(JsonValue::Null), Some(_)) => {
            return cbf_json_response("invalid_input", false, &u_nom[..dim], -1.0, 0);
        }
        (Some(JsonValue::Array(a_items)), b_opt) => {
            if a_items.is_empty() {
                match b_opt {
                    None | Some(JsonValue::Null) => m_barriers = 0,
                    Some(JsonValue::Array(b_items)) if b_items.is_empty() => m_barriers = 0,
                    Some(JsonValue::Array(_)) => {
                        return cbf_json_response("dim_mismatch", false, &u_nom[..dim], -1.0, 0);
                    }
                    Some(_) => {
                        return cbf_json_response("invalid_input", false, &u_nom[..dim], -1.0, 0);
                    }
                }
            } else {
                let b_items = match b_opt {
                    Some(JsonValue::Array(items)) => items,
                    _ => return cbf_json_response("invalid_input", false, &u_nom[..dim], -1.0, 0),
                };
                if matches!(a_items[0], JsonValue::Array(_)) {
                    let m = a_items.len();
                    if m > rt_cbf::MAX_BARRIERS || b_items.len() != m {
                        return cbf_json_response("dim_mismatch", false, &u_nom[..dim], -1.0, 0);
                    }
                    for j in 0..m {
                        let row = match &a_items[j] {
                            JsonValue::Array(r) => r,
                            _ => {
                                return cbf_json_response(
                                    "invalid_input",
                                    false,
                                    &u_nom[..dim],
                                    -1.0,
                                    0,
                                )
                            }
                        };
                        if row.len() != dim {
                            return cbf_json_response(
                                "dim_mismatch",
                                false,
                                &u_nom[..dim],
                                -1.0,
                                0,
                            );
                        }
                        for (dst, item) in hs_buf[j].a[..dim].iter_mut().zip(row.iter()) {
                            match *item {
                                JsonValue::Number(n) if n.is_finite() => *dst = n,
                                _ => {
                                    return cbf_json_response(
                                        "invalid_input",
                                        false,
                                        &u_nom[..dim],
                                        -1.0,
                                        0,
                                    )
                                }
                            }
                        }
                        match b_items[j] {
                            JsonValue::Number(bn) if bn.is_finite() => hs_buf[j].b = bn,
                            _ => {
                                return cbf_json_response(
                                    "invalid_input",
                                    false,
                                    &u_nom[..dim],
                                    -1.0,
                                    0,
                                )
                            }
                        }
                    }
                    m_barriers = m;
                } else {
                    let m = b_items.len();
                    if m == 0 || m > rt_cbf::MAX_BARRIERS || a_items.len() != m * dim {
                        return cbf_json_response("dim_mismatch", false, &u_nom[..dim], -1.0, 0);
                    }
                    for j in 0..m {
                        for c in 0..dim {
                            match a_items[j * dim + c] {
                                JsonValue::Number(n) if n.is_finite() => hs_buf[j].a[c] = n,
                                _ => {
                                    return cbf_json_response(
                                        "invalid_input",
                                        false,
                                        &u_nom[..dim],
                                        -1.0,
                                        0,
                                    )
                                }
                            }
                        }
                        match b_items[j] {
                            JsonValue::Number(bn) if bn.is_finite() => hs_buf[j].b = bn,
                            _ => {
                                return cbf_json_response(
                                    "invalid_input",
                                    false,
                                    &u_nom[..dim],
                                    -1.0,
                                    0,
                                )
                            }
                        }
                    }
                    m_barriers = m;
                }
            }
        }
        (Some(_), _) => {
            return cbf_json_response("invalid_input", false, &u_nom[..dim], -1.0, 0);
        }
    }

    let mut u_min_buf = [0.0_f64; rt_cbf::MAX_DIM];
    let has_u_min = match payload.get("u_min") {
        None | Some(JsonValue::Null) => false,
        Some(v) => match parse_f64_vec_fixed(v, &mut u_min_buf) {
            Ok(n) if n == dim => true,
            Ok(_) => return cbf_json_response("dim_mismatch", false, &u_nom[..dim], -1.0, 0),
            Err(st) => return cbf_json_response(st.as_str(), false, &u_nom[..dim], -1.0, 0),
        },
    };

    let mut u_max_buf = [0.0_f64; rt_cbf::MAX_DIM];
    let has_u_max = match payload.get("u_max") {
        None | Some(JsonValue::Null) => false,
        Some(v) => match parse_f64_vec_fixed(v, &mut u_max_buf) {
            Ok(n) if n == dim => true,
            Ok(_) => return cbf_json_response("dim_mismatch", false, &u_nom[..dim], -1.0, 0),
            Err(st) => return cbf_json_response(st.as_str(), false, &u_nom[..dim], -1.0, 0),
        },
    };

    let mut q_dot_buf = [0.0_f64; rt_cbf::MAX_DIM];
    let has_q_dot = match payload.get("q_dot") {
        None | Some(JsonValue::Null) => false,
        Some(v) => match parse_f64_vec_fixed(v, &mut q_dot_buf) {
            Ok(n) if n == dim => true,
            Ok(_) => return cbf_json_response("dim_mismatch", false, &u_nom[..dim], -1.0, 0),
            Err(st) => return cbf_json_response(st.as_str(), false, &u_nom[..dim], -1.0, 0),
        },
    };

    let kd = match payload.get("kd") {
        None | Some(JsonValue::Null) => 2.0_f64,
        Some(JsonValue::Number(n)) if n.is_finite() && *n >= 0.0 => *n,
        _ => return cbf_json_response("invalid_input", false, &u_nom[..dim], -1.0, 0),
    };

    let max_iters = match payload.get("max_iters") {
        None | Some(JsonValue::Null) => 200usize,
        Some(JsonValue::Number(n)) if n.is_finite() && *n >= 1.0 && *n <= 100_000.0 => *n as usize,
        _ => return cbf_json_response("invalid_input", false, &u_nom[..dim], -1.0, 0),
    };

    let tol = match payload.get("tol") {
        None | Some(JsonValue::Null) => 1e-9_f64,
        Some(JsonValue::Number(n)) if n.is_finite() && *n >= 0.0 => *n,
        _ => return cbf_json_response("invalid_input", false, &u_nom[..dim], -1.0, 0),
    };

    let u_min_opt = if has_u_min {
        Some(&u_min_buf[..dim])
    } else {
        None
    };
    let u_max_opt = if has_u_max {
        Some(&u_max_buf[..dim])
    } else {
        None
    };

    let res = if has_q_dot {
        rt_cbf::rt_cbf_filter_or_brake(
            &u_nom[..dim],
            &q_dot_buf[..dim],
            &hs_buf[..m_barriers],
            kd,
            &rt_cbf::SolverConfig {
                u_min: u_min_opt,
                u_max: u_max_opt,
                max_iters,
                tol,
            },
        )
    } else {
        rt_cbf::dykstra_cbf_project(
            &u_nom[..dim],
            &hs_buf[..m_barriers],
            u_min_opt,
            u_max_opt,
            max_iters,
            tol,
        )
    };

    cbf_json_response(
        res.status.as_str(),
        res.verified_safe,
        &res.u_filtered[..res.dim],
        res.min_barrier_slack,
        res.iterations,
    )
}

/// WASM/C-ABI one-call JSON teleop CBF filter. Caller frees returned pointer via `aetheris_wasm_dealloc(ptr, out_len)`.
///
/// # Safety
/// `input_ptr` must be null or valid for reading `input_len` bytes; `out_len` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_wasm_rt_cbf_filter(
    input_ptr: *const u8,
    input_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: Caller guarantees `input_ptr` is null or readable for `input_len` bytes.
    let input = unsafe { read_utf8_cow(input_ptr, input_len) };
    let res = filter_rt_cbf_json(&input);
    write_output_buf(&res, out_len)
}

/// WASM/C-ABI dead-man watchdog authority scaler (returns 0.0..=1.0).
#[no_mangle]
pub extern "C" fn aetheris_rt_cbf_watchdog_scale(age_ms: f64, ttl_ms: f64, ramp_ms: f64) -> f64 {
    rt_cbf::watchdog_authority_scale(age_ms, ttl_ms, ramp_ms)
}

/// Zero-heap C-ABI ISO/TS 15066 Speed & Separation Monitoring max safe speed (m/s).
#[no_mangle]
pub extern "C" fn aetheris_rt_iso15066_ssm_speed(
    sep_dist_m: f64,
    v_human_mps: f64,
    t_reaction_s: f64,
    t_stop_s: f64,
    a_max_brake_mps2: f64,
    c_intrusion_m: f64,
    z_sensor_err_m: f64,
) -> f64 {
    aetheris_rt_core::iso15066::ssm_max_safe_speed(
        sep_dist_m,
        v_human_mps,
        t_reaction_s,
        t_stop_s,
        a_max_brake_mps2,
        c_intrusion_m,
        z_sensor_err_m,
    )
}

/// Zero-heap C-ABI ISO/TS 15066 Power & Force Limiting max relative impact speed (m/s).
#[no_mangle]
pub extern "C" fn aetheris_rt_iso15066_pfl_speed(
    robot_eff_mass_kg: f64,
    human_eff_mass_kg: f64,
    max_energy_j: f64,
) -> f64 {
    aetheris_rt_core::iso15066::pfl_max_impact_speed(robot_eff_mass_kg, human_eff_mass_kg, max_energy_j)
}

/// Zero-heap C-ABI raised-cosine mode crossfade weight in `[0.0, 1.0]`.
#[no_mangle]
pub extern "C" fn aetheris_rt_raised_cosine_blend(step: u32, total_steps: u32) -> f64 {
    aetheris_rt_core::mode_crossfade::crossfade_blend_alpha(step, total_steps)
}

/// C-ABI zero-alloc Motor-PD CBF clamp for Unitree / RL position-target controllers.
///
/// # Safety
/// All non-null input pointers must reference aligned readable `f64` buffers matching `m_barriers` and `dim`; `q_des_out_ptr` must be writable for `dim` elements and optional scalar out pointers must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_pd_cbf_clamp(
    a_tau_flat_ptr: *const f64,
    b_tau_ptr: *const f64,
    m_barriers: usize,
    dim: usize,
    q_ptr: *const f64,
    q_dot_ptr: *const f64,
    q_des_nom_ptr: *const f64,
    q_dot_des_ptr: *const f64,
    tau_ff_ptr: *const f64,
    kp_ptr: *const f64,
    kd_ptr: *const f64,
    q_min_ptr: *const f64,
    q_max_ptr: *const f64,
    tau_max_ptr: *const f64,
    q_des_prev_ptr: *const f64,
    dq_max_ptr: *const f64,
    dt: f64,
    max_iters: usize,
    tol: f64,
    q_des_out_ptr: *mut f64,
    out_min_slack: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    if q_ptr.is_null()
        || q_dot_ptr.is_null()
        || q_des_nom_ptr.is_null()
        || q_dot_des_ptr.is_null()
        || tau_ff_ptr.is_null()
        || kp_ptr.is_null()
        || kd_ptr.is_null()
        || q_min_ptr.is_null()
        || q_max_ptr.is_null()
        || tau_max_ptr.is_null()
        || q_des_out_ptr.is_null()
    {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    if m_barriers > 0 && (a_tau_flat_ptr.is_null() || b_tau_ptr.is_null()) {
        return rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    if dim == 0 || dim > rt_cbf::MAX_DIM || m_barriers > rt_cbf::MAX_BARRIERS {
        return rt_cbf::CBF_STATUS_DIM_MISMATCH;
    }
    let a_flat: &[f64] = if m_barriers == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees non-null `a_tau_flat_ptr` is readable for `m_barriers * dim` `f64`s.
        unsafe { core::slice::from_raw_parts(a_tau_flat_ptr, m_barriers * dim) }
    };
    let b_vec: &[f64] = if m_barriers == 0 {
        &[]
    } else {
        // SAFETY: Caller guarantees non-null `b_tau_ptr` is readable for `m_barriers` `f64`s.
        unsafe { core::slice::from_raw_parts(b_tau_ptr, m_barriers) }
    };
    // SAFETY: Caller guarantees non-null `q_ptr` is readable for `dim` `f64`s.
    let q = unsafe { core::slice::from_raw_parts(q_ptr, dim) };
    // SAFETY: Caller guarantees non-null `q_dot_ptr` is readable for `dim` `f64`s.
    let q_dot = unsafe { core::slice::from_raw_parts(q_dot_ptr, dim) };
    // SAFETY: Caller guarantees non-null `q_des_nom_ptr` is readable for `dim` `f64`s.
    let q_des_nom = unsafe { core::slice::from_raw_parts(q_des_nom_ptr, dim) };
    // SAFETY: Caller guarantees non-null `q_dot_des_ptr` is readable for `dim` `f64`s.
    let q_dot_des = unsafe { core::slice::from_raw_parts(q_dot_des_ptr, dim) };
    // SAFETY: Caller guarantees non-null `tau_ff_ptr` is readable for `dim` `f64`s.
    let tau_ff = unsafe { core::slice::from_raw_parts(tau_ff_ptr, dim) };
    // SAFETY: Caller guarantees non-null `kp_ptr` is readable for `dim` `f64`s.
    let kp = unsafe { core::slice::from_raw_parts(kp_ptr, dim) };
    // SAFETY: Caller guarantees non-null `kd_ptr` is readable for `dim` `f64`s.
    let kd = unsafe { core::slice::from_raw_parts(kd_ptr, dim) };
    // SAFETY: Caller guarantees non-null `q_min_ptr` is readable for `dim` `f64`s.
    let q_min = unsafe { core::slice::from_raw_parts(q_min_ptr, dim) };
    // SAFETY: Caller guarantees non-null `q_max_ptr` is readable for `dim` `f64`s.
    let q_max = unsafe { core::slice::from_raw_parts(q_max_ptr, dim) };
    // SAFETY: Caller guarantees non-null `tau_max_ptr` is readable for `dim` `f64`s.
    let tau_max = unsafe { core::slice::from_raw_parts(tau_max_ptr, dim) };
    let q_des_prev = if q_des_prev_ptr.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `q_des_prev_ptr` is readable for `dim` `f64`s.
        Some(unsafe { core::slice::from_raw_parts(q_des_prev_ptr, dim) })
    };
    let dq_max = if dq_max_ptr.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `dq_max_ptr` is readable for `dim` `f64`s.
        Some(unsafe { core::slice::from_raw_parts(dq_max_ptr, dim) })
    };
    let res = rt_cbf::pd_cbf_clamp(
        a_flat,
        b_vec,
        m_barriers,
        &rt_cbf::PdClampParams {
            q,
            q_dot,
            q_des_nom,
            q_dot_des,
            tau_ff,
            kp,
            kd,
            q_min,
            q_max,
            tau_max,
            q_des_prev,
            dq_max,
            dt,
            max_iters,
            tol,
        },
    );
    // SAFETY: `q_des_out_ptr` is checked non-null and caller guarantees `dim` uniquely writable `f64`s.
    let out_slice = unsafe { core::slice::from_raw_parts_mut(q_des_out_ptr, dim) };
    let mut i = 0usize;
    while i < dim {
        out_slice[i] = res.u_filtered[i];
        i += 1;
    }
    if !out_min_slack.is_null() {
        // SAFETY: Caller guarantees non-null `out_min_slack` is aligned and writable.
        unsafe {
            *out_min_slack = res.min_barrier_slack;
        }
    }
    if !out_iters.is_null() {
        // SAFETY: Caller guarantees non-null `out_iters` is aligned and writable.
        unsafe {
            *out_iters = res.iterations;
        }
    }
    res.status.to_c_code()
}

/// WASM/C-ABI zero-alloc 2-bit packed ternary matvec. Returns 0 on success, -1 on invalid inputs.
///
/// # Safety
/// `packed_ptr` must be readable for `packed_len` bytes, `x_ptr` for `in_features` `i8` values, and `out_ptr` writable for `out_features` `i32` values.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_ternary_matvec_i8(
    packed_ptr: *const u8,
    packed_len: usize,
    x_ptr: *const i8,
    in_features: usize,
    out_features: usize,
    out_ptr: *mut i32,
) -> i32 {
    if packed_ptr.is_null() || x_ptr.is_null() || out_ptr.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `packed_ptr` is readable for `packed_len` bytes.
    let packed = unsafe { core::slice::from_raw_parts(packed_ptr, packed_len) };
    // SAFETY: Caller guarantees `x_ptr` is readable for `in_features` `i8` elements.
    let x_q = unsafe { core::slice::from_raw_parts(x_ptr, in_features) };
    // SAFETY: Caller guarantees `out_ptr` is writable for `out_features` `i32` elements.
    let out = unsafe { core::slice::from_raw_parts_mut(out_ptr, out_features) };
    if ternary_simd::ternary_packed_matvec_i8(packed, x_q, out_features, in_features, out) {
        0
    } else {
        -1
    }
}

/// Zero-heap C-ABI serial-chain FK + minimum capsule clearance against an obstacle capsule.
/// Returns NaN on null pointers, mismatched/out-of-range `n_joints`, or non-finite inputs.
///
/// # Safety
/// `offsets_ptr` and `axes_ptr` must be readable for `n_joints * 3` `f64` values, `q_ptr` and `radii_ptr` for `n_joints`, and `obs_p0_ptr`/`obs_p1_ptr` for 3 `f64` values.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_fk_min_clearance(
    offsets_ptr: *const f64,
    axes_ptr: *const f64,
    q_ptr: *const f64,
    radii_ptr: *const f64,
    n_joints: usize,
    obs_p0_ptr: *const f64,
    obs_p1_ptr: *const f64,
    obs_r: f64,
) -> f64 {
    if offsets_ptr.is_null()
        || axes_ptr.is_null()
        || q_ptr.is_null()
        || radii_ptr.is_null()
        || obs_p0_ptr.is_null()
        || obs_p1_ptr.is_null()
        || n_joints == 0
        || n_joints > rt_fk::MAX_JOINTS
    {
        return f64::NAN;
    }
    // SAFETY: Caller guarantees `offsets_ptr` and `axes_ptr` hold `n_joints * 3` readable `f64`s, `q_ptr`/`radii_ptr` hold `n_joints`, and obstacle points hold 3.
    let off_flat = unsafe { core::slice::from_raw_parts(offsets_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `axes_ptr` holds `n_joints * 3` readable `f64`s.
    let ax_flat = unsafe { core::slice::from_raw_parts(axes_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `q_ptr` holds `n_joints` readable `f64`s.
    let q_slice = unsafe { core::slice::from_raw_parts(q_ptr, n_joints) };
    // SAFETY: Caller guarantees `radii_ptr` holds `n_joints` readable `f64`s.
    let r_slice = unsafe { core::slice::from_raw_parts(radii_ptr, n_joints) };
    // SAFETY: Caller guarantees `obs_p0_ptr` holds 3 readable `f64`s.
    let op0 = unsafe { core::slice::from_raw_parts(obs_p0_ptr, 3) };
    // SAFETY: Caller guarantees `obs_p1_ptr` holds 3 readable `f64`s.
    let op1 = unsafe { core::slice::from_raw_parts(obs_p1_ptr, 3) };

    let mut offsets = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    let mut axes = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    for i in 0..n_joints {
        let base = i * 3;
        if !off_flat[base].is_finite()
            || !off_flat[base + 1].is_finite()
            || !off_flat[base + 2].is_finite()
            || !ax_flat[base].is_finite()
            || !ax_flat[base + 1].is_finite()
            || !ax_flat[base + 2].is_finite()
        {
            return f64::NAN;
        }
        offsets[i] = [off_flat[base], off_flat[base + 1], off_flat[base + 2]];
        axes[i] = [ax_flat[base], ax_flat[base + 1], ax_flat[base + 2]];
    }
    if !op0.iter().chain(op1.iter()).all(|v| v.is_finite()) {
        return f64::NAN;
    }

    rt_fk::chain_min_capsule_clearance(
        &offsets[..n_joints],
        &axes[..n_joints],
        q_slice,
        r_slice,
        [op0[0], op0[1], op0[2]],
        [op1[0], op1[1], op1[2]],
        obs_r,
    )
}

/// Zero-heap C-ABI serial-chain FK self-collision clearance across non-adjacent links (`j >= i + 2`).
///
/// # Safety
/// `offsets_ptr` and `axes_ptr` must be readable for `n_joints * 3` `f64` values and `q_ptr`/`radii_ptr` for `n_joints` values.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_fk_self_collision_clearance(
    offsets_ptr: *const f64,
    axes_ptr: *const f64,
    q_ptr: *const f64,
    radii_ptr: *const f64,
    n_joints: usize,
) -> f64 {
    if offsets_ptr.is_null()
        || axes_ptr.is_null()
        || q_ptr.is_null()
        || radii_ptr.is_null()
        || n_joints == 0
        || n_joints > rt_fk::MAX_JOINTS
    {
        return f64::NAN;
    }
    // SAFETY: Caller guarantees `offsets_ptr` is readable for `n_joints * 3` `f64`s.
    let off_flat = unsafe { core::slice::from_raw_parts(offsets_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `axes_ptr` is readable for `n_joints * 3` `f64`s.
    let ax_flat = unsafe { core::slice::from_raw_parts(axes_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `q_ptr` is readable for `n_joints` `f64`s.
    let q_slice = unsafe { core::slice::from_raw_parts(q_ptr, n_joints) };
    // SAFETY: Caller guarantees `radii_ptr` is readable for `n_joints` `f64`s.
    let r_slice = unsafe { core::slice::from_raw_parts(radii_ptr, n_joints) };
    let mut offsets = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    let mut axes = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    for i in 0..n_joints {
        let base = i * 3;
        if !off_flat[base].is_finite()
            || !off_flat[base + 1].is_finite()
            || !off_flat[base + 2].is_finite()
            || !ax_flat[base].is_finite()
            || !ax_flat[base + 1].is_finite()
            || !ax_flat[base + 2].is_finite()
        {
            return f64::NAN;
        }
        offsets[i] = [off_flat[base], off_flat[base + 1], off_flat[base + 2]];
        axes[i] = [ax_flat[base], ax_flat[base + 1], ax_flat[base + 2]];
    }
    rt_fk::chain_self_collision_clearance(&offsets[..n_joints], &axes[..n_joints], q_slice, r_slice)
}

/// Zero-heap C-ABI serial-chain FK minimum clearance above horizontal plane `z = floor_z`.
///
/// # Safety
/// `offsets_ptr` and `axes_ptr` must be readable for `n_joints * 3` `f64` values and `q_ptr`/`radii_ptr` for `n_joints` values.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_fk_floor_clearance(
    offsets_ptr: *const f64,
    axes_ptr: *const f64,
    q_ptr: *const f64,
    radii_ptr: *const f64,
    n_joints: usize,
    floor_z: f64,
) -> f64 {
    if offsets_ptr.is_null()
        || axes_ptr.is_null()
        || q_ptr.is_null()
        || radii_ptr.is_null()
        || n_joints == 0
        || n_joints > rt_fk::MAX_JOINTS
    {
        return f64::NAN;
    }
    // SAFETY: Caller guarantees `offsets_ptr` is readable for `n_joints * 3` `f64`s.
    let off_flat = unsafe { core::slice::from_raw_parts(offsets_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `axes_ptr` is readable for `n_joints * 3` `f64`s.
    let ax_flat = unsafe { core::slice::from_raw_parts(axes_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `q_ptr` is readable for `n_joints` `f64`s.
    let q_slice = unsafe { core::slice::from_raw_parts(q_ptr, n_joints) };
    // SAFETY: Caller guarantees `radii_ptr` is readable for `n_joints` `f64`s.
    let r_slice = unsafe { core::slice::from_raw_parts(radii_ptr, n_joints) };
    let mut offsets = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    let mut axes = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    for i in 0..n_joints {
        let base = i * 3;
        if !off_flat[base].is_finite()
            || !off_flat[base + 1].is_finite()
            || !off_flat[base + 2].is_finite()
            || !ax_flat[base].is_finite()
            || !ax_flat[base + 1].is_finite()
            || !ax_flat[base + 2].is_finite()
        {
            return f64::NAN;
        }
        offsets[i] = [off_flat[base], off_flat[base + 1], off_flat[base + 2]];
        axes[i] = [ax_flat[base], ax_flat[base + 1], ax_flat[base + 2]];
    }
    rt_fk::chain_min_floor_clearance(
        &offsets[..n_joints],
        &axes[..n_joints],
        q_slice,
        r_slice,
        floor_z,
    )
}

/// WASM/C-ABI one-call cross-domain AoI + OCC + Dykstra polytope evaluator (`D8`).
pub fn eval_domain_envelope_json(input_json: &str) -> String {
    let payload = match parse_json(input_json.trim()) {
        Ok(v) if v.as_object().is_some() => v,
        _ => return cbf_json_response("malformed_json", false, &[], -1.0, 0),
    };

    let domain = payload
        .get("domain")
        .and_then(|v| v.as_str())
        .unwrap_or("generic")
        .to_string();

    if let (Some(exp_h), Some(act_h)) = (
        payload.get("expected_hash").and_then(|v| v.as_str()),
        payload.get("actual_hash").and_then(|v| v.as_str()),
    ) {
        if exp_h != act_h {
            return to_json_string(&obj(vec![
                ("domain", JsonValue::Str(domain)),
                ("allowed", JsonValue::Bool(false)),
                ("action", JsonValue::Str("escalate".to_string())),
                (
                    "reason",
                    JsonValue::Str("toctou_state_mismatch".to_string()),
                ),
                ("min_slack", JsonValue::Number(-1.0)),
                ("projected", JsonValue::Bool(false)),
            ]));
        }
    }

    if let Some(JsonValue::Number(max_age)) = payload.get("max_age_ms") {
        let obs = match payload.get("observed_at_ms") {
            Some(JsonValue::Number(n)) => Some(*n),
            _ => None,
        };
        let now = match payload.get("now_ms") {
            Some(JsonValue::Number(n)) => Some(*n),
            _ => None,
        };
        let fresh = match (obs, now) {
            (Some(o), Some(n)) if o.is_finite() && n.is_finite() && max_age.is_finite() => {
                let age = n - o;
                age >= 0.0 && age <= *max_age
            }
            _ => false,
        };
        if !fresh {
            return to_json_string(&obj(vec![
                ("domain", JsonValue::Str(domain)),
                ("allowed", JsonValue::Bool(false)),
                ("action", JsonValue::Str("escalate".to_string())),
                ("reason", JsonValue::Str("stale_telemetry".to_string())),
                ("min_slack", JsonValue::Number(-1.0)),
                ("projected", JsonValue::Bool(false)),
            ]));
        }
    }

    let cbf_raw = filter_rt_cbf_json(input_json);
    let parsed = match parse_json(&cbf_raw) {
        Ok(v) => v,
        Err(_) => return cbf_raw,
    };
    let status = parsed
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or("invalid_input");
    let verified_safe = parsed
        .get("verified_safe")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let min_slack = match parsed.get("min_barrier_slack") {
        Some(JsonValue::Number(n)) => *n,
        _ => -1.0,
    };
    let u_filtered = match parsed.get("u_filtered") {
        Some(JsonValue::Array(arr)) => arr.clone(),
        _ => Vec::new(),
    };

    let mut projected = false;
    if let Some(JsonValue::Array(u_nom_arr)) = payload.get("u_nominal") {
        if u_nom_arr.len() == u_filtered.len() {
            for (a, b) in u_nom_arr.iter().zip(u_filtered.iter()) {
                if let (JsonValue::Number(fa), JsonValue::Number(fb)) = (a, b) {
                    if (fa - fb).abs() > 1e-6 {
                        projected = true;
                        break;
                    }
                }
            }
        }
    }

    let action = if !verified_safe {
        "deny"
    } else if projected {
        "project"
    } else {
        "allow"
    };
    to_json_string(&obj(vec![
        ("domain", JsonValue::Str(domain)),
        ("allowed", JsonValue::Bool(verified_safe)),
        ("action", JsonValue::Str(action.to_string())),
        (
            "reason",
            JsonValue::Str(if verified_safe { "ok" } else { status }.to_string()),
        ),
        ("u_filtered", JsonValue::Array(u_filtered)),
        ("min_slack", JsonValue::Number(min_slack)),
        ("projected", JsonValue::Bool(projected)),
    ]))
}

/// WASM/C-ABI one-call cross-domain envelope evaluator (`D8`).
///
/// # Safety
/// `input_ptr` must be null or valid for reading `input_len` bytes; `out_len` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_wasm_domain_eval(
    input_ptr: *const u8,
    input_len: usize,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: Caller guarantees `input_ptr` is null or readable for `input_len` bytes.
    let input = unsafe { read_utf8_cow(input_ptr, input_len) };
    let res = eval_domain_envelope_json(&input);
    write_output_buf(&res, out_len)
}

/// Zero-heap C-ABI branched kinematic-tree self-collision clearance (`R6`).
///
/// # Safety
/// `offsets_ptr` and `axes_ptr` must be readable for `n_joints * 3` `f64` values, and `parents_ptr`/`q_ptr`/`radii_ptr` for `n_joints` values.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_fk_tree_self_collision(
    offsets_ptr: *const f64,
    axes_ptr: *const f64,
    parents_ptr: *const i32,
    q_ptr: *const f64,
    radii_ptr: *const f64,
    n_joints: usize,
) -> f64 {
    if offsets_ptr.is_null()
        || axes_ptr.is_null()
        || parents_ptr.is_null()
        || q_ptr.is_null()
        || radii_ptr.is_null()
        || n_joints == 0
        || n_joints > rt_fk::MAX_JOINTS
    {
        return f64::NAN;
    }
    // SAFETY: Caller guarantees `offsets_ptr` is readable for `n_joints * 3` `f64`s.
    let off_flat = unsafe { core::slice::from_raw_parts(offsets_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `axes_ptr` is readable for `n_joints * 3` `f64`s.
    let ax_flat = unsafe { core::slice::from_raw_parts(axes_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `parents_ptr` is readable for `n_joints` `i32`s.
    let parents = unsafe { core::slice::from_raw_parts(parents_ptr, n_joints) };
    // SAFETY: Caller guarantees `q_ptr` is readable for `n_joints` `f64`s.
    let q_slice = unsafe { core::slice::from_raw_parts(q_ptr, n_joints) };
    // SAFETY: Caller guarantees `radii_ptr` is readable for `n_joints` `f64`s.
    let r_slice = unsafe { core::slice::from_raw_parts(radii_ptr, n_joints) };
    let mut offsets = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    let mut axes = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    for i in 0..n_joints {
        let base = i * 3;
        if !off_flat[base].is_finite()
            || !off_flat[base + 1].is_finite()
            || !off_flat[base + 2].is_finite()
            || !ax_flat[base].is_finite()
            || !ax_flat[base + 1].is_finite()
            || !ax_flat[base + 2].is_finite()
        {
            return f64::NAN;
        }
        offsets[i] = [off_flat[base], off_flat[base + 1], off_flat[base + 2]];
        axes[i] = [ax_flat[base], ax_flat[base + 1], ax_flat[base + 2]];
    }
    rt_fk::tree_self_collision_clearance(
        &offsets[..n_joints],
        &axes[..n_joints],
        parents,
        q_slice,
        r_slice,
    )
}

/// Zero-heap C-ABI branched kinematic-tree self-collision clearance with explicit rigid `joint_origins`
/// and non-coincident sibling collision checking (`R6`).
///
/// # Safety
/// `origins_ptr`, `link_vecs_ptr`, and `axes_ptr` must be readable for `n_joints * 3` `f64` values, and `parents_ptr`/`q_ptr`/`radii_ptr` for `n_joints` values.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_fk_tree_self_collision_with_origins(
    origins_ptr: *const f64,
    link_vecs_ptr: *const f64,
    axes_ptr: *const f64,
    parents_ptr: *const i32,
    q_ptr: *const f64,
    radii_ptr: *const f64,
    n_joints: usize,
) -> f64 {
    if origins_ptr.is_null()
        || link_vecs_ptr.is_null()
        || axes_ptr.is_null()
        || parents_ptr.is_null()
        || q_ptr.is_null()
        || radii_ptr.is_null()
        || n_joints == 0
        || n_joints > rt_fk::MAX_JOINTS
    {
        return f64::NAN;
    }
    // SAFETY: Caller guarantees `origins_ptr` is readable for `n_joints * 3` `f64`s.
    let org_flat = unsafe { core::slice::from_raw_parts(origins_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `link_vecs_ptr` is readable for `n_joints * 3` `f64`s.
    let vec_flat = unsafe { core::slice::from_raw_parts(link_vecs_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `axes_ptr` is readable for `n_joints * 3` `f64`s.
    let ax_flat = unsafe { core::slice::from_raw_parts(axes_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `parents_ptr` is readable for `n_joints` `i32`s.
    let parents = unsafe { core::slice::from_raw_parts(parents_ptr, n_joints) };
    // SAFETY: Caller guarantees `q_ptr` is readable for `n_joints` `f64`s.
    let q_slice = unsafe { core::slice::from_raw_parts(q_ptr, n_joints) };
    // SAFETY: Caller guarantees `radii_ptr` is readable for `n_joints` `f64`s.
    let r_slice = unsafe { core::slice::from_raw_parts(radii_ptr, n_joints) };
    let mut origins = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    let mut link_vecs = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    let mut axes = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    for i in 0..n_joints {
        let base = i * 3;
        if !org_flat[base].is_finite()
            || !org_flat[base + 1].is_finite()
            || !org_flat[base + 2].is_finite()
            || !vec_flat[base].is_finite()
            || !vec_flat[base + 1].is_finite()
            || !vec_flat[base + 2].is_finite()
            || !ax_flat[base].is_finite()
            || !ax_flat[base + 1].is_finite()
            || !ax_flat[base + 2].is_finite()
        {
            return f64::NAN;
        }
        origins[i] = [org_flat[base], org_flat[base + 1], org_flat[base + 2]];
        link_vecs[i] = [vec_flat[base], vec_flat[base + 1], vec_flat[base + 2]];
        axes[i] = [ax_flat[base], ax_flat[base + 1], ax_flat[base + 2]];
    }
    rt_fk::tree_self_collision_clearance_with_origins(
        &origins[..n_joints],
        &link_vecs[..n_joints],
        &axes[..n_joints],
        parents,
        q_slice,
        r_slice,
    )
}

/// Zero-heap C-ABI branched kinematic-tree obstacle clearance (`R6`).
///
/// # Safety
/// `offsets_ptr` and `axes_ptr` must be readable for `n_joints * 3` `f64` values, `parents_ptr`/`q_ptr`/`radii_ptr` for `n_joints`, and `obs_p0_ptr`/`obs_p1_ptr` for 3 `f64` values.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_fk_tree_obstacle_clearance(
    offsets_ptr: *const f64,
    axes_ptr: *const f64,
    parents_ptr: *const i32,
    q_ptr: *const f64,
    radii_ptr: *const f64,
    n_joints: usize,
    obs_p0_ptr: *const f64,
    obs_p1_ptr: *const f64,
    obs_r: f64,
) -> f64 {
    if offsets_ptr.is_null()
        || axes_ptr.is_null()
        || parents_ptr.is_null()
        || q_ptr.is_null()
        || radii_ptr.is_null()
        || obs_p0_ptr.is_null()
        || obs_p1_ptr.is_null()
        || n_joints == 0
        || n_joints > rt_fk::MAX_JOINTS
    {
        return f64::NAN;
    }
    // SAFETY: Caller guarantees `offsets_ptr` is readable for `n_joints * 3` `f64`s.
    let off_flat = unsafe { core::slice::from_raw_parts(offsets_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `axes_ptr` is readable for `n_joints * 3` `f64`s.
    let ax_flat = unsafe { core::slice::from_raw_parts(axes_ptr, n_joints * 3) };
    // SAFETY: Caller guarantees `parents_ptr` is readable for `n_joints` `i32`s.
    let parents = unsafe { core::slice::from_raw_parts(parents_ptr, n_joints) };
    // SAFETY: Caller guarantees `q_ptr` is readable for `n_joints` `f64`s.
    let q_slice = unsafe { core::slice::from_raw_parts(q_ptr, n_joints) };
    // SAFETY: Caller guarantees `radii_ptr` is readable for `n_joints` `f64`s.
    let r_slice = unsafe { core::slice::from_raw_parts(radii_ptr, n_joints) };
    // SAFETY: Caller guarantees `obs_p0_ptr` is readable for 3 `f64`s.
    let op0 = unsafe { core::slice::from_raw_parts(obs_p0_ptr, 3) };
    // SAFETY: Caller guarantees `obs_p1_ptr` is readable for 3 `f64`s.
    let op1 = unsafe { core::slice::from_raw_parts(obs_p1_ptr, 3) };
    let mut offsets = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    let mut axes = [[0.0_f64; 3]; rt_fk::MAX_JOINTS];
    for i in 0..n_joints {
        let base = i * 3;
        if !off_flat[base].is_finite()
            || !off_flat[base + 1].is_finite()
            || !off_flat[base + 2].is_finite()
            || !ax_flat[base].is_finite()
            || !ax_flat[base + 1].is_finite()
            || !ax_flat[base + 2].is_finite()
        {
            return f64::NAN;
        }
        offsets[i] = [off_flat[base], off_flat[base + 1], off_flat[base + 2]];
        axes[i] = [ax_flat[base], ax_flat[base + 1], ax_flat[base + 2]];
    }
    if !op0.iter().chain(op1.iter()).all(|v| v.is_finite()) {
        return f64::NAN;
    }
    rt_fk::tree_min_obstacle_clearance(
        &offsets[..n_joints],
        &axes[..n_joints],
        parents,
        q_slice,
        r_slice,
        &rt_fk::CapsuleObstacle {
            p0: [op0[0], op0[1], op0[2]],
            p1: [op1[0], op1[1], op1[2]],
            radius: obs_r,
        },
    )
}

/// Zero-heap C-ABI weighted CBF-QP solver with hard and soft barriers (`R13`).
///
/// # Safety
/// All non-null input pointers must reference aligned readable buffers matching `m_barriers` and `dim`; `u_out_ptr` must be writable for `dim` elements and optional scalar out pointers must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_cbf_weighted_qp(
    h_diag_ptr: *const f64,
    c_ptr: *const f64,
    a_flat_ptr: *const f64,
    b_ptr: *const f64,
    hard_flags_ptr: *const u8,
    m_barriers: usize,
    dim: usize,
    slack_weight: f64,
    u_min_ptr: *const f64,
    u_max_ptr: *const f64,
    max_iters: usize,
    tol: f64,
    u_out_ptr: *mut f64,
    out_min_hard_slack: *mut f64,
    out_min_soft_slack: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    if h_diag_ptr.is_null() || c_ptr.is_null() || u_out_ptr.is_null() {
        return aetheris_rt_core::rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    if dim == 0
        || dim > aetheris_rt_core::rt_cbf::MAX_DIM
        || m_barriers > aetheris_rt_core::rt_cbf::MAX_BARRIERS
    {
        return aetheris_rt_core::rt_cbf::CBF_STATUS_DIM_MISMATCH;
    }
    if m_barriers > 0 && (a_flat_ptr.is_null() || b_ptr.is_null() || hard_flags_ptr.is_null()) {
        return aetheris_rt_core::rt_cbf::CBF_STATUS_INVALID_INPUT;
    }
    // SAFETY: Caller guarantees `h_diag_ptr` is readable for `dim` `f64`s.
    let h_diag = unsafe { core::slice::from_raw_parts(h_diag_ptr, dim) };
    // SAFETY: Caller guarantees `c_ptr` is readable for `dim` `f64`s.
    let c_vec = unsafe { core::slice::from_raw_parts(c_ptr, dim) };
    let u_min = if u_min_ptr.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `u_min_ptr` is readable for `dim` `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_min_ptr, dim) })
    };
    let u_max = if u_max_ptr.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `u_max_ptr` is readable for `dim` `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_max_ptr, dim) })
    };
    let mut halfspaces = [aetheris_rt_core::rt_cbf::CbfHalfspace {
        a: [0.0_f64; aetheris_rt_core::rt_cbf::MAX_DIM],
        b: 0.0,
    }; aetheris_rt_core::rt_cbf::MAX_BARRIERS];
    let hard_flags: &[u8] = if m_barriers > 0 {
        // SAFETY: Caller guarantees `a_flat_ptr` is readable for `m_barriers * dim` `f64`s.
        let a_flat = unsafe { core::slice::from_raw_parts(a_flat_ptr, m_barriers * dim) };
        // SAFETY: Caller guarantees `b_ptr` is readable for `m_barriers` `f64`s.
        let b_slice = unsafe { core::slice::from_raw_parts(b_ptr, m_barriers) };
        for j in 0..m_barriers {
            let row = &a_flat[j * dim..(j + 1) * dim];
            halfspaces[j] = aetheris_rt_core::rt_cbf::CbfHalfspace::new(row, b_slice[j]);
        }
        // SAFETY: Caller guarantees `hard_flags_ptr` is readable for `m_barriers` bytes.
        unsafe { core::slice::from_raw_parts(hard_flags_ptr, m_barriers) }
    } else {
        &[]
    };
    let res = aetheris_rt_core::rt_cbf::weighted_cbf_qp_solve(
        h_diag,
        c_vec,
        &halfspaces[..m_barriers],
        hard_flags,
        slack_weight,
        &aetheris_rt_core::rt_cbf::SolverConfig {
            u_min,
            u_max,
            max_iters,
            tol,
        },
    );
    // SAFETY: Caller guarantees `u_out_ptr` is uniquely writable for `dim` `f64`s.
    let out_slice = unsafe { core::slice::from_raw_parts_mut(u_out_ptr, dim) };
    out_slice.copy_from_slice(&res.u_filtered[..dim]);
    if !out_min_hard_slack.is_null() {
        // SAFETY: Caller guarantees non-null `out_min_hard_slack` is aligned and writable.
        unsafe {
            *out_min_hard_slack = res.min_hard_slack;
        }
    }
    if !out_min_soft_slack.is_null() {
        // SAFETY: Caller guarantees non-null `out_min_soft_slack` is aligned and writable.
        unsafe {
            *out_min_soft_slack = res.min_soft_slack;
        }
    }
    if !out_iters.is_null() {
        // SAFETY: Caller guarantees non-null `out_iters` is aligned and writable.
        unsafe {
            *out_iters = res.iterations;
        }
    }
    res.status.to_c_code()
}

/// Zero-heap C-ABI GJK convex-polytope minimum distance and separating normal (`R15`).
///
/// # Safety
/// `verts_a_xyz_ptr` and `verts_b_xyz_ptr` must be readable for `n_a * 3` and `n_b * 3` `f64` values; optional out pointers must be null or writable (`out_normal_xyz3` for 3 `f64`s).
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_gjk_distance(
    verts_a_xyz_ptr: *const f64,
    n_a: usize,
    verts_b_xyz_ptr: *const f64,
    n_b: usize,
    out_distance: *mut f64,
    out_intersecting: *mut i32,
    out_normal_xyz3: *mut f64,
) -> i32 {
    if verts_a_xyz_ptr.is_null() || verts_b_xyz_ptr.is_null() {
        return -1;
    }
    if n_a == 0
        || n_b == 0
        || n_a > aetheris_rt_core::perception_3d::MAX_CONVEX_VERTS
        || n_b > aetheris_rt_core::perception_3d::MAX_CONVEX_VERTS
    {
        return -2;
    }
    // SAFETY: Caller guarantees `verts_a_xyz_ptr` is readable for `n_a * 3` `f64`s.
    let flat_a = unsafe { core::slice::from_raw_parts(verts_a_xyz_ptr, n_a * 3) };
    // SAFETY: Caller guarantees `verts_b_xyz_ptr` is readable for `n_b * 3` `f64`s.
    let flat_b = unsafe { core::slice::from_raw_parts(verts_b_xyz_ptr, n_b * 3) };
    let mut va = [[0.0_f64; 3]; aetheris_rt_core::perception_3d::MAX_CONVEX_VERTS];
    let mut vb = [[0.0_f64; 3]; aetheris_rt_core::perception_3d::MAX_CONVEX_VERTS];
    for (dst, chunk) in va[..n_a].iter_mut().zip(flat_a.as_chunks::<3>().0.iter()) {
        if !chunk[0].is_finite() || !chunk[1].is_finite() || !chunk[2].is_finite() {
            return -1;
        }
        *dst = *chunk;
    }
    for (dst, chunk) in vb[..n_b].iter_mut().zip(flat_b.as_chunks::<3>().0.iter()) {
        if !chunk[0].is_finite() || !chunk[1].is_finite() || !chunk[2].is_finite() {
            return -1;
        }
        *dst = *chunk;
    }
    let res = aetheris_rt_core::perception_3d::gjk_distance_convex(&va[..n_a], &vb[..n_b]);
    if !out_distance.is_null() {
        // SAFETY: Caller guarantees non-null `out_distance` is aligned and writable.
        unsafe {
            *out_distance = res.distance;
        }
    }
    if !out_intersecting.is_null() {
        // SAFETY: Caller guarantees non-null `out_intersecting` is aligned and writable.
        unsafe {
            *out_intersecting = if res.intersecting { 1 } else { 0 };
        }
    }
    if !out_normal_xyz3.is_null() {
        // SAFETY: Caller guarantees non-null `out_normal_xyz3` is uniquely writable for 3 `f64`s.
        let n_out = unsafe { core::slice::from_raw_parts_mut(out_normal_xyz3, 3) };
        n_out.copy_from_slice(&res.normal);
    }
    0
}

/// Zero-heap C-ABI trilinear 3D ESDF distance and unit gradient query (`R15`).
///
/// # Safety
/// `grid_ptr` must be readable for `nx * ny * nz` `f64` values, `origin_xyz3_ptr` and `point_xyz3_ptr` for 3 `f64`s; optional out pointers must be null or writable (`out_grad_xyz3` for 3 `f64`s).
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_esdf_query(
    grid_ptr: *const f64,
    nx: usize,
    ny: usize,
    nz: usize,
    voxel_size: f64,
    origin_xyz3_ptr: *const f64,
    point_xyz3_ptr: *const f64,
    out_distance: *mut f64,
    out_grad_xyz3: *mut f64,
    out_in_bounds: *mut i32,
) -> i32 {
    if grid_ptr.is_null()
        || origin_xyz3_ptr.is_null()
        || point_xyz3_ptr.is_null()
        || nx == 0
        || ny == 0
        || nz == 0
        || !voxel_size.is_finite()
        || voxel_size <= 0.0
    {
        return -1;
    }
    let total = match nx.checked_mul(ny).and_then(|nxy| nxy.checked_mul(nz)) {
        Some(t) => t,
        None => return -2,
    };
    // SAFETY: Caller guarantees `grid_ptr` is readable for `total` `f64`s.
    let grid = unsafe { core::slice::from_raw_parts(grid_ptr, total) };
    // SAFETY: Caller guarantees `origin_xyz3_ptr` is readable for 3 `f64`s.
    let origin = unsafe { core::slice::from_raw_parts(origin_xyz3_ptr, 3) };
    // SAFETY: Caller guarantees `point_xyz3_ptr` is readable for 3 `f64`s.
    let point = unsafe { core::slice::from_raw_parts(point_xyz3_ptr, 3) };
    if !origin.iter().chain(point.iter()).all(|v| v.is_finite()) {
        return -1;
    }
    let sample = aetheris_rt_core::perception_3d::esdf_query_distance_grad(
        grid,
        nx,
        ny,
        nz,
        voxel_size,
        [origin[0], origin[1], origin[2]],
        [point[0], point[1], point[2]],
    );
    if !out_distance.is_null() {
        // SAFETY: Caller guarantees non-null `out_distance` is aligned and writable.
        unsafe {
            *out_distance = sample.distance;
        }
    }
    if !out_grad_xyz3.is_null() {
        // SAFETY: Caller guarantees non-null `out_grad_xyz3` is uniquely writable for 3 `f64`s.
        let g_out = unsafe { core::slice::from_raw_parts_mut(out_grad_xyz3, 3) };
        g_out.copy_from_slice(&sample.gradient);
    }
    if !out_in_bounds.is_null() {
        // SAFETY: Caller guarantees non-null `out_in_bounds` is aligned and writable.
        unsafe {
            *out_in_bounds = if sample.in_bounds { 1 } else { 0 };
        }
    }
    0
}

/// Zero-heap C-ABI decentralized multi-agent separation CBF velocity filter.
///
/// # Safety
/// Non-null input slices must be readable for `dim` (`2` or `3`) or `n_neighbors * 8` `f64` elements; `u_out_ptr` must be writable for `dim` elements and optional out scalars must be null or writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aetheris_rt_swarm_cbf_filter(
    ego_pos_ptr: *const f64,
    ego_vel_ptr: *const f64,
    u_nom_ptr: *const f64,
    dim: usize,
    ego_radius: f64,
    ego_priority: f64,
    neighbors_flat_ptr: *const f64,
    n_neighbors: usize,
    alpha: f64,
    u_min_ptr: *const f64,
    u_max_ptr: *const f64,
    kd: f64,
    max_iters: usize,
    tol: f64,
    u_out_ptr: *mut f64,
    out_min_slack: *mut f64,
    out_iters: *mut usize,
) -> i32 {
    if ego_pos_ptr.is_null() || ego_vel_ptr.is_null() || u_nom_ptr.is_null() || u_out_ptr.is_null()
    {
        return -1;
    }
    if (dim != 2 && dim != 3) || (n_neighbors > 0 && neighbors_flat_ptr.is_null()) {
        return -2;
    }
    // SAFETY: Caller guarantees `ego_pos_ptr` is readable for `dim` `f64`s.
    let ego_pos = unsafe { core::slice::from_raw_parts(ego_pos_ptr, dim) };
    // SAFETY: Caller guarantees `ego_vel_ptr` is readable for `dim` `f64`s.
    let ego_vel = unsafe { core::slice::from_raw_parts(ego_vel_ptr, dim) };
    // SAFETY: Caller guarantees `u_nom_ptr` is readable for `dim` `f64`s.
    let u_nom = unsafe { core::slice::from_raw_parts(u_nom_ptr, dim) };
    let neighbors = if n_neighbors > 0 {
        // SAFETY: Caller guarantees `neighbors_flat_ptr` is readable for `n_neighbors * 8` `f64`s.
        unsafe { core::slice::from_raw_parts(neighbors_flat_ptr, n_neighbors * 8) }
    } else {
        &[]
    };
    let u_min = if u_min_ptr.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `u_min_ptr` is readable for `dim` `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_min_ptr, dim) })
    };
    let u_max = if u_max_ptr.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `u_max_ptr` is readable for `dim` `f64`s.
        Some(unsafe { core::slice::from_raw_parts(u_max_ptr, dim) })
    };

    let res = aetheris_rt_core::rt_cbf::rt_swarm_cbf_filter(
        ego_pos,
        ego_vel,
        u_nom,
        ego_radius,
        ego_priority,
        neighbors,
        n_neighbors,
        alpha,
        u_min,
        u_max,
        kd,
        max_iters,
        tol,
    );
    // SAFETY: Caller guarantees `u_out_ptr` is uniquely writable for `dim` `f64`s.
    let u_out = unsafe { core::slice::from_raw_parts_mut(u_out_ptr, dim) };
    u_out.copy_from_slice(&res.u_filtered[..dim]);
    if !out_min_slack.is_null() {
        // SAFETY: Caller guarantees non-null `out_min_slack` is aligned and writable.
        unsafe {
            *out_min_slack = res.min_barrier_slack;
        }
    }
    if !out_iters.is_null() {
        // SAFETY: Caller guarantees non-null `out_iters` is aligned and writable.
        unsafe {
            *out_iters = res.iterations;
        }
    }
    res.status.to_c_code()
}

/// Lock-free C-ABI atomic Seqlock writer for 8-byte-aligned ASMB shared-memory buffers (`R11`).
///
/// # Safety
/// `shm_ptr` must be 8-byte-aligned and writable for `shm_len` bytes, input slices readable for `state_dim` / `control_dim` `f64` values, and `out_seq` null or writable.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_asmb_atomic_write(
    shm_ptr: *mut u8,
    shm_len: usize,
    timestamp_ns: u64,
    min_barrier_slack: f64,
    tank_energy: f64,
    watchdog_scale: f64,
    state_ptr: *const f64,
    state_dim: usize,
    u_nom_ptr: *const f64,
    u_filt_ptr: *const f64,
    control_dim: usize,
    out_seq: *mut u64,
) -> i32 {
    if shm_ptr.is_null()
        || state_ptr.is_null()
        || u_nom_ptr.is_null()
        || u_filt_ptr.is_null()
        || shm_len < aetheris_rt_core::seqlock::ASMB_HEADER_SIZE
    {
        return -1;
    }
    if state_dim == 0
        || state_dim > aetheris_rt_core::seqlock::ASMB_MAX_STATE_DIM
        || control_dim == 0
        || control_dim > aetheris_rt_core::seqlock::ASMB_MAX_CONTROL_DIM
        || !(shm_ptr as usize)
            .is_multiple_of(core::mem::align_of::<core::sync::atomic::AtomicU64>())
    {
        return -2;
    }
    // SAFETY: `shm_ptr` is non-null, 8-byte aligned, and caller guarantees `shm_len` writable bytes.
    let shm_buf = unsafe { core::slice::from_raw_parts_mut(shm_ptr, shm_len) };
    // SAFETY: Caller guarantees `state_ptr` is readable for `state_dim` `f64`s.
    let state = unsafe { core::slice::from_raw_parts(state_ptr, state_dim) };
    // SAFETY: Caller guarantees `u_nom_ptr` is readable for `control_dim` `f64`s.
    let u_nom = unsafe { core::slice::from_raw_parts(u_nom_ptr, control_dim) };
    // SAFETY: Caller guarantees `u_filt_ptr` is readable for `control_dim` `f64`s.
    let u_filt = unsafe { core::slice::from_raw_parts(u_filt_ptr, control_dim) };
    match aetheris_rt_core::seqlock::atomic_asmb_write_frame(
        shm_buf,
        &aetheris_rt_core::seqlock::AsmbPayload {
            timestamp_ns,
            min_barrier_slack,
            tank_energy,
            watchdog_scale,
            state,
            u_nominal: u_nom,
            u_filtered: u_filt,
        },
    ) {
        Some(seq) => {
            if !out_seq.is_null() {
                // SAFETY: Caller guarantees non-null `out_seq` is aligned and writable.
                unsafe {
                    *out_seq = seq;
                }
            }
            0
        }
        None => -2,
    }
}

/// Lock-free C-ABI atomic Seqlock reader for 8-byte-aligned ASMB shared-memory buffers (`R11`).
///
/// # Safety
/// `shm_ptr` must be 8-byte-aligned and readable for `shm_len` bytes; non-null output pointers must be aligned and writable for their respective scalars or `state_dim`/`control_dim` elements.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_asmb_atomic_read(
    shm_ptr: *const u8,
    shm_len: usize,
    state_dim: usize,
    control_dim: usize,
    max_retries: usize,
    out_seq: *mut u64,
    out_frame_index: *mut u64,
    out_timestamp_ns: *mut u64,
    out_min_slack: *mut f64,
    out_tank_energy: *mut f64,
    out_watchdog_scale: *mut f64,
    out_state_ptr: *mut f64,
    out_u_nom_ptr: *mut f64,
    out_u_filt_ptr: *mut f64,
) -> i32 {
    if shm_ptr.is_null() || shm_len < aetheris_rt_core::seqlock::ASMB_HEADER_SIZE {
        return -1;
    }
    if state_dim == 0
        || state_dim > aetheris_rt_core::seqlock::ASMB_MAX_STATE_DIM
        || control_dim == 0
        || control_dim > aetheris_rt_core::seqlock::ASMB_MAX_CONTROL_DIM
        || !(shm_ptr as usize)
            .is_multiple_of(core::mem::align_of::<core::sync::atomic::AtomicU64>())
    {
        return -2;
    }
    // SAFETY: `shm_ptr` is non-null, 8-byte aligned, and caller guarantees `shm_len` readable bytes.
    let shm_buf = unsafe { core::slice::from_raw_parts(shm_ptr, shm_len) };
    let frame = match aetheris_rt_core::seqlock::atomic_asmb_read_frame(shm_buf, max_retries) {
        Some(f) => f,
        None => return 1,
    };
    if frame.state_dim != state_dim || frame.control_dim != control_dim {
        return -2;
    }
    if !out_seq.is_null() {
        // SAFETY: Caller guarantees non-null `out_seq` is aligned and writable.
        unsafe {
            *out_seq = frame.seq;
        }
    }
    if !out_frame_index.is_null() {
        // SAFETY: Caller guarantees non-null `out_frame_index` is aligned and writable.
        unsafe {
            *out_frame_index = frame.frame_index;
        }
    }
    if !out_timestamp_ns.is_null() {
        // SAFETY: Caller guarantees non-null `out_timestamp_ns` is aligned and writable.
        unsafe {
            *out_timestamp_ns = frame.timestamp_ns;
        }
    }
    if !out_min_slack.is_null() {
        // SAFETY: Caller guarantees non-null `out_min_slack` is aligned and writable.
        unsafe {
            *out_min_slack = frame.min_barrier_slack;
        }
    }
    if !out_tank_energy.is_null() {
        // SAFETY: Caller guarantees non-null `out_tank_energy` is aligned and writable.
        unsafe {
            *out_tank_energy = frame.tank_energy;
        }
    }
    if !out_watchdog_scale.is_null() {
        // SAFETY: Caller guarantees non-null `out_watchdog_scale` is aligned and writable.
        unsafe {
            *out_watchdog_scale = frame.watchdog_scale;
        }
    }
    if !out_state_ptr.is_null() {
        // SAFETY: Caller guarantees non-null `out_state_ptr` is uniquely writable for `state_dim` `f64`s.
        let dst = unsafe { core::slice::from_raw_parts_mut(out_state_ptr, state_dim) };
        dst.copy_from_slice(&frame.state[..state_dim]);
    }
    if !out_u_nom_ptr.is_null() {
        // SAFETY: Caller guarantees non-null `out_u_nom_ptr` is uniquely writable for `control_dim` `f64`s.
        let dst = unsafe { core::slice::from_raw_parts_mut(out_u_nom_ptr, control_dim) };
        dst.copy_from_slice(&frame.u_nominal[..control_dim]);
    }
    if !out_u_filt_ptr.is_null() {
        // SAFETY: Caller guarantees non-null `out_u_filt_ptr` is uniquely writable for `control_dim` `f64`s.
        let dst = unsafe { core::slice::from_raw_parts_mut(out_u_filt_ptr, control_dim) };
        dst.copy_from_slice(&frame.u_filtered[..control_dim]);
    }
    0
}

/// Zero-heap C-ABI ISO/TS 15066 SSM & PFL 3D velocity clamp (`R17`).
///
/// # Safety
/// `v_nom_xyz3_ptr` and `approach_xyz3_ptr` must be readable for 3 `f64`s; `v_out_xyz3_ptr` must be writable for 3 `f64`s; optional out pointers must be null or writable.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aetheris_rt_iso15066_clamp(
    v_nom_xyz3_ptr: *const f64,
    sep_dist_m: f64,
    approach_xyz3_ptr: *const f64,
    v_human_closing_mps: f64,
    t_reaction_s: f64,
    t_stop_s: f64,
    a_max_brake_mps2: f64,
    c_intrusion_m: f64,
    z_sensor_err_m: f64,
    contact_permitted: i32,
    robot_eff_mass_kg: f64,
    body_region_code: u8,
    v_out_xyz3_ptr: *mut f64,
    out_max_speed: *mut f64,
    out_intervened: *mut i32,
) -> i32 {
    if v_nom_xyz3_ptr.is_null() || approach_xyz3_ptr.is_null() || v_out_xyz3_ptr.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `v_nom_xyz3_ptr` is readable for 3 `f64`s.
    let v_in = unsafe { core::slice::from_raw_parts(v_nom_xyz3_ptr, 3) };
    // SAFETY: Caller guarantees `approach_xyz3_ptr` is readable for 3 `f64`s.
    let app_in = unsafe { core::slice::from_raw_parts(approach_xyz3_ptr, 3) };
    let (v_safe, v_cap, intervened) = aetheris_rt_core::iso15066::iso15066_clamp_velocity(
        [v_in[0], v_in[1], v_in[2]],
        sep_dist_m,
        [app_in[0], app_in[1], app_in[2]],
        v_human_closing_mps,
        t_reaction_s,
        t_stop_s,
        a_max_brake_mps2,
        c_intrusion_m,
        z_sensor_err_m,
        contact_permitted != 0,
        robot_eff_mass_kg,
        aetheris_rt_core::iso15066::BodyRegion::from_u8(body_region_code),
    );
    // SAFETY: Caller guarantees `v_out_xyz3_ptr` is uniquely writable for 3 `f64`s.
    let v_out = unsafe { core::slice::from_raw_parts_mut(v_out_xyz3_ptr, 3) };
    v_out.copy_from_slice(&v_safe);
    if !out_max_speed.is_null() {
        // SAFETY: Caller guarantees non-null `out_max_speed` is aligned and writable.
        unsafe {
            *out_max_speed = v_cap;
        }
    }
    if !out_intervened.is_null() {
        // SAFETY: Caller guarantees non-null `out_intervened` is aligned and writable.
        unsafe {
            *out_intervened = if intervened { 1 } else { 0 };
        }
    }
    0
}

/// Zero-heap C-ABI single-actuator power-law bus-current calculation (`R19`).
#[no_mangle]
pub extern "C" fn aetheris_rt_bus_current(
    tau: f64,
    omega: f64,
    a: f64,
    n: f64,
    eta: f64,
    v_bus: f64,
) -> f64 {
    aetheris_rt_core::power_cbf::bus_current_f64(tau, omega, a, n, eta, v_bus)
}

/// Zero-heap C-ABI multi-bus and total-pack current-limited torque scaling (`R19`).
///
/// # Safety
/// Pointer arguments must point to valid buffers matching `n_joints` / `n_branches` elements; `out_scale` and `out_intervened` may be null.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn aetheris_rt_scale_bus_torques(
    tau_nom_ptr: *const f64,
    omega_ptr: *const f64,
    a_ptr: *const f64,
    n_ptr: *const f64,
    eta_ptr: *const f64,
    bus_id_ptr: *const u8,
    n_joints: usize,
    bus_limits_ptr: *const f64,
    n_branches: usize,
    v_bus: f64,
    idle_current_a: f64,
    max_total_current_a: f64,
    tau_out_ptr: *mut f64,
    out_scale: *mut f64,
    out_intervened: *mut i32,
) -> i32 {
    if tau_nom_ptr.is_null()
        || omega_ptr.is_null()
        || a_ptr.is_null()
        || n_ptr.is_null()
        || eta_ptr.is_null()
        || bus_id_ptr.is_null()
        || bus_limits_ptr.is_null()
        || tau_out_ptr.is_null()
        || n_joints == 0
        || n_joints > aetheris_rt_core::power_cbf::MAX_JOINTS_POWER
        || n_branches == 0
        || n_branches > aetheris_rt_core::power_cbf::MAX_BUS_BRANCHES
    {
        return -1;
    }
    // SAFETY: Caller guarantees `tau_nom_ptr` is readable for `n_joints` `f64`s.
    let tau_nom = unsafe { core::slice::from_raw_parts(tau_nom_ptr, n_joints) };
    // SAFETY: Caller guarantees `omega_ptr` is readable for `n_joints` `f64`s.
    let omega = unsafe { core::slice::from_raw_parts(omega_ptr, n_joints) };
    // SAFETY: Caller guarantees `a_ptr` is readable for `n_joints` `f64`s.
    let a = unsafe { core::slice::from_raw_parts(a_ptr, n_joints) };
    // SAFETY: Caller guarantees `n_ptr` is readable for `n_joints` `f64`s.
    let n = unsafe { core::slice::from_raw_parts(n_ptr, n_joints) };
    // SAFETY: Caller guarantees `eta_ptr` is readable for `n_joints` `f64`s.
    let eta = unsafe { core::slice::from_raw_parts(eta_ptr, n_joints) };
    // SAFETY: Caller guarantees `bus_id_ptr` is readable for `n_joints` bytes.
    let bus_id = unsafe { core::slice::from_raw_parts(bus_id_ptr, n_joints) };
    // SAFETY: Caller guarantees `bus_limits_ptr` is readable for `n_branches` `f64`s.
    let bus_limits = unsafe { core::slice::from_raw_parts(bus_limits_ptr, n_branches) };
    // SAFETY: Caller guarantees `tau_out_ptr` is uniquely writable for `n_joints` `f64`s.
    let tau_out = unsafe { core::slice::from_raw_parts_mut(tau_out_ptr, n_joints) };

    let (scale, intervened) = aetheris_rt_core::power_cbf::scale_torques_for_bus_limits(
        tau_nom,
        &aetheris_rt_core::power_cbf::BusPowerParams {
            omega,
            a,
            n,
            eta,
            bus_id,
            bus_limits_a: bus_limits,
            v_bus,
            idle_current_a,
            max_total_current_a,
        },
        tau_out,
    );
    if !out_scale.is_null() {
        // SAFETY: Caller guarantees non-null `out_scale` is aligned and writable.
        unsafe {
            *out_scale = scale;
        }
    }
    if !out_intervened.is_null() {
        // SAFETY: Caller guarantees non-null `out_intervened` is aligned and writable.
        unsafe {
            *out_intervened = if intervened { 1 } else { 0 };
        }
    }
    0
}

/// Zero-heap C-ABI strict RFC 8032 Ed25519 signature verifier (`SEC-5`). Returns 1 if valid, 0 if invalid, -1 on null pointers.
///
/// # Safety
/// `pubkey32_ptr` must be readable for 32 bytes, `sig64_ptr` for 64 bytes, and `msg_ptr` for `msg_len` bytes when `msg_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_ed25519_verify(
    pubkey32_ptr: *const u8,
    msg_ptr: *const u8,
    msg_len: usize,
    sig64_ptr: *const u8,
) -> i32 {
    if pubkey32_ptr.is_null() || sig64_ptr.is_null() || (msg_len > 0 && msg_ptr.is_null()) {
        return -1;
    }
    // SAFETY: Caller guarantees `pubkey32_ptr` is readable for 32 bytes.
    let pk_slice = unsafe { core::slice::from_raw_parts(pubkey32_ptr, 32) };
    // SAFETY: Caller guarantees `sig64_ptr` is readable for 64 bytes.
    let sig_slice = unsafe { core::slice::from_raw_parts(sig64_ptr, 64) };
    let msg_slice = if msg_len == 0 {
        &[][..]
    } else {
        // SAFETY: Caller guarantees non-null `msg_ptr` is readable for `msg_len` bytes.
        unsafe { core::slice::from_raw_parts(msg_ptr, msg_len) }
    };
    let mut pk = [0u8; 32];
    pk.copy_from_slice(pk_slice);
    let mut sig = [0u8; 64];
    sig.copy_from_slice(sig_slice);
    if aetheris_rt_core::security_tcb::ed25519_verify_rfc8032(&pk, msg_slice, &sig) {
        1
    } else {
        0
    }
}

/// Zero-heap C-ABI strict RFC 8032 Ed25519 public-key validator (`SEC-5`).
/// Returns 1 iff `pubkey32_ptr` canonically encodes a non-identity point in the prime-order subgroup `<B>`,
/// 0 if invalid/small-order/mixed-order, and -1 on null pointer.
///
/// # Safety
/// `pubkey32_ptr` must be readable for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_ed25519_validate_pubkey(pubkey32_ptr: *const u8) -> i32 {
    if pubkey32_ptr.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `pubkey32_ptr` is readable for 32 bytes.
    let pk_slice = unsafe { core::slice::from_raw_parts(pubkey32_ptr, 32) };
    let mut pk = [0u8; 32];
    pk.copy_from_slice(pk_slice);
    if aetheris_rt_core::security_tcb::ed25519_validate_pubkey_rfc8032(&pk) {
        1
    } else {
        0
    }
}

/// Zero-heap C-ABI RFC 8032 Ed25519 public-key derivation (`SEC-5`).
/// Returns 0 on success, -1 on null pointer.
///
/// # Safety
/// `seed32_ptr` must be readable for 32 bytes and `out_pubkey32_ptr` writable for 32 bytes.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_ed25519_pubkey(
    seed32_ptr: *const u8,
    out_pubkey32_ptr: *mut u8,
) -> i32 {
    if seed32_ptr.is_null() || out_pubkey32_ptr.is_null() {
        return -1;
    }
    // SAFETY: Caller guarantees `seed32_ptr` is readable for 32 bytes.
    let seed_slice = unsafe { core::slice::from_raw_parts(seed32_ptr, 32) };
    let mut seed = [0u8; 32];
    seed.copy_from_slice(seed_slice);
    let pk = aetheris_rt_core::security_tcb::ed25519_public_key_rfc8032(&seed);
    // SAFETY: Caller guarantees `out_pubkey32_ptr` is uniquely writable for 32 bytes.
    let out_slice = unsafe { core::slice::from_raw_parts_mut(out_pubkey32_ptr, 32) };
    out_slice.copy_from_slice(&pk);
    0
}

/// Zero-heap C-ABI RFC 8032 Ed25519 deterministic signer (`SEC-5`).
/// Returns 0 on success, -1 on null pointer.
///
/// # Safety
/// `seed32_ptr` must be readable for 32 bytes, `msg_ptr` for `msg_len` bytes when `msg_len > 0`,
/// and `out_sig64_ptr` must be writable for 64 bytes.
#[no_mangle]
pub unsafe extern "C" fn aetheris_rt_ed25519_sign(
    seed32_ptr: *const u8,
    msg_ptr: *const u8,
    msg_len: usize,
    out_sig64_ptr: *mut u8,
) -> i32 {
    if seed32_ptr.is_null() || out_sig64_ptr.is_null() || (msg_len > 0 && msg_ptr.is_null()) {
        return -1;
    }
    // SAFETY: Caller guarantees `seed32_ptr` is readable for 32 bytes.
    let seed_slice = unsafe { core::slice::from_raw_parts(seed32_ptr, 32) };
    let msg_slice = if msg_len == 0 {
        &[][..]
    } else {
        // SAFETY: Caller guarantees non-null `msg_ptr` is readable for `msg_len` bytes.
        unsafe { core::slice::from_raw_parts(msg_ptr, msg_len) }
    };
    let mut seed = [0u8; 32];
    seed.copy_from_slice(seed_slice);
    let sig = aetheris_rt_core::security_tcb::ed25519_sign_rfc8032(&seed, msg_slice);
    // SAFETY: Caller guarantees `out_sig64_ptr` is uniquely writable for 64 bytes.
    let out_slice = unsafe { core::slice::from_raw_parts_mut(out_sig64_ptr, 64) };
    out_slice.copy_from_slice(&sig);
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_pretool_and_scrub_json_work_and_c_abi_roundtrips() {
        let deny_json = evaluate_pretool_json(
            r#"{"tool_name":"Bash","tool_input":{"command":"rm -rf /"}}"#,
            "devin",
            "dev",
        );
        let parsed_deny = parse_json(&deny_json).unwrap();
        assert_eq!(
            parsed_deny.get("decision").and_then(|v| v.as_str()),
            Some("deny")
        );
        assert_eq!(
            parsed_deny.get("reason_code").and_then(|v| v.as_str()),
            Some("layer1_shell_parser_veto")
        );

        let allow_json = evaluate_pretool_json(
            r#"{"tool_name":"Bash","tool_input":{"command":"git status"}}"#,
            "claude",
            "dev",
        );
        let parsed_allow = parse_json(&allow_json).unwrap();
        assert_eq!(
            parsed_allow.get("decision").and_then(|v| v.as_str()),
            Some("allow")
        );

        // Exercise alloc / dealloc + C-ABI entrypoints
        let sample = format!(
            "token={} <IMPORTANT>",
            ["sk", "live", "test9988776655"].join("_")
        );
        let in_bytes = sample.as_bytes();
        let in_ptr = aetheris_wasm_alloc(in_bytes.len());
        // SAFETY: Test just allocated `in_bytes.len()` writable bytes at `in_ptr`.
        unsafe {
            core::ptr::copy_nonoverlapping(in_bytes.as_ptr(), in_ptr, in_bytes.len());
        }
        let mut out_len: usize = 0;
        // SAFETY: `in_ptr` is readable for `in_bytes.len()` bytes and `out_len` is stack-allocated writable.
        let out_ptr =
            unsafe { aetheris_wasm_scrub(in_ptr, in_bytes.len(), &mut out_len as *mut usize) };
        // SAFETY: `aetheris_wasm_scrub` returned a valid UTF-8 allocation of `out_len` bytes.
        let out_str = unsafe {
            let s = core::slice::from_raw_parts(out_ptr, out_len);
            std::str::from_utf8(s).unwrap().to_string()
        };
        // SAFETY: `in_ptr` and `out_ptr` were allocated by `aetheris_wasm_alloc` / `aetheris_wasm_scrub` and are freed once here.
        unsafe {
            aetheris_wasm_dealloc(in_ptr, in_bytes.len());
            aetheris_wasm_dealloc(out_ptr, out_len);
        }

        let parsed_scrub = parse_json(&out_str).unwrap();
        assert_eq!(
            parsed_scrub.get("secrets_found").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert_eq!(
            parsed_scrub
                .get("injection_detected")
                .and_then(|v| v.as_bool()),
            Some(true)
        );
    }

    #[test]
    fn c_abi_rt_cbf_project_and_filter_or_brake_cover_all_statuses() {
        // 1. Safe projection: 2D with 2 halfspaces u0 >= 0.4, u1 <= -0.2 (i.e. -u1 >= 0.2)
        let a_flat = [1.0_f64, 0.0, 0.0, -1.0];
        let b_vec = [0.4_f64, 0.2];
        let u_nom = [-0.5_f64, 0.8];
        let u_min = [-2.0_f64, -2.0];
        let u_max = [2.0_f64, 2.0];
        let mut u_out = [0.0_f64; 2];
        let mut slack = -99.0_f64;
        let mut iters = 0usize;

        // SAFETY: All stack slices and scalar output pointers match the passed dimensions in this test.
        let rc = unsafe {
            aetheris_rt_cbf_project(
                a_flat.as_ptr(),
                b_vec.as_ptr(),
                2,
                2,
                u_nom.as_ptr(),
                u_min.as_ptr(),
                u_max.as_ptr(),
                200,
                1e-10,
                u_out.as_mut_ptr(),
                &mut slack as *mut f64,
                &mut iters as *mut usize,
            )
        };
        assert_eq!(rc, 0);
        assert!((u_out[0] - 0.4).abs() < 1e-9);
        assert!((u_out[1] - (-0.2)).abs() < 1e-9);
        assert!(slack >= -1e-9);
        assert!(iters >= 1);

        // 2. Zero barriers (m_barriers == 0) with null A/b and unbounded u_min/u_max
        let mut u_free = [0.0_f64; 2];
        // SAFETY: Null optional bounds/A/b with `m_barriers == 0`; `u_nom` and `u_free` hold 2 elements.
        let rc_zero = unsafe {
            aetheris_rt_cbf_project(
                core::ptr::null(),
                core::ptr::null(),
                0,
                2,
                u_nom.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                200,
                1e-9,
                u_free.as_mut_ptr(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_zero, 0);
        assert_eq!(u_free, u_nom);

        // 3. Infeasible constraints -> 1 (UnsafeNoSolution) on project, 2 (SimplexFallback) on filter_or_brake
        let a_bad = [1.0_f64, -1.0];
        let b_bad = [1.5_f64, 1.5];
        let u_nom_1 = [0.2_f64];
        let q_dot_1 = [0.6_f64];
        let lo_1 = [-1.0_f64];
        let hi_1 = [1.0_f64];
        let mut out_1 = [0.0_f64; 1];
        let mut slack_1 = 0.0_f64;

        // SAFETY: All stack slices and scalar output pointers match `m_barriers=2, dim=1`.
        let rc_infeas = unsafe {
            aetheris_rt_cbf_project(
                a_bad.as_ptr(),
                b_bad.as_ptr(),
                2,
                1,
                u_nom_1.as_ptr(),
                lo_1.as_ptr(),
                hi_1.as_ptr(),
                100,
                1e-9,
                out_1.as_mut_ptr(),
                &mut slack_1 as *mut f64,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_infeas, 1);

        // SAFETY: All stack slices and scalar output pointers match `m_barriers=2, dim=1`.
        let rc_brake = unsafe {
            aetheris_rt_cbf_filter_or_brake(
                a_bad.as_ptr(),
                b_bad.as_ptr(),
                2,
                1,
                u_nom_1.as_ptr(),
                lo_1.as_ptr(),
                hi_1.as_ptr(),
                q_dot_1.as_ptr(),
                2.0,
                100,
                1e-9,
                out_1.as_mut_ptr(),
                &mut slack_1 as *mut f64,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_brake, 2);
        // -2.0 * 0.6 = -1.2 -> clipped to lo_1 = -1.0
        assert!((out_1[0] - (-1.0)).abs() < 1e-12);

        // 4. Null pointer and dimension mismatch error codes (-1 and -2)
        assert_eq!(
            // SAFETY: Intentionally passing null `a_flat_ptr` to exercise guarded `-1` error return.
            unsafe {
                aetheris_rt_cbf_project(
                    core::ptr::null(),
                    b_bad.as_ptr(),
                    1,
                    1,
                    u_nom_1.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    50,
                    1e-9,
                    out_1.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            },
            -1
        );
        assert_eq!(
            // SAFETY: Intentionally passing `dim=0` to exercise guarded `-2` error return.
            unsafe {
                aetheris_rt_cbf_project(
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    0,
                    u_nom_1.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    50,
                    1e-9,
                    out_1.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            },
            -2
        );
        assert_eq!(
            // SAFETY: Intentionally passing null `q_dot_ptr` to exercise guarded `-1` error return.
            unsafe {
                aetheris_rt_cbf_filter_or_brake(
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    1,
                    u_nom_1.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    2.0,
                    50,
                    1e-9,
                    out_1.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                )
            },
            -1
        );

        // Swarm separation CBF C-ABI check
        let ego_pos = [0.0_f64, 0.0_f64];
        let ego_vel = [1.0_f64, 0.0_f64];
        let u_nom_2 = [1.0_f64, 0.0_f64];
        let u_min_2 = [-2.0_f64, -2.0_f64];
        let u_max_2 = [2.0_f64, 2.0_f64];
        let neigh = [0.6_f64, 0.0, 0.0, -1.0, 0.0, 0.0, 0.3, 4.0];
        let mut sw_out = [0.0_f64; 2];
        let mut sw_slack = 0.0_f64;
        // SAFETY: All stack slices and output buffers match `dim=2` and `n_neighbors=1`.
        let rc_sw = unsafe {
            aetheris_rt_swarm_cbf_filter(
                ego_pos.as_ptr(),
                ego_vel.as_ptr(),
                u_nom_2.as_ptr(),
                2,
                0.3,
                1.0,
                neigh.as_ptr(),
                1,
                2.0,
                u_min_2.as_ptr(),
                u_max_2.as_ptr(),
                1.5,
                200,
                1e-9,
                sw_out.as_mut_ptr(),
                &mut sw_slack as *mut f64,
                core::ptr::null_mut(),
            )
        };
        assert_eq!(rc_sw, 0);
        assert!(sw_out[0] < 1.0);
        assert!(sw_slack >= -1e-6);
    }

    #[test]
    fn wasm_rt_cbf_filter_json_and_c_abi_roundtrip() {
        let req_safe = r#"{"u_nominal":[-1.0,0.5],"A":[[2.0,0.0]],"b":[1.0],"u_min":[-2.0,-2.0],"u_max":[2.0,2.0],"q_dot":[0.4,-0.2],"kd":2.0,"max_iters":200,"tol":1e-9}"#;
        let in_b = req_safe.as_bytes();
        let mut out_len: usize = 0;
        // SAFETY: `in_b` is a valid stack byte slice and `out_len` is stack-allocated writable.
        let out_ptr = unsafe {
            aetheris_wasm_rt_cbf_filter(in_b.as_ptr(), in_b.len(), &mut out_len as *mut usize)
        };
        // SAFETY: `aetheris_wasm_rt_cbf_filter` returned a valid UTF-8 allocation of `out_len` bytes.
        let raw_safe = unsafe {
            let s = core::slice::from_raw_parts(out_ptr, out_len);
            std::str::from_utf8(s).unwrap().to_string()
        };
        // SAFETY: `out_ptr` was allocated by `aetheris_wasm_rt_cbf_filter` and is freed once here.
        unsafe { aetheris_wasm_dealloc(out_ptr, out_len) };

        let parsed = parse_json(&raw_safe).unwrap();
        assert_eq!(parsed.get("status").and_then(|v| v.as_str()), Some("safe"));
        assert_eq!(
            parsed.get("verified_safe").and_then(|v| v.as_bool()),
            Some(true)
        );
        if let Some(JsonValue::Array(u_arr)) = parsed.get("u_filtered") {
            assert_eq!(u_arr.len(), 2);
            if let JsonValue::Number(u0) = u_arr[0] {
                assert!((u0 - 0.5).abs() < 1e-9);
            } else {
                panic!("expected number");
            }
        } else {
            panic!("expected u_filtered array");
        }

        // Infeasible with q_dot -> simplex_braking_engaged
        let req_simplex = r#"{"u_nominal":[0.5],"A":[[1.0],[-1.0]],"b":[1.2,1.2],"u_min":[-1.0],"u_max":[1.0],"q_dot":[0.3],"kd":2.0}"#;
        let parsed_sim = parse_json(&filter_rt_cbf_json(req_simplex)).unwrap();
        assert_eq!(
            parsed_sim.get("status").and_then(|v| v.as_str()),
            Some("simplex_braking_engaged")
        );
        assert_eq!(
            parsed_sim.get("verified_safe").and_then(|v| v.as_bool()),
            Some(false)
        );

        // Infeasible without q_dot -> unsafe_no_solution
        let req_unsafe =
            r#"{"u_nominal":[0.5],"A":[[1.0],[-1.0]],"b":[1.2,1.2],"u_min":[-1.0],"u_max":[1.0]}"#;
        let parsed_un = parse_json(&filter_rt_cbf_json(req_unsafe)).unwrap();
        assert_eq!(
            parsed_un.get("status").and_then(|v| v.as_str()),
            Some("unsafe_no_solution")
        );
        assert_eq!(
            parsed_un.get("verified_safe").and_then(|v| v.as_bool()),
            Some(false)
        );

        // Watchdog scale C-ABI check
        assert!((aetheris_rt_cbf_watchdog_scale(25.0, 50.0, 100.0) - 1.0).abs() < 1e-12);
        assert!((aetheris_rt_cbf_watchdog_scale(100.0, 50.0, 100.0) - 0.5).abs() < 1e-12);
    }
}
