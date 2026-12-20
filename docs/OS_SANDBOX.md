# OS Sandbox Enforcement

Status: **Linux Bubblewrap escape-corpus CI job is green** (verified in CI run [`50528581873`](https://github.com/drtikov/microbrainsforagents/actions/runs/50528581873) and subsequent pushes including `c3f0610`; tracked in [Issue #9](https://github.com/drtikov/microbrainsforagents/issues/9)). macOS Seatbelt and Windows `aetheris-gate` retain the narrower boundaries documented below.

`aetheris_microbrains/core/os_sandbox.py` is the single source of truth for backend resolution (`resolve_sandbox_backend`), command wrapping (`build_os_sandbox_command`), and truthful capability reporting (`sandbox_capabilities`). `OsSandboxProvider` delegates to those functions rather than guessing capabilities from `sys.platform`.

## Backend capability matrix

| Backend | Platform | Capabilities reported | Notes |
|---|---|---|---|
| `bwrap` | Linux | `filesystem_containment`, `user_namespace`, `ipc_restriction`, `process_restriction` (only when `prlimit` limits are applied), `network_denial` (only when `deny_net=True`) | Never reports `seccomp` or `landlock`. Uses `--unshare-pid --unshare-ipc --unshare-uts --die-with-parent --new-session`, plus `--unshare-net` when `deny_net=True`. |
| `seatbelt` | macOS | `filesystem_containment`, `network_denial` (only when `deny_net=True`) | No process-count, CPU, or memory limits; no CI runtime coverage yet. |
| `srt` | Any (if on `PATH`) | `filesystem_containment` | Returns `None` when `deny_net=True` because network denial cannot be proved with this invocation config. |
| `aetheris-gate` (`landlock`) | Linux | `landlock`, `filesystem_containment`, `network_denial` (when `deny_net=True`), `seccomp` (when `seccomp_profile` is set), `user_namespace` (when `unshare=True`) | `rust/aetheris-gate/src/sandbox.rs` installs seccomp `net-deny` when `--deny-net` is passed and fails closed if Landlock or seccomp setup fails (unless `--allow-degraded-sandbox`). `unshare()` is best-effort when userns is restricted by the kernel. |
| `aetheris-gate` (`job`) | Windows | `job_object`, `process_restriction` | `rust/aetheris-gate/src/sandbox.rs` on Windows enforces only a Job Object (`KILL_ON_JOB_CLOSE`, `DIE_ON_UNHANDLED_EXCEPTION`, `ACTIVE_PROCESS_LIMIT = 32`, optional memory/CPU caps). There is **no** AppContainer, restricted token, filesystem containment, or WFP/firewall network denial. |

## Flags and environment variables

| Flag (hook / daemon) | Env var | Default | Effect |
|---|---|---|---|
| `--sandbox-wrap` | `AETHERIS_SANDBOX_WRAP` | `none` | Selects backend (`none`, `srt`, `bwrap`, `seatbelt`, `landlock`, `job`, `aetheris-gate`, `auto`). |
| `--sandbox-deny-net` | `AETHERIS_SANDBOX_DENY_NET` | unset (`0`) | Propagates `deny_net=True` through `hook.py` and `hook_daemon.py` to the selected backend. When set, the hook rebuilds the command rather than reusing an unverified hypervisor rewrite. |
| `--sandbox-required` | `AETHERIS_SANDBOX_REQUIRED` | unset (`0`) | Forces fail-closed denial even when `--sandbox-wrap auto` is selected. |
| — | `AETHERIS_SANDBOX_MAX_PROCS` | `512` | Passed to `prlimit --nproc=N:N` for `bwrap`. Set to `0` to disable. |
| — | `AETHERIS_SANDBOX_MAX_MEM_MB` | unset | Passed to `prlimit --as=BYTES:BYTES` for `bwrap` when set. |
| — | `AETHERIS_SANDBOX_MAX_CPU_S` | unset | Passed to `prlimit --cpu=S:S` for `bwrap` when set. |

## Fail-closed semantics

- **Explicit backend = required.** Selecting any explicit backend (`bwrap`, `seatbelt`, `srt`, `aetheris-gate`, `landlock`, `job`) fails closed with `decision="deny"`, `reason_code="sandbox_unavailable"` if the backend binary, platform support, `prlimit` (when limits are requested for `bwrap`), or `deny_net` guarantee is unavailable.
- **`auto` is best-effort unless required.** With `--sandbox-wrap auto` and no `--sandbox-required` / `AETHERIS_SANDBOX_REQUIRED=1`, an unavailable backend leaves `decision="allow"` with `sandbox.applied=False`. Setting `sandbox_required=True` makes `auto` fail closed.
- **MCP proxy downstream commands fail closed.** `StdioMCPDownstreamClient.effective_command()` raises `SandboxUnavailableError` whenever `sandbox_mode != "none"` and `aetheris-gate` cannot wrap the command. `mcp_proxy.py` exits with code `2` instead of silently launching an unsandboxed child.

## Hosts without command-rewrite support

These hosts cannot receive a rewritten command from the hook output contract and therefore fail closed with `reason_code="sandbox_unsupported_host"` whenever sandboxing is required:

- `hermes`
- `codex`
- `kimi`
- `cline`
- `generic`

## Resource-limit caveats (`RLIMIT_NPROC`)

- `bwrap` limits are applied via `util-linux` `prlimit` (`--nproc`, `--as`, `--cpu`). If any limit is requested and `prlimit` is missing, `build_os_sandbox_command` returns `None` and required sandboxing fails closed.
- `RLIMIT_NPROC` is **per-UID** on Linux, is **not enforced for `root`**, and is **not a cgroup quota**. It bounds runaway fork bombs for unprivileged users, not total host usage across distinct UIDs.

## Unsupported-platform boundary

- **Linux:** `bwrap` escape corpus (`aetheris_microbrains/tests/test_os_sandbox_escape_corpus.py`) is mandatory in the `sandbox-escape-corpus` CI job with `AETHERIS_REQUIRE_BWRAP=1` (missing `bwrap` or `prlimit` fails the test rather than skipping).
- **macOS:** `seatbelt` enforces filesystem and network rules only (no process/CPU/memory limits) and currently has no mandatory CI runtime coverage.
- **Windows:** `bwrap` and `seatbelt` are explicitly unavailable (`resolve_sandbox_backend` returns `None`, `select_provider` raises `IsolationSelectionError`). `aetheris-gate` on Windows provides Job Object process/memory/CPU containment only—no filesystem or network isolation. The `test-windows` CI job executes the platform-independent boundary tests and skips Linux runtime tests.
