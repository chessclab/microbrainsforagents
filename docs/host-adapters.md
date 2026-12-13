# Host adapters: mandatory vs advisory controls

Aetheris Microbrains integrates with many coding-agent hosts, and the hosts do
not enforce a hook verdict equally. This document separates what the gate
*requires* from what a host may treat as a suggestion.

## Enforcement model

A `PreToolUse` verdict is **mandatory** only when the host treats it as
binding. There are two mechanisms:

1. **Exit code** - the Claude-compatible contract: exit `2` blocks and feeds
   stderr back to the model, exit `0` continues.
2. **Structured verdict** - a JSON `permissionDecision` of `deny`, `allow` or
   `ask` (hosts differ in which values they honor; `ask` is advisory on hosts
   that ignore it).

A host that ignores the hook, or that runs it asynchronously, turns every gate
into an **advisory** control. The capability flags below describe the host;
they are declarations, not something this repository can enforce at runtime.

## Capability flags (`HostSpec`)

| Flag | Meaning |
|---|---|
| `supports_http_daemon` | The host can call the long-lived hook daemon over HTTP; otherwise the CLI hook is used. |
| `supports_replace_tool_output` | The `PostToolUse` hook may rewrite the tool output (DLP scrubbing). Without it, scrubbing is advisory or must happen elsewhere. |
| `plugin_exit_code_passthrough` | The host honors the plugin's process exit code as a verdict. |
| `returns_hso_directly_http` | The host expects `hookSpecificOutput` directly in the HTTP response. |
| `uses_on_failure_block` | The host supports a fail-closed hook failure mode (`onFailure: block`, or `fail_closed` for Hermes). Without it a crashing hook can be ignored - the gate must fail closed *inside* the hook. |
| `integration_kind` | `hook`, `esm_plugin`, `extension`, `sdk` or `mcp` - how the host loads the integration. |

Failure inside the gate is always handled to fail closed: the hook returns a
deny/escalate verdict rather than an exception, independently of the host.

## Current catalog

Generated from `HOST_SPECS` (`aetheris_microbrains/hosts/specs.py`); regenerate
when adding a host.

| host | family | integration | http daemon | replace output | exit passthrough | hso via http | onFailure block |
|---|---|---|---|---|---|---|---|
| antigravity | antigravity | hook | False | False | False | True | False |
| claude | claude_compat | hook | True | True | False | False | True |
| codex | codex | hook | False | False | False | False | True |
| grok | grok | hook | False | True | False | False | False |
| devin | devin | hook | False | False | False | False | False |
| cline | cline | hook | False | False | False | False | False |
| mcode | claude_compat | hook | True | False | False | False | False |
| ouroboros | claude_compat | sdk | True | True | False | False | False |
| prime | claude_compat | sdk | True | True | False | False | False |
| kimi | claude_compat | hook | True | False | False | False | False |
| openclaw | openclaw | esm_plugin | True | False | False | True | False |
| opencode | plugin_block | esm_plugin | True | False | True | True | False |
| kilocode | plugin_block | esm_plugin | True | False | True | True | False |
| pi | plugin_block | extension | True | False | True | True | False |
| omp | plugin_block | extension | True | False | True | True | False |
| qoder | claude_compat | hook | True | True | False | False | False |
| qwen | claude_compat | hook | True | False | False | False | False |
| zcode | claude_compat | hook | True | True | False | False | False |
| openhands | claude_compat | hook | True | True | False | False | False |
| hermes | hermes | hook | False | False | False | False | True |
| generic | generic | hook | False | False | False | False | False |

## What is verified in this repository

- `HOST_SPECS` and `HOST_REGISTRY` agree on contract, family, HTTP-daemon and
  output-replacement support (`validate_host_specs_parity`).
- The compiled hook configuration reflects `uses_on_failure_block` for the
  standard hook shape and the host-specific shapes (Hermes `fail_closed`).
- Per-host response formatting is covered by the host integration tests.

## Known limits

- Whether a host *actually* honors a verdict is a property of the host, not of
  this repository; the flags record the documented contract.
- `permissionDecision: ask` is ignored by some hosts - it is advisory there.
- Post-tool output replacement is only as strong as
  `supports_replace_tool_output`.
- GPIO/GPU, external services and physical hardware remain out of scope for
  adapter tests.
