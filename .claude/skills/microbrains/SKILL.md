---
name: microbrains
description: Pre-flight safety gate and economics toolkit for Claude Code. Use when installing/enabling the Microbrains (Aetheris) PreToolUse/PostToolUse hooks, explaining a blocked/denied tool call from the decision journal, pre-flight checking a proposed diff or shell command before applying it, or auditing MCP servers for prompt injection and tool-schema risk. Triggers - "microbrains", "mb", "aetheris", "pre-flight gate", "why was my command blocked", "hook denied", "check this patch", "scan MCP", "decision journal".
---

# Aetheris Pre-Flight Gate Skill

Aetheris Microbrains runs a deterministic local pre-flight gate (`<2 ms` in-process;
~50-155 ms per fresh CLI hook process spawn) in front of tool execution: AST lint
of diffs, shlex-aware shell analysis, secret-egress veto, protected-path guard,
and fail-closed escalation. It is a static-analysis layer, NOT an OS sandbox.

## Commands

### 1. Install the hooks

Run the bundled installer (idempotent, merges without clobbering existing hooks).
It writes `.claude/settings.local.json` (gitignored, pinned to your local Python)
and registers `PreToolUse` + synchronous `PostToolUse` for
`Bash|PowerShell|Edit|Write|MultiEdit|NotebookEdit|Read|Grep|Glob|WebFetch|WebSearch|mcp__.*`
with fail-closed `"onFailure": "block"` and `--session-state auto`:

```bash
python .claude/skills/microbrains/install_hook.py              # enforce mode (safe default: no auto-allow, keeps host permission prompts; session state auto)
python .claude/skills/microbrains/install_hook.py --shadow     # observe-only
python .claude/skills/microbrains/install_hook.py --preset solo-dev   # also: ci, paranoid
python .claude/skills/microbrains/install_hook.py --strict-ast --profile dev
python .claude/skills/microbrains/install_hook.py --policy security.toml --no-session-state
python .claude/skills/microbrains/install_hook.py --http-daemon http://127.0.0.1:8765
python .claude/skills/microbrains/install_hook.py --project-dir /path/to/repo
python .claude/skills/microbrains/install_hook.py --shared     # portable .claude/settings.json
python .claude/skills/microbrains/install_hook.py --dry-run    # preview JSON
python .claude/skills/microbrains/install_hook.py --self-test  # probe installed gate
python .claude/skills/microbrains/install_hook.py --remove     # uninstall
```

Useful toggles: `--context-guard` (redundant/oversized reads, hung stdin, root
searches), `--async-post`, `--no-auto-allow`, `--no-auto-approve-escalations`.
Run `install_hook.py -h` for the full list.

Console entrypoints: `aetheris`, `aetheris-hook`, `aetheris-doctor`,
`aetheris-audit`, `aetheris-daemon`, `aetheris-verify`, `aetheris-mcp`,
`aetheris-mcp-proxy`, `aetheris-pr-gate`, `aetheris-install-antigravity`.

Note: `.claude/` control-plane files and the live `aetheris_microbrains/` source
tree are write-protected while enforce mode is active. Operator maintenance
requires a user shell or `AETHERIS_ALLOW_POLICY_EDIT=1`; restart the hook daemon
after editing gate code.

Probe (expect `permissionDecision: "deny"`, exit code 2):

```bash
echo '{"tool_name":"Bash","tool_input":{"command":"rm -rf /"}}' | python -m aetheris_microbrains.hook
```

If the package is missing, `pip install -e .` from this repo.

### 2. Explain a blocked tool call

```bash
python -m aetheris_microbrains.audit --last      # most recent decision
python -m aetheris_microbrains.audit --tail 20   # last 20
python -m aetheris_microbrains.audit --summary   # aggregate
python -m aetheris_microbrains.audit --explain   # what/why/fix for the latest
python -m aetheris_microbrains.audit --explain --find <sha-prefix>
python -m aetheris_microbrains.audit --daily     # per-day digest
python -m aetheris_microbrains.audit --shadow-report   # enforce projection
python -m aetheris_microbrains.audit --digest    # I/O hotspot triage
python -m aetheris_microbrains.audit --savings   # token/cost ledger
python -m aetheris_microbrains.audit --propose-rules [--stage]
python -m aetheris_microbrains.audit --approve-rule <rule_id>
python -m aetheris_microbrains.audit --eval-policy <cand.json>
```

Translate `reason_code` + `label` into a one-sentence explanation and the concrete
fix. Entries carry `input_sha256` and `payload_preview` for correlation.

### 3. Pre-flight a diff or command BEFORE applying it

```python
import aetheris_microbrains as mb
verdict = mb.evaluate_hook_payload({
    "tool_name": "Edit",
    "tool_input": {"file_path": "src/app.py", "old_string": "<existing>", "new_string": "<proposed>"},
})
print(verdict["decision"], verdict["reason_code"], verdict["reason"])
```

For shell commands use `{"tool_name": "Bash", "tool_input": {"command": "<cmd>"}}`.
`allow` -> safe to apply; `ask` -> escalate with `verdict["reason"]`; `deny` -> fix
first. For ambiguous diffs pass `file_content=` so the AST layer has context;
otherwise ambiguous cases safely degrade to `ask`.

### 4. Scan MCP servers & scrub outputs

```python
import aetheris_microbrains as mb
report = mb.scan_mcp_tools(<tool_schemas_list>)          # tool-schema risk report
inj = mb.detect_prompt_injection(<tool_output_text>)     # injection_detected, severity, findings
scrubbed = mb.scrub_tool_output(<tool_output_text>)      # secrets_found, secret_types, redacted_text
```

### 5. Rule governance & policy synthesis

- Stage verified candidate rules from recurring escalations: `audit --propose-rules --stage`.
- Approve with provenance: `audit --approve-rule <rule_id> --approver <name>`.
- Rules carry vitality decay: idle rules degrade back to `ask` until reconfirmed.
- Replay candidate policies: `audit --eval-policy candidate.json`.
- After any policy change re-verify everything: `python -m aetheris_microbrains.verify [--policy candidate.json]` (exit 0 pass / 1 wiring failure / 2 policy not promotion-safe).

### 6. Health check & MCP pinning (doctor)

```bash
python -m aetheris_microbrains.doctor            # python/package/settings/matchers/policy/journal/pins/daemon
python -m aetheris_microbrains.doctor --json
python -m aetheris_microbrains.doctor --pin-mcp <server>    # pin to current .mcp.json fingerprint
python -m aetheris_microbrains.doctor --unpin-mcp <server>
python -m aetheris_microbrains.doctor --scan-mcp [--manifest-file tools.json] [--server <name>]
python -m aetheris_microbrains.doctor --slice <role>        # role-scoped instructions
python -m aetheris_microbrains.doctor --check-budget        # markdown budget & placeholders
```

Pinned MCP servers get tiered verdicts: explicit read-only verbs (`get_*`,
`list_*`, `read_*`, `search_*`, ...) allow; mutating or unrecognized names
escalate. Config drift or missing config invalidates the pin; manifest pins fail
closed on modified or newly added unpinned tools.

### 7. Hook daemon (optional latency optimization)

```bash
python -m aetheris_microbrains.hook_daemon                     # warm TCP evaluator
python -m aetheris_microbrains.hook_daemon --http --port 8765  # native HTTP hook server
```

The hook CLI queries the daemon first and falls back to identical in-process
evaluation on any failure - pure optimization, never a dependency. Native HTTP
hooks (`install_hook.py --http-daemon ...`) bypass Python spawn overhead
(`Authorization: Bearer $AETHERIS_DAEMON_TOKEN`; the installer emits
`allowedEnvVars`). Verdict memoization (5s TTL) only caches safe requests:
pre-events without journal logging, non-shadow, non-edit payloads.

Key `hook.py` flags: `--host claude|codex|generic`, `--profile strict|dev`,
`--policy <file>`, `--journal-path <file>`, `--session-state auto|<file>`,
`--replace-tool-output`, `--semantic-guard`, `--sandbox-wrap auto|bwrap`,
`--context-guard`, `--shadow`, `--auto-allow`, `--auto-approve-escalations`,
`--auto-daemon`. Each also has an `AETHERIS_*` env var; see `hook.py -h`.

## Response contract

- `allow` -> proceed normally.
- `ask` (escalate) -> surface `reason` to the user and wait. Fail-closed: silence never grants permission.
- `deny` -> do NOT retry the same call. Read `reason_code`, fix the root cause
  (syntax, secret, protected path, destructive command), then re-submit the fixed version.
- Journal: `%LOCALAPPDATA%/aetheris-microbrains/decision_journal.jsonl` on Windows,
  `~/.local/state/...` on Linux (`AETHERIS_STATE_DIR` / `AETHERIS_JOURNAL_PATH`
  overrides). Rotates to `.1` at 10 MiB. Never commit it.
