// BlackBoxRecorderService - an Aura kernel IService that records Black Box events.
//
// Dependency-free ESM. It writes the same append-only, hash-chained JSONL
// contract as src/blackbox/events.py (canonical JSON + SHA-256), so a log
// written here verifies with the Python `bb verify` tool.
//
// Wire it into Aura's kernel with:
//   Kernel.registerService(new BlackBoxRecorderService({ runDir: "data/blackbox" }))

import { createHash, randomUUID } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

export const SCHEMA_VERSION = "0.1.0";

const REDACT_KEYS = [
  "prompt",
  "content",
  "messages",
  "apikey",
  "token",
  "secret",
  "password",
  "authorization",
  "env",
];

function normalizeKey(key) {
  return String(key).toLowerCase().replace(/[^a-z0-9]/g, "");
}

function isSensitiveKey(key) {
  const k = normalizeKey(key);
  return REDACT_KEYS.some((needle) => k === needle || (needle.length >= 5 && k.includes(needle)));
}

function sha256Hex(text) {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function redactString(value) {
  return {
    redacted: true,
    type: "str",
    chars: value.length,
    sha256: sha256Hex(value),
  };
}

/** Replace sensitive string values with a length + hash descriptor. */
export function sanitize(value, key = "") {
  if (typeof value === "string") {
    return isSensitiveKey(key) ? redactString(value) : value;
  }
  if (Array.isArray(value)) {
    return value.map((item) => sanitize(item, key));
  }
  if (value !== null && typeof value === "object") {
    const out = {};
    for (const [childKey, child] of Object.entries(value)) {
      out[childKey] = sanitize(child, childKey);
    }
    return out;
  }
  return value;
}

/** JSON with sorted object keys and no whitespace - matches Python's canonical_json. */
export function stableStringify(value) {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return "[" + value.map(stableStringify).join(",") + "]";
  }
  const keys = Object.keys(value)
    .filter((key) => value[key] !== undefined)
    .sort();
  return "{" + keys.map((key) => JSON.stringify(key) + ":" + stableStringify(value[key])).join(",") + "}";
}

/**
 * A timestamp with a guaranteed fractional part.
 *
 * Python parses an integral timestamp as int, and the Event model re-serializes
 * it as `...0.0`, which would break the hash. Forcing a fraction keeps both
 * languages printing the same shortest representation.
 */
function nowTs() {
  const ms = Date.now();
  return (ms % 1000 === 0 ? ms + 1 : ms) / 1000;
}

function hexId() {
  return randomUUID().replace(/-/g, "");
}

/** Append-only hash chain over one file, compatible with blackbox.log.EventLog. */
export class EventChain {
  constructor({ runDir, runId = hexId() }) {
    this.runDir = runDir;
    mkdirSync(runDir, { recursive: true });
    this.path = join(runDir, "events.jsonl");
    this.runId = runId;
    this.seq = 0;
    this.prevHash = null;
    this._resume();
  }

  _resume() {
    if (!existsSync(this.path)) {
      return;
    }
    const lines = readFileSync(this.path, "utf8")
      .split("\n")
      .filter((line) => line.trim().length > 0);
    if (lines.length === 0) {
      return;
    }
    const last = JSON.parse(lines[lines.length - 1]);
    this.seq = Number(last.seq) + 1;
    this.prevHash = last.hash ?? null;
    this.runId = last.run_id ?? this.runId;
  }

  append({ kind, actor = "agent", payload = {}, refs = [] }) {
    const body = {
      seq: this.seq,
      event_id: hexId(),
      run_id: this.runId,
      ts: nowTs(),
      kind,
      actor,
      payload: sanitize(payload),
      refs,
      prev_hash: this.prevHash,
      schema_version: SCHEMA_VERSION,
    };
    const hash = sha256Hex(stableStringify(body));
    const event = { ...body, hash };
    appendFileSync(this.path, JSON.stringify(event) + "\n", "utf8");
    this.seq += 1;
    this.prevHash = hash;
    return event;
  }
}

/**
 * Aura IService that forwards kernel activity into a Black Box run.
 *
 * Structural typing only: it does not import Aura, so it can be dropped into
 * the kernel without coupling the two codebases.
 */
export class BlackBoxRecorderService {
  constructor({ runDir, runId, agent = "aura" } = {}) {
    this.name = "blackbox-recorder";
    this.critical = false;
    this.subscribedActions = ["*"];
    this.dependencies = [];
    this.requiredCapabilities = [];
    this.runDir = runDir ?? join(process.cwd(), "data", "blackbox");
    this.runId = runId;
    this.agent = agent;
    this.chain = null;
  }

  register(ctx) {
    this.ctx = ctx;
    this.chain = new EventChain({ runDir: this.runDir, runId: this.runId });
    this.chain.append({
      kind: "run.start",
      actor: "system",
      payload: { agent: this.agent, cwd: process.cwd(), platform: process.platform },
    });
  }

  /** Map one kernel action to a Black Box event. Unknown actions are noted. */
  onAction(action) {
    if (!this.chain) {
      return undefined;
    }
    const type = String(action?.type ?? "UNKNOWN");
    if (/SERVICE_ERROR|KERNEL\/ERROR|FAULT/i.test(type)) {
      this.chain.append({
        kind: "run.error",
        actor: "system",
        payload: { action: type, message: action?.message ?? action?.error, trace_id: action?.traceId },
      });
    } else if (/SYSCALL/i.test(type)) {
      this.chain.append({
        kind: "tool.call",
        payload: {
          event: "syscall",
          call: action?.call,
          trace_id: action?.traceId,
          args: action?.args ?? {},
        },
      });
    } else if (/BUDGET|COMPUTE|ENERGY|CHARGE|SPEND/i.test(type)) {
      this.chain.append({
        kind: "budget.update",
        payload: {
          event: "budget.update",
          amount: action?.units ?? action?.amount ?? 0,
          unit: action?.currency ?? action?.unit ?? "unit",
          kind: action?.kind ?? "compute",
          source: action?.source,
        },
      });
    } else {
      this.chain.append({
        kind: "note",
        payload: { action: type, trace_id: action?.traceId },
      });
    }
    return undefined;
  }

  runCycle() {
    return undefined;
  }

  shutdown() {
    if (this.chain) {
      this.chain.append({ kind: "run.end", actor: "system", payload: { status: "completed" } });
      this.chain = null;
    }
  }

  destroy() {
    this.shutdown();
  }
}
