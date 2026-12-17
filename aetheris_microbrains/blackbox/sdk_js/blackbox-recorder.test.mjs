import { strict as assert } from "node:assert";
import { createHash } from "node:crypto";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import {
  BlackBoxRecorderService,
  EventChain,
  sanitize,
  stableStringify,
} from "./blackbox-recorder.mjs";

function readEvents(path) {
  return readFileSync(path, "utf8")
    .split("\n")
    .filter((line) => line.trim().length > 0)
    .map((line) => JSON.parse(line));
}

function verifyChain(events) {
  let prev = null;
  for (const [i, event] of events.entries()) {
    assert.equal(event.seq, i, "seq must be contiguous");
    assert.equal(event.prev_hash, prev, "prev_hash must link");
    const body = { ...event };
    delete body.hash;
    const expected = createHash("sha256").update(stableStringify(body), "utf8").digest("hex");
    assert.equal(event.hash, expected, "hash must match the canonical body");
    prev = event.hash;
  }
}

test("stableStringify sorts keys and matches compact JSON", () => {
  assert.equal(stableStringify({ b: 1, a: [2, { d: 3, c: 4 }] }), '{"a":[2,{"c":4,"d":3}],"b":1}');
});

test("sanitize redacts sensitive strings but keeps numbers", () => {
  const clean = sanitize({ prompt: "secret text", prompt_tokens: 12, nested: { api_key: "k" } });
  assert.equal(clean.prompt.redacted, true);
  assert.equal(clean.prompt.chars, "secret text".length);
  assert.equal(clean.prompt.sha256.length, 64);
  assert.equal(clean.prompt_tokens, 12);
  assert.equal(clean.nested.api_key.redacted, true);
});

test("service records a hash chain, maps actions and redacts", () => {
  const dir = mkdtempSync(join(tmpdir(), "bb-aura-"));
  const service = new BlackBoxRecorderService({ runDir: dir });
  service.register({});
  service.onAction({ type: "SYSCALL", call: "memory.read", args: { prompt: "top secret" }, traceId: "tr-1" });
  service.onAction({ type: "COMPUTE_CHARGE", units: 42, currency: "compute" });
  service.onAction({ type: "KERNEL/SERVICE_ERROR", message: "boom", traceId: "tr-2" });
  service.onAction({ type: "SOMETHING_ELSE", traceId: "tr-3" });
  service.shutdown();

  const path = join(dir, "events.jsonl");
  const raw = readFileSync(path, "utf8");
  assert.equal(raw.includes("top secret"), false, "secret must never hit disk");

  const events = readEvents(path);
  assert.deepEqual(
    events.map((e) => e.kind),
    ["run.start", "tool.call", "budget.update", "run.error", "note", "run.end"],
  );
  assert.equal(events[2].payload.amount, 42);
  assert.equal(events[2].payload.unit, "compute");
  verifyChain(events);
});

test("chain resumes an existing log", () => {
  const dir = mkdtempSync(join(tmpdir(), "bb-aura-"));
  const first = new EventChain({ runDir: dir });
  first.append({ kind: "note", payload: { n: 1 } });
  const second = new EventChain({ runDir: dir });
  second.append({ kind: "note", payload: { n: 2 } });
  const events = readEvents(join(dir, "events.jsonl"));
  assert.equal(events.length, 2);
  assert.equal(events[1].seq, 1);
  assert.equal(events[1].prev_hash, events[0].hash);
});
