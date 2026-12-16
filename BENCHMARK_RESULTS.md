# Microbrains Performance Benchmark Results

Real measurements from the Aetheris Microbrains HTTP server integrated with Hermes Agent.

## Test Environment
- **Server**: FastAPI + FastMCP on `127.0.0.1:8080`
- **Hardware**: CPU (NumPy) policy path; OpenCL GPU was available but the accelerator is optional and off the hook critical path
- **Brains Loaded**: 40+ neuro-brains (5 preloaded)
- **Measurement Date**: 2026-11-22

## Performance Metrics

### Intent Classification
- **Mean**: 6.66ms
- **Median**: 5.83ms
- **Min**: 3.64ms
- **Max**: 14.18ms
- **StdDev**: 2.69ms
- **Samples**: 25

### Code Validation
- **Mean**: 7.62ms
- **Median**: 5.11ms
- **Min**: 3.63ms
- **Max**: 19.50ms
- **StdDev**: 5.06ms
- **Samples**: 10

### Candidate Prefilter
- **Mean**: 11.33ms
- **Median**: 4.96ms
- **Min**: 3.88ms
- **Max**: 63.78ms
- **StdDev**: 18.51ms
- **Samples**: 10

### Health Check (Server Overhead)
- **Mean**: 4.44ms
- **Median**: 3.44ms
- **Min**: 1.77ms
- **Max**: 12.93ms
- **StdDev**: 3.15ms
- **Samples**: 20

## Comparison: With vs Without Microbrains

| Task | Microbrains (measured) | Simulated Direct LLM | Simulated-Baseline Speedup |
|------|-------------|------------|---------|
| Intent Classification | 6.66ms | 515.26ms | **77.4x** |
| Typical Agent Step | 14.28ms | 2515.26ms | **176.1x** |

## Token Savings
- **Tool Schema Tokens**: 350 → 183 tokens (top-4 narrowing)
- **Saved**: 167 tokens per step
- **Reduction**: 47.7%

## Real-World Impact

For a typical 10-step agent loop:
- **Without microbrains**: ~5.2s LLM routing + ~20s manual review = **~25.2s**
- **With microbrains**: ~67ms intent + ~76ms validation = **~0.14s**
- **Time saved**: ~25s per 10-step loop = **~99.4% faster**

## Key Findings

1. **Sub-10ms localhost HTTP latency** for intent classification (`6.66ms` mean) and code validation (`7.62ms` mean)
2. **77-176x speedup vs simulated baseline** (compared against a simulated 500ms `asyncio.sleep(0.5)` + hardcoded 2,000ms manual-review allowance, not live LLM API calls)
3. **47.7% token reduction** on tool schemas
4. **Minimal server overhead** (4.44ms health checks)
5. **40+ specialized brains** available for domain-specific tasks

## Integration

The microbrains provide:
- **Pre-flight safety**: AST analysis + secret scrubbing
- **Deterministic routing**: SHA-256 MoE tool selection
- **Conformal abstention**: Calibrated confidence with escalation
- **Sub-ms in-process core**: <2ms p95 warm in-process CPU/GPU evaluation (`6.66ms` mean over localhost HTTP)

## Usage

```bash
# Start core HTTP server (/health + /microbrain/* endpoints)
python -m aetheris_microbrains.core.microbrain_server

# Verify (health-only pass for core server; full /health + /mcp pass for aetheris-mcp --http)
python check_microbrain.py

# Hermes MCP config (requires aetheris-mcp --http --port 8080 or start_microbrain.bat)
mcp_servers:
  aetheris-microbrains:
    type: "http"
    url: "http://127.0.0.1:8080/mcp"
```

## Test Cases

The benchmark used:
- **5 intent queries**: code_gen, debug, research, refactor, test
- **1 code sample**: Function with missing return type
- **4 candidates**: test_func, dangerous code, good_function, invalid code

All Microbrains measurements are real (no simulation). The "Direct LLM" column is **simulated**: 500 ms simulated LLM latency plus a hardcoded 2,000 ms manual-review allowance, not a live LLM measurement.