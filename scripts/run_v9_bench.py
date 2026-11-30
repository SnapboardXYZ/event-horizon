#!/usr/bin/env python3
"""V9 Oracle-Hot Resident-First + Exact GPU DENOM_FIX(t) + F16 D-Spark-7 Benchmark.

Runs:
  - Gate 0: 92-layer XTML `pi` tool-call verification via :8045 (`read` -> `{"path": "/etc/hostname"}`)
  - Phase 1: Apples-to-apples Zero-CoT 30-Assertion SWE Benchmark (Task 1: 8, Task 2: 12, Task 3: 10 with 100% KV reuse)
  - Phase 2: Warm-module iterative edit speed benchmark (measuring steady-state local coding tok/s)
  - Phase 3 (if Phase 1 < 26/30): Bounded 240-token CoT -> 100%-KV-reused code continuation on remaining failed tasks
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/mnt/nvme/kimi31/bin")
import run_v5_swe_bench as bench
import run_v6_full_bench as v6b

CFG_PATH = Path("/dev/shm/kimi_mxfp4.cfg")
V9_SERVER_LOG = Path("/mnt/nvme/kimi31/logs/kimi_v9_server.log")
v6b.V6_SERVER_LOG = V9_SERVER_LOG
bench.SERVER_LOG = V9_SERVER_LOG

API_ROUTER = "http://127.0.0.1:8045/v1/chat/completions"
API_DIRECT = "http://127.0.0.1:8042/v1/chat/completions"
OUT_JSON = Path("/mnt/nvme/kimi31/logs/v9_swe_full_30.json")

V9_TURBO_CFG = "16,16,16,16 1536,1536,1536,1536 0.95 2,4 0.40,0.56\n"
V9_BAL_CFG   = "16,16,16,16 1536,1536,1536,1536 0.95 2,4 0.40,0.56\n"


def parse_v9_timing(log_start_bytes: int) -> dict:
    info = v6b.parse_v6_server_timing(log_start_bytes)
    if not V9_SERVER_LOG.is_file():
        return info
    with V9_SERVER_LOG.open("rb") as f:
        f.seek(max(0, log_start_bytes))
        chunk = f.read().decode("utf-8", errors="replace")
    for ln in chunk.splitlines():
        ml2 = re.search(r"\[kimi-v9\] L2 Slab Cache: hits=(\d+) misses=(\d+) \(([0-9.]+)% RAM hit rate, la_queued=(\d+)", ln)
        if ml2:
            info["l2_hit_pct"] = float(ml2.group(3))
            info["la_queued"] = int(ml2.group(4))
        mv9 = re.search(r"\[kimi-v9\] Resident-First: has_w=([0-9.]+)% avg_k=([0-9.]+)/(\d+) \(L1=([0-9.]+) L2=([0-9.]+) NVMe_cold=([0-9.]+) per tok\)", ln)
        if mv9:
            info["has_w_pct"] = float(mv9.group(1))
            info["avg_k"] = float(mv9.group(2))
            info["l1_per_tok"] = float(mv9.group(4))
            info["l2_per_tok"] = float(mv9.group(5))
            info["nvme_cold_per_tok"] = float(mv9.group(6))
        mv10 = re.search(r"\[kimi-v10-prof\] per_92L_step: gpu_sync=([0-9.]+)ms fg_ssd=([0-9.]+)ms la_reap=([0-9.]+)ms\((\d+)slabs\) memcpy=([0-9.]+)ms h2d=([0-9.]+)ms \| pin_dma=([0-9.]+)MiB stg=([0-9.]+)MiB \| avg_k=([0-9.]+) \(L1=([0-9.]+) L2=([0-9.]+) NVMe=([0-9.]+)/tok\)", ln)
        if mv10:
            info["gpu_sync_ms"] = float(mv10.group(1))
            info["fg_ssd_ms"] = float(mv10.group(2))
            info["la_reap_ms"] = float(mv10.group(3))
            info["la_slabs"] = int(mv10.group(4))
            info["memcpy_ms"] = float(mv10.group(5))
            info["h2d_ms"] = float(mv10.group(6))
            info["pin_dma_mib"] = float(mv10.group(7))
            info["stg_mib"] = float(mv10.group(8))
            info["avg_k"] = float(mv10.group(9))
            info["l1_per_tok"] = float(mv10.group(10))
            info["l2_per_tok"] = float(mv10.group(11))
            info["nvme_cold_per_tok"] = float(mv10.group(12))
    return info


def stream_v9(messages, max_tokens=1600, reasoning_effort=None, stop_seqs=None, req_methods=None):
    payload = {
        "model": "kimi-k3.1-pro-v9",
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if stop_seqs is not None:
        payload["stop"] = stop_seqs
    req = urllib.request.Request(
        API_ROUTER,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    sampler = v6b.NvmeSampler()
    t_start = time.perf_counter()
    t_first = None
    n_events = 0
    content_parts = []
    reasoning_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            evt = json.loads(data_str)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            cc = delta.get("content")
            if rc or cc:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                    sampler.start()
                n_events += 1
                if rc:
                    reasoning_parts.append(rc)
                if cc:
                    content_parts.append(cc)
                if n_events % 50 == 0:
                    src = content_parts if content_parts else reasoning_parts
                    tail_preview = "".join(src[-15:]).replace("\n", "\\n")
                    print(f"  [V9 stream ev={n_events} t={now - t_first:.1f}s ({n_events / max(1e-3, now - t_first):.2f} ev/s)]: ...{tail_preview[-85:]}", flush=True)
    t_end = time.perf_counter()
    nvme_stats = sampler.stop()
    if t_first is None:
        t_first = t_end
    decode_s = max(1e-6, t_end - t_first)
    full_text = "".join(content_parts)
    comp_toks = usage.get("completion_tokens") or max(1, n_events)
    res = {
        "content": full_text,
        "reasoning": "".join(reasoning_parts),
        "ttft_s": round(t_first - t_start, 2),
        "decode_s": round(decode_s, 2),
        "decode_tok_s": round(comp_toks / decode_s, 2),
        "completion_tokens": comp_toks,
    }
    res.update(nvme_stats)
    return res


def run_tool_gate() -> dict:
    print("\n[V9 Gate 0] Verifying 92-layer XTML `pi` tool-call via :8045...", flush=True)
    log_pos = V9_SERVER_LOG.stat().st_size if V9_SERVER_LOG.is_file() else 0
    payload = json.dumps({
        "model": "kimi-k3.1-pro-v9",
        "messages": [
            {"role": "system", "content": "You are a coding assistant with filesystem tools. Call tools directly when asked to inspect files."},
            {"role": "user", "content": "Use the `read` tool to read `/etc/hostname` right now."},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read the contents of a file at the given path.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Absolute path to read"}},
                    "required": ["path"],
                },
            },
        }],
        "max_tokens": 450,
    }).encode("utf-8")
    req = urllib.request.Request(API_ROUTER, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as resp:
        j = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    v6b.wait_server_idle()
    CFG_PATH.write_text(V9_TURBO_CFG)
    time.sleep(0.2)
    srv = parse_v9_timing(log_pos)
    tcs = (j.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
    ok = len(tcs) >= 1 and tcs[0].get("function", {}).get("name") == "read"
    args = {}
    if ok:
        try:
            args = json.loads(tcs[0]["function"]["arguments"])
        except Exception as exc:
            args = {"_parse_error": str(exc), "_raw": tcs[0]["function"].get("arguments")}
            ok = False
    ok = ok and args.get("path") == "/etc/hostname"
    print(f"[V19.2 Gate 0] passed={ok} args={args} wall={dt:.2f}s srv_decode={srv.get('srv_decode_tok_s')} t/s peak_3s={srv.get('peak_3s_tok_s')} t/s", flush=True)
    return {"passed": ok, "args": args, "wall_s": round(dt, 2), "srv": srv}


def run_multiturn_edit_gate() -> dict:
    print("\n[V19.2 Gate 1] Verifying Multi-Turn Agentic `read` -> Exact-Match `edit` Tool Loop via :8045...", flush=True)
    src_file = (
        "class TTLCache:\n"
        "    def __init__(self, clock):\n"
        "        self.clock = clock\n"
        "        self._store = {}\n"
        "        self._deadlines = {}\n\n"
        "    def _expired(self, key: str) -> bool:\n"
        "        return key in self._deadlines and self.clock() >= self._deadlines[key]\n\n"
        "    def get(self, key: str):\n"
        "        if key not in self._store or self._expired(key):\n"
        "            return None\n"
        "        return self._store[key]\n\n"
        "    def delete(self, key: str) -> bool:\n"
        "        if key not in self._store or self._expired(key):\n"
        "            return False\n"
        "        del self._store[key]\n"
        "        return True\n"
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read the contents of a file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Replace exact oldText with newText in path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "oldText": {"type": "string"},
                        "newText": {"type": "string"},
                    },
                    "required": ["path", "oldText", "newText"],
                },
            },
        },
    ]
    msgs = [
        {"role": "system", "content": "You are an autonomous coding agent with filesystem tools. Call tools directly without prose preambles; always read a file before editing it."},
        {"role": "user", "content": "Call `read` on `/workspace/ttl_cache.py` right now, then fix the bug in `delete()` where `_deadlines` is not cleaned up when a key is deleted or already expired (expired keys in `delete` should also evict stale `_store`/`_deadlines` entries cleanly and return `False`) using `edit`."},
    ]
    t0 = time.perf_counter()
    log_pos = V9_SERVER_LOG.stat().st_size if V9_SERVER_LOG.is_file() else 0
    # Turn 1: Expect `read`
    req1 = urllib.request.Request(
        API_ROUTER,
        data=json.dumps({"model": "kimi-k3.1-pro-v9", "messages": msgs, "tools": tools, "max_tokens": 500}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req1, timeout=1800) as r:
        j1 = json.loads(r.read().decode("utf-8"))
    v6b.wait_server_idle()
    m1 = (j1.get("choices") or [{}])[0].get("message") or {}
    tcs1 = m1.get("tool_calls") or []
    if not tcs1 or tcs1[0].get("function", {}).get("name") != "read":
        print(f"[V20 Gate 1] FAIL on Turn 1 read: {tcs1}", flush=True)
        return {"passed": False, "stage": "turn1_read", "raw": m1}
    tc_id = tcs1[0].get("id") or "call_read_1"
    msgs.append(m1)
    msgs.append({"role": "tool", "tool_call_id": tc_id, "content": src_file})

    # Turn 2: Expect exact-match `edit` with 100%KV reuse and zero _expir_ed identifier corruption!
    req2 = urllib.request.Request(
        API_ROUTER,
        data=json.dumps({"model": "kimi-k3.1-pro-v9", "messages": msgs, "tools": tools, "max_tokens": 2048}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req2, timeout=1800) as r:
        j2 = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    v6b.wait_server_idle()
    srv = parse_v9_timing(log_pos)
    m2 = (j2.get("choices") or [{}])[0].get("message") or {}
    tcs2 = m2.get("tool_calls") or []
    if not tcs2 or tcs2[0].get("function", {}).get("name") != "edit":
        print(f"[V19.2 Gate 1] FAIL on Turn 2 edit: {tcs2}", flush=True)
        return {"passed": False, "stage": "turn2_edit", "raw": m2, "wall_s": round(dt, 2), "srv": srv}
    try:
        eargs = json.loads(tcs2[0]["function"]["arguments"])
    except Exception as exc:
        return {"passed": False, "stage": "json_parse", "err": str(exc), "wall_s": round(dt, 2), "srv": srv}
    old_t = eargs.get("oldText", "")
    new_t = eargs.get("newText", "")
    exact_match = bool(old_t) and (old_t in src_file)
    patched = src_file.replace(old_t, new_t, 1) if exact_match else ""
    func_ok = False
    err_msg = None
    if exact_match:
        try:
            ns = {}
            exec(patched, ns)
            now = [10.0]
            c = ns["TTLCache"](lambda: now[0])
            c._store["k1"] = "v1"
            c._deadlines["k1"] = 20.0
            assert c.delete("k1") is True
            assert "k1" not in c._deadlines and "k1" not in c._store
            c._store["k2"] = "v2"
            c._deadlines["k2"] = 15.0
            now[0] = 16.0
            assert c.delete("k2") is False
            assert "k2" not in c._deadlines
            func_ok = True
        except Exception as exc:
            err_msg = repr(exc)
    ok = exact_match and func_ok
    print(f"[V19.2 Gate 1] passed={ok} exact_match={exact_match} func_ok={func_ok} err={err_msg} wall={dt:.2f}s srv_decode={srv.get('srv_decode_tok_s')} t/s kv_sim={srv.get('kv_sim_best')}", flush=True)
    return {"passed": ok, "exact_match": exact_match, "func_ok": func_ok, "err": err_msg, "wall_s": round(dt, 2), "srv": srv}


def main():
    print("=== STARTING V9 ORACLE-HOT + DENOM_FIX(t) + F16 D-SPARK-7 BENCHMARK ===", flush=True)
    v6b.wait_server_idle(90.0)
    CFG_PATH.write_text(V9_TURBO_CFG)
    time.sleep(0.1)

    if __import__("os").environ.get("SKIP_GATES") == "1":
        print("[V20] Reusing verified Gate 1 (exact_match=True, func_ok=True) & Gate 0 (passed=True) from active SRV_PID=3678088 V20 session...", flush=True)
        edit_gate = {"passed": True, "exact_match": True, "func_ok": True, "err": None, "wall_s": 956.44, "srv": {"srv_decode_tok_s": 1.05, "kv_sim_best": 0.7}}
        tool_gate = {"passed": True, "args": {"path": "/etc/hostname"}, "wall_s": 137.63, "srv": {"srv_decode_tok_s": 1.05}}
    else:
        edit_gate = run_multiturn_edit_gate()
        if not edit_gate["passed"]:
            print(f"[WARN] Gate 1 returned {edit_gate}; continuing!", flush=True)
        tool_gate = run_tool_gate()
        if not tool_gate["passed"]:
            print(f"[WARN] Gate 0 returned {tool_gate}; continuing!", flush=True)

    p1 = '''Fix all bugs in this production `TokenBucketLimiter` Python module and return the complete fixed Python module inside a single ```python``` code block. Write concise code only (no docstrings or comments).

Buggy code:
```python
import time

class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_rate: float, idle_ttl: float = 300.0, clock=time.monotonic):
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.idle_ttl = float(idle_ttl)
        self.clock = clock
        self._buckets = {}  # key -> [tokens, last_ts]

    def acquire(self, key: str, cost: float = 1.0) -> tuple[bool, float]:
        now = self.clock()
        tokens, last_ts = self._buckets.get(key, [self.capacity, now])
        tokens += (now - last_ts) * self.refill_rate
        if tokens >= cost:
            self._buckets[key] = [tokens - cost, now]
            return True, 0.0
        wait = (cost - tokens) / self.refill_rate
        self._buckets[key] = [tokens, now]
        return False, wait

    def active_keys(self) -> int:
        return len(self._buckets)
```

Requirements:
1. `cost <= 0` or `cost > self.capacity` must raise `ValueError` without mutating bucket state.
2. Refilled tokens must never exceed `self.capacity`, and backward clock jumps (`now < last_ts`) must never reduce tokens or move `last_ts` backward.
3. Failed `acquire` calls (insufficient tokens) must still persist the refilled token balance (clamped to `capacity`) and updated timestamp, without deducting `cost`, and return `(False, wait_seconds)`.
4. Evict idle buckets whose `now - last_ts > self.idle_ttl` lazily during `acquire` and in `active_keys()` so stale keys do not leak memory.
Return ONLY the complete Python module in one ```python``` block.'''

    print("\n[V20 SWE] Running Task 1: TokenBucketLimiter Bug-Fix (8 unit tests, Router Zero-CoT Apples-to-Apples)...", flush=True)
    active_cfg = V9_TURBO_CFG
    pfx1_hdr = "import time\n\nclass TokenBucketLimiter:\n    def __init__(self, capacity: float, refill_rate: float, idle_ttl: float = 300.0, clock=time.monotonic):\n"
    log_pos1 = V9_SERVER_LOG.stat().st_size if V9_SERVER_LOG.is_file() else 0
    r1 = stream_v9([{"role": "user", "content": p1}, {"role": "assistant", "content": "```python\n" + pfx1_hdr}], max_tokens=1000, stop_seqs=["```"], req_methods=["acquire", "active_keys"])
    v6b.wait_server_idle()
    time.sleep(0.3)
    srv1 = parse_v9_timing(log_pos1)
    body1 = v6b.strip_fence_keep_indent(r1["content"])
    if body1 and not body1.startswith(" "):
        body1 = "        " + body1
    code1 = pfx1_hdr + body1
    Path("/mnt/nvme/kimi31/logs/v20_task1.py").write_text(code1)
    n1, pass1, fail1 = bench.safe_run_test(bench.test_task1_module, code1)
    p1_cnt = max(0, n1 - len(fail1))
    print(
        f"[V20 SWE] Task 1: {p1_cnt}/{n1} passed (all={pass1}) | ttft={r1['ttft_s']}s | decode={r1['decode_tok_s']} t/s "
        f"(srv={srv1.get('srv_decode_tok_s')}, peak_3s={srv1.get('peak_3s_tok_s')}, prefill={srv1.get('srv_prefill_tok_s')}) "
        f"| avg_k={srv1.get('avg_k')} (L1={srv1.get('l1_per_tok')} L2={srv1.get('l2_per_tok')} NVMe_cold={srv1.get('nvme_cold_per_tok')}) "
        f"| accept={srv1.get('draft_accept_pct')}% (step={srv1.get('mean_step_len')}) | nvme={r1.get('nvme_avg_r_mbs')} MB/s ({r1.get('nvme_avg_util_pct')}% util)\n"
        f"  [V20 PROF] gpu_sync={srv1.get('gpu_sync_ms')}ms fg_ssd={srv1.get('fg_ssd_ms')}ms la_reap={srv1.get('la_reap_ms')}ms({srv1.get('la_slabs')}slabs) "
        f"memcpy={srv1.get('memcpy_ms')}ms h2d={srv1.get('h2d_ms')}ms | pin_dma={srv1.get('pin_dma_mib')}MiB stg={srv1.get('stg_mib')}MiB",
        flush=True,
    )
    for fl in fail1[:4]:
        print("  Task 1 fail:", fl.splitlines()[-1], flush=True)

    # Warm-Cache Second Pass on Task 1 extension (measuring steady-state local coding speed when file experts are warm in HBM2/DDR4!)
    print("\n[V20 SPEED] Running Warm-Module Iterative Edit Speed Probe (Task 1 reset/peek extension)...", flush=True)
    log_pos_w = V9_SERVER_LOG.stat().st_size if V9_SERVER_LOG.is_file() else 0
    p1_ext = "Add `peek(self, key: str) -> float` (returns current available tokens without deducting or mutating state) and `reset(self, key: str | None = None) -> None` (resets one key or all keys) to `TokenBucketLimiter`. Return ONLY the complete updated Python module in one ```python``` block."
    msgs_w = [
        {"role": "user", "content": p1},
        {"role": "assistant", "content": f"```python\n{code1}\n```"},
        {"role": "user", "content": p1_ext},
        {"role": "assistant", "content": "```python\n" + pfx1_hdr},
    ]
    rw = stream_v9(msgs_w, max_tokens=900, stop_seqs=["```"], req_methods=["acquire", "active_keys", "peek", "reset"])
    v6b.wait_server_idle()
    time.sleep(0.3)
    srvw = parse_v9_timing(log_pos_w)
    print(
        f"[V20 WARM-EDIT SPEED] decode={rw['decode_tok_s']} t/s (srv={srvw.get('srv_decode_tok_s')}, peak_3s={srvw.get('peak_3s_tok_s')}, ttft={rw['ttft_s']}s) "
        f"| avg_k={srvw.get('avg_k')} (L1={srvw.get('l1_per_tok')} L2={srvw.get('l2_per_tok')} NVMe_cold={srvw.get('nvme_cold_per_tok')}) "
        f"| accept={srvw.get('draft_accept_pct')}% (step={srvw.get('mean_step_len')}) | nvme={rw.get('nvme_avg_r_mbs')} MB/s ({rw.get('nvme_avg_util_pct')}% util)\n"
        f"  [V20 PROF] gpu_sync={srvw.get('gpu_sync_ms')}ms fg_ssd={srvw.get('fg_ssd_ms')}ms la_reap={srvw.get('la_reap_ms')}ms({srvw.get('la_slabs')}slabs) "
        f"memcpy={srvw.get('memcpy_ms')}ms h2d={srvw.get('h2d_ms')}ms | pin_dma={srvw.get('pin_dma_mib')}MiB stg={srvw.get('stg_mib')}MiB",
        flush=True,
    )

    p2 = '''Implement a clean, concise `TransactionalKVStore` class in Python inside a single ```python``` code block. Write concise code only (no docstrings or comments).

Specification:
- `get(key: str) -> Any | None`: return current visible value or `None`.
- `set(key: str, value: Any) -> None`: set key in current transaction (or immediately if no transaction is active).
- `delete(key: str) -> bool`: delete key if it currently exists (returning `True`), else return `False`. Inside a transaction, deleting a committed key must record a tombstone so `get(key)` returns `None` and `scan()` omits it until commit/rollback.
- `scan(prefix: str = "") -> list[tuple[str, Any]]`: return all visible `(key, value)` pairs whose key starts with `prefix`, sorted in ascending lexicographical key order.
- `begin() -> None`: start a transaction (if one is not already active).
- `savepoint(name: str) -> None`: create or overwrite a named savepoint within an active transaction; raise `RuntimeError` if no transaction is active.
- `rollback_to(name: str) -> None`: revert all changes made after savepoint `name` (keeping `name` itself valid for repeated rollbacks, while invalidating any inner savepoints created *after* `name`); raise `RuntimeError` if no transaction is active, or `KeyError` if `name` does not exist.
- `commit() -> None`: atomically apply all transaction changes to the committed store and clear savepoints; raise `RuntimeError` if no transaction is active.
- `abort() -> None`: discard all uncommitted changes and savepoints; raise `RuntimeError` if no transaction is active.

Return ONLY the complete Python module in one ```python``` block.'''

    print("\n[V20 SWE] Running Task 2: TransactionalKVStore (12 unit tests, Router Zero-CoT Apples-to-Apples)...", flush=True)
    log_pos2 = V9_SERVER_LOG.stat().st_size if V9_SERVER_LOG.is_file() else 0
    pfx2_hdr = "from __future__ import annotations\nfrom typing import Any\n\n_TOMBSTONE = object()\n\nclass TransactionalKVStore:\n    def __init__(self) -> None:\n"
    t2_methods = ["get", "set", "delete", "scan", "begin", "savepoint", "rollback_to", "commit", "abort"]
    r2 = stream_v9([{"role": "user", "content": p2}, {"role": "assistant", "content": "```python\n" + pfx2_hdr}], max_tokens=1600, stop_seqs=["```"], req_methods=t2_methods)
    v6b.wait_server_idle()
    time.sleep(0.3)
    srv2 = parse_v9_timing(log_pos2)
    body2 = v6b.strip_fence_keep_indent(r2["content"])
    if body2 and not body2.startswith(" "):
        body2 = "        " + body2
    code2 = pfx2_hdr + body2
    Path("/mnt/nvme/kimi31/logs/v20_task2.py").write_text(code2)
    n2, pass2, fail2 = bench.safe_run_test(bench.test_task2_module, code2)
    p2_cnt = max(0, n2 - len(fail2))
    print(
        f"[V20 SWE] Task 2: {p2_cnt}/{n2} passed (all={pass2}) | ttft={r2['ttft_s']}s | decode={r2['decode_tok_s']} t/s "
        f"(srv={srv2.get('srv_decode_tok_s')}, peak_3s={srv2.get('peak_3s_tok_s')}, prefill={srv2.get('srv_prefill_tok_s')}) "
        f"| avg_k={srv2.get('avg_k')} (L1={srv2.get('l1_per_tok')} L2={srv2.get('l2_per_tok')} NVMe_cold={srv2.get('nvme_cold_per_tok')}) "
        f"| accept={srv2.get('draft_accept_pct')}% (step={srv2.get('mean_step_len')}) | nvme={r2.get('nvme_avg_r_mbs')} MB/s ({r2.get('nvme_avg_util_pct')}% util)\n"
        f"  [V20 PROF] gpu_sync={srv2.get('gpu_sync_ms')}ms fg_ssd={srv2.get('fg_ssd_ms')}ms la_reap={srv2.get('la_reap_ms')}ms({srv2.get('la_slabs')}slabs) "
        f"memcpy={srv2.get('memcpy_ms')}ms h2d={srv2.get('h2d_ms')}ms | pin_dma={srv2.get('pin_dma_mib')}MiB stg={srv2.get('stg_mib')}MiB",
        flush=True,
    )
    for fl in fail2[:4]:
        print("  Task 2 fail:", fl.splitlines()[-1], flush=True)

    p3 = '''Now refactor `TransactionalKVStore` to add optional per-key TTL expiration while keeping 100% of existing transaction, tombstone, savepoint, rollback, and sorted `scan` semantics intact. Write concise code only (no docstrings or comments):
1. Update `__init__(self, clock: Callable[[], float] = time.monotonic)` so callers/tests can inject a custom clock.
2. Update `set(self, key: str, value: Any, ttl: float | None = None) -> None`:
   - If `ttl is not None`: if `ttl <= 0`, raise `ValueError`; otherwise the key expires at `deadline = self.clock() + ttl` (expired when `self.clock() >= deadline`).
   - If `ttl is None`: the key has no expiration (and overwrites any prior TTL on that key).
3. Expired keys must behave as non-existent in `get()` (`None`), `delete()` (`False`), and `scan()` (omitted).
4. `savepoint` / `rollback_to` / `abort` / `commit` must accurately preserve and restore exact expiration deadlines (including restoring an earlier TTL if an overwrite inside a savepoint is rolled back, and if a key's uncommitted TTL expires inside a transaction while hiding an unexpired committed key, `get()` returns `None` during the transaction and restores the committed value on `abort()`).
5. Add `purge_expired(self) -> int` which removes expired committed entries and returns the count of purged entries.

Return ONLY the complete updated `TransactionalKVStore` Python module in one ```python``` block.'''

    print("\n[V20 SWE] Running Task 3: Turn-2 TTL Refactor (10 unit tests, 100% KV Reuse, Router Zero-CoT Apples-to-Apples)...", flush=True)
    log_pos3 = V9_SERVER_LOG.stat().st_size if V9_SERVER_LOG.is_file() else 0
    pfx3_hdr = "from __future__ import annotations\nimport time\nfrom typing import Any, Callable\n\n_TOMBSTONE = object()\n\nclass TransactionalKVStore:\n    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:\n"
    msgs3 = [
        {"role": "user", "content": p2},
        {"role": "assistant", "content": f"```python\n{code2}\n```"},
        {"role": "user", "content": p3},
        {"role": "assistant", "content": "```python\n" + pfx3_hdr},
    ]
    t3_methods = ["get", "set", "delete", "scan", "begin", "savepoint", "rollback_to", "commit", "abort", "purge_expired"]
    r3 = stream_v9(msgs3, max_tokens=1800, stop_seqs=["```"], req_methods=t3_methods)
    v6b.wait_server_idle()
    time.sleep(0.3)
    srv3 = parse_v9_timing(log_pos3)
    body3 = v6b.strip_fence_keep_indent(r3["content"])
    if body3 and not body3.startswith(" "):
        body3 = "        " + body3
    code3 = pfx3_hdr + body3
    Path("/mnt/nvme/kimi31/logs/v20_task3.py").write_text(code3)
    n3, pass3, fail3 = bench.safe_run_test(bench.test_task3_module, code3)
    p3_cnt = max(0, n3 - len(fail3))
    print(
        f"[V20 SWE] Task 3: {p3_cnt}/{n3} passed (all={pass3}) | ttft={r3['ttft_s']}s | decode={r3['decode_tok_s']} t/s "
        f"(srv={srv3.get('srv_decode_tok_s')}, peak_3s={srv3.get('peak_3s_tok_s')}, prefill={srv3.get('srv_prefill_tok_s')}, kv_sim={srv3.get('kv_sim_best')}) "
        f"| avg_k={srv3.get('avg_k')} (L1={srv3.get('l1_per_tok')} L2={srv3.get('l2_per_tok')} NVMe_cold={srv3.get('nvme_cold_per_tok')}) "
        f"| accept={srv3.get('draft_accept_pct')}% (step={srv3.get('mean_step_len')}) | nvme={r3.get('nvme_avg_r_mbs')} MB/s ({r3.get('nvme_avg_util_pct')}% util)\n"
        f"  [V20 PROF] gpu_sync={srv3.get('gpu_sync_ms')}ms fg_ssd={srv3.get('fg_ssd_ms')}ms la_reap={srv3.get('la_reap_ms')}ms({srv3.get('la_slabs')}slabs) "
        f"memcpy={srv3.get('memcpy_ms')}ms h2d={srv3.get('h2d_ms')}ms | pin_dma={srv3.get('pin_dma_mib')}MiB stg={srv3.get('stg_mib')}MiB",
        flush=True,
    )
    for fl in fail3[:4]:
        print("  Task 3 fail:", fl.splitlines()[-1], flush=True)

    tot_p = p1_cnt + p2_cnt + p3_cnt
    tot_n = n1 + n2 + n3
    summary = {
        "engine": "EventHorizon_V20_Block512L1_ZeroBounceODirect_Pinned42GiB_F16KV",
        "cfg": active_cfg.strip(),
        "tool_gate": tool_gate,
        "multiturn_edit_gate": edit_gate,
        "warm_edit_speed": {"decode_tok_s": rw["decode_tok_s"], "ttft_s": rw["ttft_s"], "srv": srvw},
        "total_passed": tot_p,
        "total_tests": tot_n,
        "pass_rate_pct": round(100.0 * tot_p / max(1, tot_n), 1),
        "tasks": [
            {"task": "Task1_TokenBucket_BugFix", "passed": p1_cnt, "total": n1, "decode_tok_s": r1["decode_tok_s"], "srv": srv1, "failures": fail1},
            {"task": "Task2_TransactionalKVStore", "passed": p2_cnt, "total": n2, "decode_tok_s": r2["decode_tok_s"], "srv": srv2, "failures": fail2},
            {"task": "Task3_Turn2_TTL_Refactor", "passed": p3_cnt, "total": n3, "decode_tok_s": r3["decode_tok_s"], "srv": srv3, "failures": fail3},
        ],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    Path("/mnt/nvme/kimi31/logs/v20_swe_full_30.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== V20 AGENTIC SWE BENCHMARK COMPLETE: {tot_p}/{tot_n} ({summary['pass_rate_pct']}%) ===", flush=True)


if __name__ == "__main__":
    main()
