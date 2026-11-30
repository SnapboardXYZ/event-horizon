#!/usr/bin/env python3
"""Event Horizon V21 Benchmark Suite for 4-Bit DeepSeek-V4.1-Flash-1017 (UD-Q4_K_XL).

Measures:
  1. Uncut Lossless 4-Bit Mode (2304n = 9 slabs, top_6 experts, D-Spark CUDA2 + ngram-mod)
  2. Tiered / Cache-Resident 4-Bit Turbo Modes (live-switched via /dev/shm/kimi_mxfp4.cfg)
  3. Zero-CoT 30-Assertion Executed Python SWE Suite (Tasks 1-3: 8 + 12 + 10 unit tests)
"""
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, "/mnt/nvme/kimi31/bin")
import run_v5_swe_bench as swe

PORT = int(os.environ.get("DSV41_PORT", "8043"))
API_URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
SERVER_LOG = Path("/mnt/nvme/dsv41-mxfp4/logs/dsv41_server.log")
CFG_PATH = Path("/dev/shm/kimi_mxfp4.cfg")
OUT_JSON = Path("/mnt/nvme/dsv41-mxfp4/logs/dsv41_v21_bench.json")


def set_cfg(line: str):
    tmp = Path(f"/dev/shm/.kimi_mxfp4.cfg.{os.getpid()}.tmp")
    tmp.write_text(line.strip() + "\n")
    tmp.replace(CFG_PATH)
    time.sleep(0.15)


def wait_ready(timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if r.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("llama-server did not become healthy within timeout")


def parse_server_log(start_off: int) -> dict:
    if not SERVER_LOG.is_file():
        return {}
    with SERVER_LOG.open("rb") as f:
        f.seek(max(0, start_off))
        chunk = f.read().decode("utf-8", errors="replace")
    info = {}
    peak_tg3s = 0.0
    for ln in chunk.splitlines():
        m3 = re.search(r"tg_3s\s*=\s*([0-9.]+)\s*t/s", ln)
        if m3:
            peak_tg3s = max(peak_tg3s, float(m3.group(1)))
        mp = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*\(\s*[0-9.]+\s*ms per token,\s*([0-9.]+)\s*tokens per second\)", ln)
        if mp:
            info["srv_prefill_tok_s"] = float(mp.group(3))
            info["srv_prefill_tokens"] = int(mp.group(2))
        me = re.search(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*tokens.*\(\s*[0-9.]+\s*ms per token,\s*([0-9.]+)\s*tokens per second\)", ln)
        if me:
            info["srv_decode_tok_s"] = float(me.group(3))
            info["srv_decode_tokens"] = int(me.group(2))
        md = re.search(r"draft acceptance\s*=\s*([0-9.]+)\s*\(\s*(\d+)\s*accepted\s*/\s*(\d+)\s*generated\),\s*mean len\s*=\s*([0-9.]+)", ln)
        if md:
            info["draft_accept_pct"] = round(float(md.group(1)) * 100.0, 1)
            info["mean_step_len"] = float(md.group(4))
        mprof = re.search(
            r"\[eh-v21-prof\] per_\d+L_step: gpu_sync=([0-9.]+)ms fg_ssd=([0-9.]+)ms la_reap=([0-9.]+)ms\((\d+)slabs\) memcpy=([0-9.]+)ms h2d=([0-9.]+)ms \| pin_dma=([0-9.]+)MiB stg=([0-9.]+)MiB \| avg_k=([0-9.]+) \(L1=([0-9.]+) L2=([0-9.]+) NVMe=([0-9.]+)/tok\)",
            ln,
        )
        if mprof:
            info["gpu_sync_ms"] = float(mprof.group(1))
            info["fg_ssd_ms"] = float(mprof.group(2))
            info["memcpy_ms"] = float(mprof.group(5))
            info["h2d_ms"] = float(mprof.group(6))
            info["pin_dma_mib"] = float(mprof.group(7))
            info["stg_mib"] = float(mprof.group(8))
            info["avg_k"] = float(mprof.group(9))
            info["l1_per_tok"] = float(mprof.group(10))
            info["l2_per_tok"] = float(mprof.group(11))
            info["nvme_per_tok"] = float(mprof.group(12))
    if peak_tg3s > 0:
        info["peak_3s_tok_s"] = peak_tg3s
    return info


def stream_dsv41(messages, max_tokens=1600, thinking=False, stop_seqs=None):
    log_off = SERVER_LOG.stat().st_size if SERVER_LOG.is_file() else 0
    payload = {
        "model": "deepseek-v4.1-flash-1017-eh",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if stop_seqs:
        payload["stop"] = stop_seqs
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    n_ev = 0
    c_parts, r_parts = [], []
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            ds = line[6:].strip()
            if ds == "[DONE]":
                break
            evt = json.loads(ds)
            if evt.get("usage"):
                usage = evt["usage"]
            ch = evt.get("choices") or []
            if not ch:
                continue
            delta = ch[0].get("delta") or {}
            rc = delta.get("reasoning_content")
            cc = delta.get("content")
            if rc or cc:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                n_ev += 1
                if rc:
                    r_parts.append(rc)
                if cc:
                    c_parts.append(cc)
                if n_ev % 80 == 0:
                    pv = "".join((c_parts or r_parts)[-15:]).replace("\n", "\\n")
                    print(f"  [DSV41 ev={n_ev} t={now - t_first:.1f}s ({n_ev / max(1e-3, now - t_first):.2f} ev/s)]: ...{pv[-80:]}", flush=True)
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    dec_s = max(1e-6, t_end - t_first)
    comp_toks = usage.get("completion_tokens") or max(1, n_ev)
    time.sleep(0.1)
    srv = parse_server_log(log_off)
    out = {
        "content": "".join(c_parts),
        "reasoning": "".join(r_parts),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": comp_toks,
        "ttft_s": round(t_first - t0, 2),
        "decode_s": round(dec_s, 2),
        "decode_tok_s": round(comp_toks / dec_s, 2),
    }
    out.update(srv)
    return out


def run_swe_suite(tag: str, cfg_line: str) -> dict:
    set_cfg(cfg_line)
    print(f"\n=== RUNNING {tag} ({cfg_line}) ===", flush=True)

    p1 = '''Fix all bugs in this production `TokenBucketLimiter` Python module and return the complete fixed Python module inside a single ```python``` code block.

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

    p2 = '''Implement a clean, production-grade `TransactionalKVStore` class in Python inside a single ```python``` code block.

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

    p3 = '''Now refactor `TransactionalKVStore` to add optional per-key TTL expiration while keeping 100% of existing transaction, tombstone, savepoint, rollback, and sorted `scan` semantics intact:
1. Update `__init__(self, clock: Callable[[], float] = time.monotonic)` so callers/tests can inject a custom clock.
2. Update `set(self, key: str, value: Any, ttl: float | None = None) -> None`:
   - If `ttl is not None`: if `ttl <= 0`, raise `ValueError`; otherwise the key expires at `deadline = self.clock() + ttl` (expired when `self.clock() >= deadline`).
   - If `ttl is None`: the key has no expiration (and overwrites any prior TTL on that key).
3. Expired keys must behave as non-existent in `get()` (`None`), `delete()` (`False`), and `scan()` (omitted).
4. `savepoint` / `rollback_to` / `abort` / `commit` must accurately preserve and restore exact expiration deadlines (including restoring an earlier TTL if an overwrite inside a savepoint is rolled back, and if a key's uncommitted TTL expires inside a transaction while hiding an unexpired committed key, `get()` returns `None` during the transaction and restores `100` on `abort()`).
5. Add `purge_expired(self) -> int` which removes expired committed entries and returns the count of purged entries.

Return the complete updated `TransactionalKVStore` Python module in one ```python``` block.'''

    tasks = []
    r1 = stream_dsv41([{"role": "user", "content": p1}], max_tokens=1200, thinking=False)
    c1 = swe.extract_python(r1["content"])
    n1, ok1, f1 = swe.safe_run_test(swe.test_task1_module, c1)
    p1_ok = max(0, n1 - len(f1))
    print(f"[{tag}] Task 1: {p1_ok}/{n1} | ttft={r1['ttft_s']}s | decode={r1['decode_tok_s']} t/s (srv={r1.get('srv_decode_tok_s')}, peak_3s={r1.get('peak_3s_tok_s')}, prefill={r1.get('srv_prefill_tok_s')}) | accept={r1.get('draft_accept_pct')}% (step={r1.get('mean_step_len')}) | L1={r1.get('l1_per_tok')} L2={r1.get('l2_per_tok')} NVMe={r1.get('nvme_per_tok')}", flush=True)
    if f1:
        print("  Task 1 fail:", f1[:2], flush=True)
    tasks.append({"task": "Task1", "passed": p1_ok, "total": n1, **{k: v for k, v in r1.items() if k not in ("content", "reasoning")}})

    msgs2 = [{"role": "user", "content": p2}]
    r2 = stream_dsv41(msgs2, max_tokens=2200, thinking=False)
    c2 = swe.extract_python(r2["content"])
    n2, ok2, f2 = swe.safe_run_test(swe.test_task2_module, c2)
    p2_ok = max(0, n2 - len(f2))
    print(f"[{tag}] Task 2: {p2_ok}/{n2} | ttft={r2['ttft_s']}s | decode={r2['decode_tok_s']} t/s (srv={r2.get('srv_decode_tok_s')}, peak_3s={r2.get('peak_3s_tok_s')}, prefill={r2.get('srv_prefill_tok_s')}) | accept={r2.get('draft_accept_pct')}% (step={r2.get('mean_step_len')}) | L1={r2.get('l1_per_tok')} L2={r2.get('l2_per_tok')} NVMe={r2.get('nvme_per_tok')}", flush=True)
    if f2:
        print("  Task 2 fail:", f2[:2], flush=True)
    tasks.append({"task": "Task2", "passed": p2_ok, "total": n2, **{k: v for k, v in r2.items() if k not in ("content", "reasoning")}})

    msgs3 = msgs2 + [{"role": "assistant", "content": r2["content"]}, {"role": "user", "content": p3}]
    r3 = stream_dsv41(msgs3, max_tokens=2600, thinking=False)
    c3 = swe.extract_python(r3["content"])
    n3, ok3, f3 = swe.safe_run_test(swe.test_task3_module, c3)
    p3_ok = max(0, n3 - len(f3))
    print(f"[{tag}] Task 3: {p3_ok}/{n3} | ttft={r3['ttft_s']}s | decode={r3['decode_tok_s']} t/s (srv={r3.get('srv_decode_tok_s')}, peak_3s={r3.get('peak_3s_tok_s')}, prefill={r3.get('srv_prefill_tok_s')}) | accept={r3.get('draft_accept_pct')}% (step={r3.get('mean_step_len')}) | L1={r3.get('l1_per_tok')} L2={r3.get('l2_per_tok')} NVMe={r3.get('nvme_per_tok')}", flush=True)
    if f3:
        print("  Task 3 fail:", f3[:2], flush=True)
    tasks.append({"task": "Task3", "passed": p3_ok, "total": n3, **{k: v for k, v in r3.items() if k not in ("content", "reasoning")}})

    tot_p = p1_ok + p2_ok + p3_ok
    tot_n = n1 + n2 + n3
    mean_tps = round(sum(t["decode_tok_s"] for t in tasks) / len(tasks), 2)
    max_pk = max((t.get("peak_3s_tok_s", 0.0) for t in tasks), default=0.0)
    print(f"=== {tag} SUMMARY: {tot_p}/{tot_n} ({100.0*tot_p/max(1,tot_n):.1f}%) | mean_decode={mean_tps} tok/s | max_3s_peak={max_pk} tok/s ===", flush=True)
    return {"tag": tag, "cfg": cfg_line, "passed": tot_p, "total": tot_n, "mean_decode_tok_s": mean_tps, "max_3s_peak_tok_s": max_pk, "tasks": tasks}


def main():
    wait_ready()
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = []
    if mode in ("uncut", "all"):
        results.append(run_swe_suite("DSV41_UNCUT_2304N", "6,6,6,6 2304,2304,2304,2304 1.0 0,0 0,0 0"))
    if mode in ("tiered", "all"):
        results.append(run_swe_suite("DSV41_ZERO_NVME_TAIL", "6,6,6,6 2304,2304,2304,2304 -0.95 1,2 0.80,0.14 1"))
    if mode in ("turbo", "all"):
        results.append(run_swe_suite("DSV41_HBM2_TURBO", "6,6,6,6 2304,2304,2304,2304 -0.95 1,1 0.72,0.18 2"))
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
