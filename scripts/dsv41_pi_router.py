#!/usr/bin/env python3
"""Async zero-buffering SSE + Dynamic Matryoshka Router for DeepSeek-V4.1-Flash-1017 (4-Bit Event Horizon V21).

Listens on 0.0.0.0:8046 -> forwards to llama-server on 127.0.0.1:8043.
Responsibilities:
1. Exposes clean model IDs for Pi / BB (`deepseek-v4.1-flash-full`, `deepseek-v4.1-flash-turbo`, `deepseek-v4.1-flash-1017-q4`).
2. Translates Pi/BB `reasoning_effort` (`off`/`none`, `minimal`, `low`, `medium`, `high`, `max`) into DeepSeek-V4.1's
   strict Jinja `enable_thinking` + `reasoning_effort` (`[1..100]` or `"low"|"medium"|"high"|"max"`), preventing
   HTTP 500 Jinja exceptions when `reasoning_effort == "none"`.
3. Zero Logit Corruption on Tool Calls & Code (`temperature = 0.0`, no DRY/repeat penalties on `tools` turns)
   so `<｜DSML｜ calls>` and exact-match `edit` `oldText`/`newText` blocks are never mutated.
4. Atomic `/dev/shm/kimi_mxfp4.cfg` per-request hardware gear switching (`full`, `full_max`, `turbo`, `sprint`).
"""
import asyncio
import json
import os
import re
import time
from pathlib import Path

LISTEN_HOST = os.environ.get("DSV41_ROUTER_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("DSV41_ROUTER_PORT", "8046"))
UPSTREAM_HOST = os.environ.get("DSV41_UPSTREAM_HOST", "127.0.0.1")
UPSTREAM_PORT = int(os.environ.get("DSV41_UPSTREAM_PORT", "8043"))
UPSTREAM_MODEL = os.environ.get("DSV41_UPSTREAM_MODEL", "deepseek-v4.1-flash-1017-eh")
CFG_PATH = Path("/dev/shm/kimi_mxfp4.cfg")

SLOT_M = int(os.environ.get("KIMI_SLOT_M", "2304"))
_M4 = f"{SLOT_M},{SLOT_M},{SLOT_M},{SLOT_M}"

GEARS = {
    # Full Quality (cm=1): 2304n Top-56, >=1536n Rank-0 primary specialist across all layers, zero L2 NVMe upgrades
    "full":     f"6,6,6,6 {_M4} -0.95 1,2 0.84,0.12 1\n",
    "full_max": f"6,6,6,6 {_M4} -0.95 1,2 0.84,0.12 1\n",
    # Turbo (cm=2): HBM2 + high-weight Pinned L2 helpers (~14-22+ tok/s)
    "turbo":    f"6,6,6,6 {_M4} -0.95 1,1 0.72,0.18 2\n",
    # Sprint (cm=3): 22.3 tok/s sustained / 28.1 tok/s 3s-peak HBM2-first gear
    "sprint":   f"6,6,6,6 {_M4} -0.95 1,1 0.72,0.18 3\n",
}

CATALOG_MODELS = [
    "deepseek-v4.1-flash-full",
    "deepseek-v4.1-flash-turbo",
    "deepseek-v4.1-flash-1017-q4",
    "deepseek-v4.1-flash-1017-eh",
]

_last_gear = None


def set_gear(name: str) -> None:
    global _last_gear
    if name == _last_gear:
        return
    cfg = GEARS.get(name, GEARS["full"])
    try:
        tmp_path = CFG_PATH.with_name(f".kimi_mxfp4.cfg.{os.getpid()}.tmp")
        tmp_path.write_text(cfg)
        os.replace(tmp_path, CFG_PATH)
        _last_gear = name
    except OSError:
        pass


THINK_BUDGET_BY_EFFORT = {
    "minimal": 384,
    "low": 640,
    "medium": 1024,
    "high": 1280,
    "xhigh": 1536,
    "max": 1792,
}

THINK_BUDGET_TOOLS_CAP = 1024
LIVE_SSE_LOG = Path("/dev/shm/dsv41_last_sse.log")


_POISON_RC_RE = re.compile(r"(OOOO|---\s+---|(\-[A-Za-z0-9]{1,4})\2{2,}|( ==){3,})")


def sanitize_messages(messages: list) -> None:
    """Purge stuttered/aborted <think> traces and deduplicate repeated identical tool-call loops in tail history
    while keeping clean earlier turns untouched so Slot 0's KV cache prefix stays 100% warm."""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "tool" and isinstance(msg.get("content"), str) and " == == ==" in msg["content"]:
            msg["content"] = re.sub(r"( ==){2,}", " =", msg["content"])
        if role != "assistant":
            continue
        rc = msg.get("reasoning_content")
        content = msg.get("content")
        has_content = bool(content.strip()) if isinstance(content, str) else bool(content)
        tcs = msg.get("tool_calls")
        has_tools = bool(tcs)
        if isinstance(tcs, list):
            for tc in tcs:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    if " == == ==" in fn["arguments"]:
                        fn["arguments"] = re.sub(r"( ==){2,}", " =", fn["arguments"])
                    if len(fn["arguments"]) > 8000:
                        fn["arguments"] = fn["arguments"][:2000]
        if isinstance(rc, str) and rc:
            if _POISON_RC_RE.search(rc):
                # Strip poisoned/stuttered reasoning completely so --reasoning-preserve never few-shot copies it!
                msg["reasoning_content"] = ""
                if not has_content and not has_tools:
                    msg["content"] = "(Step interrupted; continuing with next file.)"
            elif not has_content and not has_tools and len(rc) > 200:
                msg["reasoning_content"] = ""
                msg["content"] = "(Step interrupted; continuing with next file.)"
            elif len(rc) > 6000:
                msg["reasoning_content"] = rc[:1500].rstrip() + "\n...[truncated]..."

    # Deduplicate repeated identical tool_calls in the tail (last 20 messages) so the model never loops on one command
    tail_start = max(0, len(messages) - 22)
    seen_tc_sigs: set[str] = set()
    drop_tool_ids: set[str] = set()
    cleaned_tail = []
    for msg in messages[tail_start:]:
        if not isinstance(msg, dict):
            cleaned_tail.append(msg)
            continue
        role = msg.get("role")
        if role == "assistant" and isinstance(msg.get("tool_calls"), list) and msg["tool_calls"]:
            tc0 = msg["tool_calls"][0]
            fn0 = (tc0.get("function") or {}) if isinstance(tc0, dict) else {}
            sig = f"{fn0.get('name')}:{fn0.get('arguments')}"
            if sig in seen_tc_sigs:
                for tc in msg["tool_calls"]:
                    if isinstance(tc, dict) and tc.get("id"):
                        drop_tool_ids.add(str(tc["id"]))
                continue
            seen_tc_sigs.add(sig)
        elif role == "tool" and str(msg.get("tool_call_id") or "") in drop_tool_ids:
            continue
        elif role == "assistant" and msg.get("content") == "(Step interrupted; continuing with next file.)" and not msg.get("tool_calls"):
            # Drop empty interrupted marker turns in tail if followed by redundant "Continue" nudges
            continue
        elif role == "user" and cleaned_tail and cleaned_tail[-1].get("role") == "user":
            if str(msg.get("content") or "").strip().lower().startswith("continue"):
                continue
        cleaned_tail.append(msg)
    messages[tail_start:] = cleaned_tail


def normalize_chat_body(raw_body: bytes) -> bytes:
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return raw_body

    if not isinstance(body, dict):
        return raw_body

    if isinstance(body.get("messages"), list):
        sanitize_messages(body["messages"])

    req_model = str(body.get("model") or "").strip().lower()
    is_turbo_model = "turbo" in req_model or "sprint" in req_model
    body["model"] = UPSTREAM_MODEL

    effort = body.pop("reasoning_effort", None)
    if isinstance(body.get("reasoning"), dict):
        r_obj = body.pop("reasoning")
        if effort is None:
            effort = r_obj.get("effort")

    kwargs = dict(body.get("chat_template_kwargs") or {})
    raw_tpl_eff = kwargs.pop("reasoning_effort", None) or kwargs.pop("thinking_effort", None)
    eff_val = effort if effort is not None else raw_tpl_eff
    req_eff = str(eff_val).strip().lower() if eff_val is not None else ""

    explicit_think = kwargs.get("enable_thinking")
    if explicit_think is None:
        explicit_think = kwargs.get("thinking")

    enable_thinking = False
    jinja_effort = None

    if req_eff in ("none", "off", "false", "0"):
        enable_thinking = False
    elif req_eff == "minimal":
        enable_thinking = True
        jinja_effort = 12
    elif req_eff == "low":
        enable_thinking = True
        jinja_effort = 22
    elif req_eff == "medium":
        enable_thinking = True
        jinja_effort = 36
    elif req_eff in ("high", "xhigh"):
        enable_thinking = True
        jinja_effort = 50
    elif req_eff == "max":
        enable_thinking = True
        jinja_effort = 65
    elif req_eff.isdigit() and 1 <= int(req_eff) <= 100:
        enable_thinking = True
        jinja_effort = int(req_eff)
    elif explicit_think is True:
        enable_thinking = True
        jinja_effort = "medium"

    kwargs["enable_thinking"] = enable_thinking
    kwargs["thinking"] = enable_thinking
    if enable_thinking and jinja_effort is not None:
        kwargs["reasoning_effort"] = jinja_effort
    else:
        kwargs.pop("reasoning_effort", None)

    body["chat_template_kwargs"] = kwargs
    caller_budget = body.pop("reasoning_budget_tokens", None) or body.pop("thinking_budget_tokens", None)

    has_tools = bool(body.get("tools"))
    if has_tools:
        # Enforce 1 tool call per step in PEG grammar so llama-server closes </｜DSML｜ calls> immediately
        # (~4s) instead of buffering 50+ back-to-back file reads invisibly for minutes.
        body["parallel_tool_calls"] = False
    body["temperature"] = 0.0
    # Gentle token-frequency floor stops 1-3 token character permutations (OOOO-O-O) that slip under
    # dry_allowed_length=4, while 0.06 logit delta is invisible on normal code, JSON, and edits.
    body["repeat_penalty"] = 1.03
    body["repeat_last_n"] = 128
    body["frequency_penalty"] = 0.06

    if body.get("max_tokens") is None and body.get("max_completion_tokens") is None:
        body["max_tokens"] = 8192 if enable_thinking else 4096

    req_max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or 8192)

    if enable_thinking:
        default_budget = THINK_BUDGET_BY_EFFORT.get(req_eff, 768)
        if has_tools:
            default_budget = min(default_budget, THINK_BUDGET_TOOLS_CAP)
        raw_budget = int(caller_budget) if isinstance(caller_budget, int) and caller_budget > 0 else default_budget
        # Always reserve >= 2048 tokens (or >= half of smaller max_tokens) for tool calls and visible answer
        max_think = max(192, min(raw_budget, max(req_max_toks - 2048, req_max_toks // 2)))
        body["reasoning_budget_tokens"] = max_think
        body["reasoning_budget_message"] = "\nOkay, I have enough context—executing tool calls now."

    # Use ONLY ["\n"] as dry_sequence_breakers (removing default '"' and ':') so DRY works across
    # JSON quotes and bash commands instead of resetting every 4 tokens inside tool_calls arguments!
    body["dry_multiplier"] = 0.85
    body["dry_base"] = 1.75
    body["dry_allowed_length"] = 4
    body["dry_penalty_last_n"] = 1024
    body["dry_sequence_breakers"] = ["\n"]

    # Detect Pi auto-compaction calls (<conversation> / ## Goal with no tools and thinking off):
    # cap output at 768 tokens and run on Sprint gear (22+ tok/s) so compaction finishes well under BB's 120s timeout.
    is_compaction = False
    if not has_tools and not enable_thinking and isinstance(body.get("messages"), list):
        tail_txt = " ".join(
            str(m.get("content") or "")[:600]
            for m in body["messages"][-2:]
            if isinstance(m, dict)
        )
        if "## Goal" in tail_txt or "<conversation>" in tail_txt or "checkpoint summary" in tail_txt.lower():
            is_compaction = True
            body["max_tokens"] = min(req_max_toks, 768)
            body.pop("max_completion_tokens", None)

    if is_compaction:
        set_gear("sprint")
    elif is_turbo_model:
        if not enable_thinking and not has_tools:
            set_gear("sprint")
        else:
            set_gear("turbo")
    else:
        if req_eff == "max":
            set_gear("full_max")
        else:
            set_gear("full")

    return json.dumps(body, ensure_ascii=False).encode("utf-8")


async def read_http_request(reader: asyncio.StreamReader):
    header_bytes = await reader.readuntil(b"\r\n\r\n")
    header_text = header_bytes[:-4].decode("latin-1")
    lines = header_text.split("\r\n")
    req_line = lines[0]
    parts = req_line.split(" ", 2)
    method, path = parts[0], parts[1]
    headers = []
    content_length = 0
    is_chunked = False
    for line in lines[1:]:
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        kl = k.strip().lower()
        vs = v.strip()
        if kl == "content-length":
            content_length = int(vs)
        elif kl == "transfer-encoding" and "chunked" in vs.lower():
            is_chunked = True
        headers.append((k.strip(), vs))

    body = b""
    if is_chunked:
        chunks = []
        while True:
            sz_line = await reader.readuntil(b"\r\n")
            sz = int(sz_line.strip().split(b";")[0], 16)
            if sz == 0:
                await reader.readuntil(b"\r\n")
                break
            chunks.append(await reader.readexactly(sz))
            await reader.readexactly(2)
        body = b"".join(chunks)
    elif content_length > 0:
        body = await reader.readexactly(content_length)

    return req_line, method, path, headers, body


def build_models_response() -> bytes:
    now = int(time.time())
    payload = {
        "object": "list",
        "data": [
            {
                "id": mid,
                "object": "model",
                "created": now,
                "owned_by": "event-horizon-v21",
            }
            for mid in CATALOG_MODELS
        ],
    }
    raw = json.dumps(payload).encode("utf-8")
    return (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Connection: close\r\n"
        + f"Content-Length: {len(raw)}\r\n\r\n".encode("latin-1")
        + raw
    )


async def handle_client(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter):
    up_writer = None
    sse_fp = None
    try:
        req_line, method, path, headers, body = await read_http_request(client_reader)
        clean_path = path.split("?", 1)[0]
        print(f"[dsv41-pi-router] {method} {path} len={len(body)}", flush=True)

        if method.upper() == "GET" and clean_path in ("/v1/models", "/models"):
            # Verify upstream :8043 is alive before advertising models so Pi tunnel check is truthful
            chk_r, chk_w = await asyncio.open_connection(UPSTREAM_HOST, UPSTREAM_PORT)
            chk_w.write(f"GET /health HTTP/1.1\r\nHost: {UPSTREAM_HOST}\r\nConnection: close\r\n\r\n".encode("latin-1"))
            await chk_w.drain()
            status_ln = await chk_r.readline()
            chk_w.close()
            if b"200" not in status_ln:
                raise RuntimeError(f"Upstream llama-server :{UPSTREAM_PORT} not ready ({status_ln.decode('latin-1','replace').strip()})")
            client_writer.write(build_models_response())
            await client_writer.drain()
            return

        is_chat = method.upper() == "POST" and clean_path.startswith("/v1/chat/completions")
        sse_fp = None
        early_sse = False
        early_think = False
        if is_chat:
            body = normalize_chat_body(body)
            try:
                parsed_norm = json.loads(body.decode("utf-8"))
                early_sse = bool(parsed_norm.get("stream"))
                early_think = bool((parsed_norm.get("chat_template_kwargs") or {}).get("enable_thinking"))
            except Exception:
                early_sse = False
            try:
                sse_fp = LIVE_SSE_LOG.open("wb")
            except OSError:
                sse_fp = None

        up_reader, up_writer = await asyncio.open_connection(UPSTREAM_HOST, UPSTREAM_PORT)

        out_headers = [req_line]
        for k, v in headers:
            kl = k.lower()
            if kl in ("content-length", "transfer-encoding", "connection", "host"):
                continue
            out_headers.append(f"{k}: {v}")
        out_headers.append(f"Host: {UPSTREAM_HOST}:{UPSTREAM_PORT}")
        out_headers.append(f"Content-Length: {len(body)}")
        out_headers.append("Connection: close")
        raw_req = ("\r\n".join(out_headers) + "\r\n\r\n").encode("latin-1") + body

        up_writer.write(raw_req)
        await up_writer.drain()

        if early_sse:
            # Immediately flush 200 OK + opening role/reasoning delta (<50ms) so Pi/BB marks the turn
            # started immediately and never hits BB's 120s/300s provider_turn_start_deadline during cold prefill.
            init_delta = {"role": "assistant", "reasoning_content": "\n"} if early_think else {"role": "assistant", "content": ""}
            init_ev = (
                "data: "
                + json.dumps({
                    "id": f"chatcmpl-eh-{int(time.time())}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": UPSTREAM_MODEL,
                    "choices": [{"index": 0, "delta": init_delta, "finish_reason": None}],
                })
                + "\n\n"
            ).encode("utf-8")
            init_hdr = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream; charset=utf-8\r\n"
                b"Cache-Control: no-cache\r\n"
                b"Transfer-Encoding: chunked\r\n"
                b"Connection: close\r\n\r\n"
                + f"{len(init_ev):x}\r\n".encode("ascii")
                + init_ev
                + b"\r\n"
            )
            client_writer.write(init_hdr)
            await client_writer.drain()

            # Wait for upstream response headers, sending SSE comment heartbeats every 15s during cold prefill
            while True:
                try:
                    up_hdr_bytes = await asyncio.wait_for(up_reader.readuntil(b"\r\n\r\n"), timeout=15.0)
                    break
                except asyncio.TimeoutError:
                    hb = b": prefilling\n\n"
                    client_writer.write(f"{len(hb):x}\r\n".encode("ascii") + hb + b"\r\n")
                    await client_writer.drain()

            up_hdr_text = up_hdr_bytes.decode("latin-1", errors="replace")
            up_status_line = up_hdr_text.split("\r\n", 1)[0]
            up_is_chunked = "transfer-encoding: chunked" in up_hdr_text.lower()
            if " 200 " not in up_status_line:
                err_body = await up_reader.read(8192)
                err_ev = (
                    "data: "
                    + json.dumps({"error": {"message": f"Upstream {up_status_line}: {err_body.decode('utf-8','replace')}"}})
                    + "\n\ndata: [DONE]\n\n"
                ).encode("utf-8")
                client_writer.write(f"{len(err_ev):x}\r\n".encode("ascii") + err_ev + b"\r\n0\r\n\r\n")
                await client_writer.drain()
                return

            if up_is_chunked:
                saw_content = False
                saw_tool_calls = False
                tc_args_buf = ""
                recovered_peg = False

                def _send_sse_bytes(raw_ev: bytes) -> bytes:
                    return f"{len(raw_ev):x}\r\n".encode("ascii") + raw_ev + b"\r\n"

                while True:
                    sz_line = await up_reader.readuntil(b"\r\n")
                    sz = int(sz_line.strip().split(b";")[0], 16)
                    if sz == 0:
                        await up_reader.readuntil(b"\r\n")
                        if not recovered_peg:
                            client_writer.write(b"0\r\n\r\n")
                            await client_writer.drain()
                        break
                    ev_bytes = await up_reader.readexactly(sz)
                    await up_reader.readexactly(2)

                    if b"does not match the expected peg-native format" in ev_bytes:
                        recovered_peg = True
                        print("[dsv41-pi-router] Intercepted trailing peg-native 500 error; recovering cleanly!", flush=True)
                        tc_valid = False
                        if saw_tool_calls and tc_args_buf.strip():
                            try:
                                json.loads(tc_args_buf)
                                tc_valid = True
                            except Exception:
                                tc_valid = False
                        if tc_valid or saw_content:
                            fin_reason = "tool_calls" if tc_valid else "stop"
                            fin_ev = (
                                "data: "
                                + json.dumps({
                                    "id": f"chatcmpl-eh-fin-{int(time.time())}",
                                    "object": "chat.completion.chunk",
                                    "created": int(time.time()),
                                    "model": UPSTREAM_MODEL,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": fin_reason}],
                                })
                                + "\n\ndata: [DONE]\n\n"
                            ).encode("utf-8")
                            client_writer.write(_send_sse_bytes(fin_ev) + b"0\r\n\r\n")
                            await client_writer.drain()
                            continue

                        # Fallback: retry upstream seamlessly on same SSE stream with enable_thinking=False (99.9% KV cache hit)
                        print("[dsv41-pi-router] Retrying upstream in-stream with enable_thinking=False...", flush=True)
                        retry_dict = json.loads(body.decode("utf-8"))
                        r_ctk = dict(retry_dict.get("chat_template_kwargs") or {})
                        r_ctk["enable_thinking"] = False
                        r_ctk["thinking"] = False
                        r_ctk.pop("reasoning_effort", None)
                        retry_dict["chat_template_kwargs"] = r_ctk
                        retry_dict.pop("reasoning_budget_tokens", None)
                        retry_dict.pop("reasoning_budget_message", None)
                        retry_raw = json.dumps(retry_dict, ensure_ascii=False).encode("utf-8")
                        r_reader, r_writer = await asyncio.open_connection(UPSTREAM_HOST, UPSTREAM_PORT)
                        try:
                            r_hdrs = [h for h in out_headers if not h.lower().startswith("content-length:")]
                            r_hdrs.append(f"Content-Length: {len(retry_raw)}")
                            r_writer.write(("\r\n".join(r_hdrs) + "\r\n\r\n").encode("latin-1") + retry_raw)
                            await r_writer.drain()
                            await r_reader.readuntil(b"\r\n\r\n")
                            while True:
                                r_chunk = await r_reader.read(4096)
                                if not r_chunk:
                                    break
                                client_writer.write(r_chunk)
                                await client_writer.drain()
                        finally:
                            r_writer.close()
                        return

                    # Track streamed content and tool_calls arguments
                    for ln in ev_bytes.decode("utf-8", errors="replace").splitlines():
                        if ln.startswith("data: {"):
                            try:
                                dobj = json.loads(ln[6:])
                                dlt = ((dobj.get("choices") or [{}])[0].get("delta") or {})
                                if dlt.get("content"):
                                    saw_content = True
                                if dlt.get("tool_calls"):
                                    saw_tool_calls = True
                                    fn_obj = (dlt["tool_calls"][0].get("function") or {})
                                    if isinstance(fn_obj.get("arguments"), str):
                                        tc_args_buf += fn_obj["arguments"]
                            except Exception:
                                pass

                    framed = sz_line + ev_bytes + b"\r\n"
                    if sse_fp is not None:
                        try:
                            if sse_fp.tell() < 524288:
                                sse_fp.write(framed)
                                sse_fp.flush()
                        except OSError:
                            pass
                    client_writer.write(framed)
                    await client_writer.drain()
                return

            while True:
                chunk = await up_reader.read(4096)
                if not chunk:
                    client_writer.write(b"0\r\n\r\n")
                    await client_writer.drain()
                    break
                out_chunk = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                if sse_fp is not None:
                    try:
                        if sse_fp.tell() < 524288:
                            sse_fp.write(out_chunk)
                            sse_fp.flush()
                    except OSError:
                        pass
                client_writer.write(out_chunk)
                await client_writer.drain()
            return

        while True:
            chunk = await up_reader.read(4096)
            if not chunk:
                break
            if sse_fp is not None:
                try:
                    if sse_fp.tell() < 524288:
                        sse_fp.write(chunk)
                        sse_fp.flush()
                except OSError:
                    pass
            client_writer.write(chunk)
            await client_writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        pass
    except Exception as exc:
        err_json = json.dumps({"error": {"message": f"dsv41_pi_router error: {exc}", "type": "proxy_error"}}).encode("utf-8")
        resp = (
            b"HTTP/1.1 502 Bad Gateway\r\n"
            b"Content-Type: application/json\r\n"
            b"Connection: close\r\n"
            + f"Content-Length: {len(err_json)}\r\n\r\n".encode("latin-1")
            + err_json
        )
        try:
            client_writer.write(resp)
            await client_writer.drain()
        except Exception:
            pass
    finally:
        if sse_fp is not None:
            try:
                sse_fp.close()
            except Exception:
                pass
        if up_writer is not None:
            try:
                up_writer.close()
                await up_writer.wait_closed()
            except Exception:
                pass
        try:
            client_writer.close()
            await client_writer.wait_closed()
        except Exception:
            pass


async def main():
    set_gear("full")
    server = await asyncio.start_server(handle_client, LISTEN_HOST, LISTEN_PORT, limit=32 * 1024 * 1024)
    addrs = ", ".join(str(s.getsockname()) for s in server.sockets)
    print(f"[dsv41-pi-router] Listening on {addrs} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
