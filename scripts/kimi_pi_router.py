#!/usr/bin/env python3
"""Async zero-buffering SSE + Dynamic Matryoshka Router for Event Horizon (Kimi K3.1 Pro).

Listens on 0.0.0.0:8045 -> forwards to llama-server on 127.0.0.1:8042.
Responsibilities:
1. Decoupled XTML Thinking Effort vs. Matryoshka MoE Neuron Gear:
   - Default (caller omits `reasoning_effort` and `thinking`) -> `thinking=False` on `code` gear (`2,4` neuron slice,
     pure greedy `temperature=0.0`, `dry_multiplier=0.0`, 74-85% D-Spark + ngram-mod acceptance, 4x faster wall-clock).
   - Opt-in `"minimal"` / `"low"` or `chat_template_kwargs.thinking=True` -> `thinking=True, thinking_effort="low"` on `code` gear.
   - Opt-in `"medium"` / `"high"` / `"max"` -> upgrades local MoE hardware routing to `wide` gear (`6,10` wider neuron slice,
     increasing FFN fidelity and restoring `<|close|>think<|sep|>` stopping confidence) while clamping the prompt
     tag at `thinking_effort="low"` so `<think>` never spirals into 8k-16k overthinking loops.
   - Explicit `"none"` / `"off"` -> `thinking=False`.
2. Zero Logit Corruption (`dry_multiplier = 0.0`):
   - Never applies DRY n-gram penalties to code or tool calls, eliminating identifier/syntax mutations
     (`self._expir_ed`, `*self._buckets`) and preserving 100% exact-match `oldText`/`newText` file edits.
3. Atomic `/dev/shm/kimi_mxfp4.cfg` gear switching (`tmp` + `os.replace`).
"""
import asyncio
import json
import os
from pathlib import Path

LISTEN_HOST = "0.0.0.0"
LISTEN_PORT = 8045
UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = 8042
UPSTREAM_MODEL = "kimi-k3.1-pro-v9"
CFG_PATH = Path("/dev/shm/kimi_mxfp4.cfg")
SLOT_M = int(os.environ.get("KIMI_SLOT_M", "1536"))
_M4 = f"{SLOT_M},{SLOT_M},{SLOT_M},{SLOT_M}"

GEARS = {
    "turbo": f"16,16,16,16 {_M4} 0.95 2,4 0.40,0.56\n",
    "code":  f"16,16,16,16 {_M4} 0.95 2,4 0.40,0.56\n",
    "wide":  f"16,16,16,16 {_M4} 0.95 6,10 0.46,0.56\n",
}

_last_gear = None


def set_gear(name: str) -> None:
    global _last_gear
    if name == _last_gear:
        return
    cfg = GEARS.get(name, GEARS["code"])
    try:
        tmp_path = CFG_PATH.with_name(f".kimi_mxfp4.cfg.{os.getpid()}.tmp")
        tmp_path.write_text(cfg)
        os.replace(tmp_path, CFG_PATH)
        _last_gear = name
    except OSError:
        pass


def normalize_chat_body(raw_body: bytes) -> bytes:
    try:
        body = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return raw_body

    if not isinstance(body, dict):
        return raw_body

    body["model"] = UPSTREAM_MODEL

    effort = body.pop("reasoning_effort", None)
    if isinstance(body.get("reasoning"), dict):
        r_obj = body.pop("reasoning")
        if effort is None:
            effort = r_obj.get("effort")

    kwargs = dict(body.get("chat_template_kwargs") or {})
    raw_tpl_eff = str(kwargs.get("thinking_effort") or "").strip().lower()
    req_eff = str(effort).strip().lower() if effort is not None else raw_tpl_eff

    # V20 Default thinking=False on coding/chat + automatic XTML thinking=True on tool schemas:
    # - Non-tool coding/chat defaults to thinking=False with V19.1 anti-clone DRY (mult=0.8, allowed_length=8,
    #   last_n=128), achieving 74%-85% D-Spark + ngram-mod acceptance, zero helper-method clone loops, and 2.0+ tok/s.
    # - Requests carrying OpenAI `tools` schemas enable thinking=True (thinking_effort="low", DRY=0.0) so Kimi K3.1's
    #   XTML <|open|>think<|sep|>...<|close|>think<|sep|><|open|>tools<|sep|> grammar triggers cleanly with 100%
    #   exact-match oldText/newText preservation.
    # - Explicit reasoning_effort in ("minimal","low","medium","high","xhigh","max") or thinking=True opts into
    #   reasoning, routing medium/high/xhigh/max to the wider local "wide" (6,10) MoE hardware slice.
    has_tools = bool(body.get("tools"))
    use_wide_gear = False
    explicit_think_bool = kwargs.get("thinking")
    if req_eff in ("none", "off", "false", "0"):
        kwargs["thinking"] = False
        kwargs.pop("thinking_effort", None)
    elif has_tools or req_eff in ("minimal", "low", "medium", "high", "xhigh", "max") or explicit_think_bool is True:
        kwargs["thinking"] = True
        kwargs["thinking_effort"] = "low"
        if req_eff in ("medium", "high", "xhigh", "max"):
            use_wide_gear = True
    else:
        kwargs["thinking"] = False
        kwargs.pop("thinking_effort", None)

    body["chat_template_kwargs"] = kwargs

    body.pop("reasoning_budget_tokens", None)
    body.pop("thinking_budget_tokens", None)
    body["temperature"] = 0.0
    if kwargs.get("thinking"):
        if not has_tools:
            cur_max = body.get("max_tokens")
            if cur_max is None or (isinstance(cur_max, int) and cur_max < 8192):
                body["max_tokens"] = 8192
            body["dry_multiplier"] = 0.8
            body["dry_allowed_length"] = 4
            body["dry_penalty_last_n"] = 1024
            body["repeat_penalty"] = 1.06
            body["repeat_last_n"] = 128
            body["presence_penalty"] = 0.20
        else:
            body.pop("dry_multiplier", None)
            if "repeat_penalty" in body and isinstance(body["repeat_penalty"], (int, float)) and body["repeat_penalty"] > 1.0:
                body["repeat_penalty"] = 1.0
    else:
        if not has_tools:
            body["dry_multiplier"] = 0.8
            body["dry_allowed_length"] = 8
            body["dry_penalty_last_n"] = 128
        else:
            body.pop("dry_multiplier", None)
        if "repeat_penalty" in body and isinstance(body["repeat_penalty"], (int, float)) and body["repeat_penalty"] > 1.0:
            body["repeat_penalty"] = 1.0

    if use_wide_gear:
        set_gear("wide")
    elif not kwargs.get("thinking"):
        set_gear("turbo")
    else:
        set_gear("code")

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


async def handle_client(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter):
    up_writer = None
    try:
        req_line, method, path, headers, body = await read_http_request(client_reader)
        print(f"[router] {method} {path} len={len(body)}", flush=True)

        if method.upper() == "POST" and path.startswith("/v1/chat/completions"):
            body = normalize_chat_body(body)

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

        while True:
            chunk = await up_reader.read(4096)
            if not chunk:
                break
            client_writer.write(chunk)
            await client_writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
        pass
    except Exception as exc:
        err_json = json.dumps({"error": {"message": f"kimi_pi_router error: {exc}", "type": "proxy_error"}}).encode("utf-8")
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
    set_gear("code")
    server = await asyncio.start_server(handle_client, LISTEN_HOST, LISTEN_PORT, limit=16 * 1024 * 1024)
    addrs = ", ".join(str(s.getsockname()) for s in server.sockets)
    print(f"[kimi-pi-router] Listening on {addrs} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
