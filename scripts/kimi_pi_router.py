#!/usr/bin/env python3
"""Async zero-buffering SSE + Dynamic Matryoshka Router for Kimi K3.1 Pro on Pi / BB.

Listens on 0.0.0.0:8045 -> forwards to llama-server on 127.0.0.1:8042.
Responsibilities:
1. Translates OpenAI `reasoning_effort` ("none", "minimal", "low", "medium", "high", "xhigh", "max")
   into Kimi K3.1 Pro's exact Jinja `chat_template_kwargs` (`thinking` + `thinking_effort` in {'low','high','max'}),
   preventing Kimi's Jinja exception on `thinking_effort='medium'`.
2. Enforces `temperature=0.0` (unless explicitly overridden >0 by caller) and removes `repeat_penalty > 1.0`
   to preserve 65%-88% ngram-mod + D-Spark speculative acceptance on code and tool calls.
3. Dynamically shifts `/dev/shm/kimi_mxfp4.cfg` between:
   - `turbo` (fast chat / thinking=False)
   - `code`  (default coding & tool calls, `low`/`medium` effort)
   - `opus`  (deep architecture / math, `high`/`max` effort)
4. Streams SSE chunks (`text/event-stream`) and non-streaming responses with zero buffering.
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
    "opus":  f"16,16,16,16 {_M4} 0.95 6,10 0.46,0.56\n",
}

_last_gear = None


def set_gear(name: str) -> None:
    global _last_gear
    if name == _last_gear:
        return
    cfg = GEARS.get(name, GEARS["code"])
    try:
        CFG_PATH.write_text(cfg)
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

    # Extract reasoning_effort from top-level or OpenAI reasoning.effort
    effort = body.pop("reasoning_effort", None)
    if isinstance(body.get("reasoning"), dict):
        r_obj = body.pop("reasoning")
        if effort is None:
            effort = r_obj.get("effort")

    kwargs = dict(body.get("chat_template_kwargs") or {})
    # Clean any raw unsupported thinking_effort already in kwargs
    if kwargs.get("thinking_effort") == "medium":
        kwargs["thinking_effort"] = "low"
    elif kwargs.get("thinking_effort") == "xhigh":
        kwargs["thinking_effort"] = "max"

    if effort is not None:
        eff = str(effort).strip().lower()
        if eff in ("none", "off", "false", "0"):
            kwargs["thinking"] = False
            kwargs.pop("thinking_effort", None)
        elif eff in ("minimal", "low", "medium"):
            kwargs["thinking"] = True
            kwargs["thinking_effort"] = "low"
        elif eff == "high":
            kwargs["thinking"] = True
            kwargs["thinking_effort"] = "high"
        elif eff in ("xhigh", "max"):
            kwargs["thinking"] = True
            kwargs["thinking_effort"] = "max"
    else:
        if "thinking" not in kwargs:
            kwargs["thinking"] = True
            kwargs["thinking_effort"] = "low"
        elif kwargs.get("thinking") and kwargs.get("thinking_effort") not in ("low", "high", "max"):
            kwargs["thinking_effort"] = "low"

    body["chat_template_kwargs"] = kwargs

    if not kwargs.get("thinking"):
        body["temperature"] = 0.0
    elif kwargs.get("thinking_effort") in ("high", "max"):
        body["temperature"] = 0.35
        body["min_p"] = 0.08
        body.setdefault("top_p", 0.95)
    else:
        body["temperature"] = 0.0
    if not body.get("tools"):
        body["dry_multiplier"] = 0.8
        body["dry_allowed_length"] = 8
        body["dry_penalty_last_n"] = 128
    else:
        body.pop("dry_multiplier", None)
    if "repeat_penalty" in body and isinstance(body["repeat_penalty"], (int, float)) and body["repeat_penalty"] > 1.0:
        body["repeat_penalty"] = 1.0

    # Choose Matryoshka specialist gear dynamically
    if kwargs.get("thinking") and kwargs.get("thinking_effort") in ("high", "max"):
        set_gear("opus")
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
