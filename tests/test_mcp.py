#!/usr/bin/env python3
"""Integration tests for bare-metal Molmo3 MCP stdio/HTTP + lazy-VRAM server.

Uses build/test_tiny.m3k + build/test_tiny.m3t. NEVER sends images to the tiny model:
all inference calls are text-only. Verifies lazy GPU loading, discrete RX 6700 XT
enforcement, MCP protocol behavior, HTTP REST endpoints, and clean unload/shutdown.
"""
import json
import os
import select
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

SERVER = "./build/molmo3_server"
TINY_M3K = "build/test_tiny.m3k"
TINY_M3T = "build/test_tiny.m3t"
M3T_MAGIC = 0x3154334D


def build_tiny_m3t(path: str):
    """Build a valid 512-vocab .m3t matching test_tiny.m3k (ASCII byte tokens + Molmo3 chat specials)."""
    vocab_size = 512
    blob = bytearray()
    entries = []
    byte_to_id = list(range(256))
    specials = {
        384: b"<|endoftext|>",
        385: b"<|im_end|>",
        386: b"<|im_start|>",
        400: b"<im_start>",
        401: b"<im_end>",
        402: b"<im_patch>",
        403: b"<im_col>",
        404: b"<low_res_im_start>",
        406: b"<im_low>",
    }
    for tid in range(vocab_size):
        if tid < 128:
            raw = bytes([tid])
            fl = 0
        elif tid < 256:
            raw = chr(0x00C0 + (tid - 128)).encode("utf-8")
            fl = 0
        elif tid in specials:
            raw = specials[tid]
            fl = 1
        else:
            raw = f"tok{tid}".encode("ascii")
            fl = 0
        off = len(blob)
        blob.extend(raw)
        entries.append((off, len(raw), fl))

    sp_list = sorted(((specials[tid], tid) for tid in specials), key=lambda x: (-len(x[0]), x[1]))
    sp_entries = [(entries[tid][0], entries[tid][1], tid) for _, tid in sp_list]

    merge_cap = 16
    merge_mask = merge_cap - 1
    header_size = 64
    byte_ids_off = header_size
    byte_ids_bin = struct.pack("<256I", *byte_to_id)
    vocab_entries_off = byte_ids_off + len(byte_ids_bin)
    vocab_entries_bin = b"".join(struct.pack("<IHH", o, l, fl) for o, l, fl in entries)
    sp_off = vocab_entries_off + len(vocab_entries_bin)
    sp_bin = b"".join(struct.pack("<IHHI", o, l, 0, tid) for o, l, tid in sp_entries)
    blob_off = sp_off + len(sp_bin)
    pad = (16 - ((blob_off + len(blob)) % 16)) % 16
    blob_bin = bytes(blob) + b"\x00" * pad
    merge_off = blob_off + len(blob_bin)
    merge_bin = b"".join(struct.pack("<QII", 0, 0xFFFFFFFF, 0) for _ in range(merge_cap))
    total = merge_off + len(merge_bin)
    hdr = struct.pack(
        "<10IQ16x",
        M3T_MAGIC, 1, vocab_size, len(sp_entries), merge_mask,
        byte_ids_off, vocab_entries_off, blob_off, sp_off, merge_off, total,
    )
    with open(path, "wb") as f:
        f.write(hdr + byte_ids_bin + vocab_entries_bin + sp_bin + blob_bin + merge_bin)


def ensure_tiny_model():
    if not os.path.isfile(TINY_M3K):
        subprocess.run(["make", "test-tiny-gen"], check=True)
    if not os.path.isfile(TINY_M3T):
        build_tiny_m3t(TINY_M3T)
    assert os.path.isfile(SERVER), f"Missing server binary: {SERVER} (run `make server`)"


def write_all(fd, data: bytes):
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


class StdioMCP:
    """Line-delimited JSON-RPC 2.0 client over stdio (no GPU loading on connect)."""

    def __init__(self, cmd):
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._buf = bytearray()
        self._next_id = 1

    def send(self, msg: dict):
        write_all(self.proc.stdin.fileno(), (json.dumps(msg, separators=(",", ":")) + "\n").encode())

    def request(self, method: str, params=None, timeout: float = 120.0, req_id=None):
        if req_id is None:
            req_id = self._next_id
            self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        return self._read_json(timeout)

    def notify(self, method: str, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)

    def _read_line(self, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        fd = self.proc.stdout.fileno()
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[:nl])
                del self._buf[:nl + 1]
                return line
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for MCP stdio response ({timeout}s)")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                if self.proc.poll() is not None:
                    raise EOFError(f"Server exited early with code {self.proc.returncode}")
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise EOFError(f"Server stdout closed (exit code {self.proc.poll()})")
            self._buf.extend(chunk)

    def _read_json(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.01, deadline - time.monotonic())
            line = self._read_line(rem).decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError as exc:
                raise AssertionError(f"Non-JSON line on MCP stdout: {line!r}") from exc

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)


def tool_call_result_text(resp: dict) -> str:
    assert "error" not in resp, f"Unexpected JSON-RPC error: {resp}"
    assert resp.get("jsonrpc") == "2.0", resp
    result = resp.get("result")
    assert isinstance(result, dict), f"Missing result object: {resp}"
    assert not result.get("isError", False), f"Tool returned isError: {result}"
    content = result.get("content")
    assert isinstance(content, list) and content, f"Missing content array: {result}"
    assert content[0].get("type") == "text", f"Expected text content: {content[0]}"
    text = content[0].get("text")
    assert isinstance(text, str), f"Missing text: {content[0]}"
    return text


def get_status_obj(resp: dict) -> dict:
    text = tool_call_result_text(resp)
    obj = json.loads(text)
    assert isinstance(obj, dict), f"Status tool must return a JSON object, got: {text!r}"
    return obj


def verify_tools_list(resp: dict):
    assert "error" not in resp, resp
    assert resp.get("jsonrpc") == "2.0", resp
    result = resp.get("result")
    assert isinstance(result, dict), resp
    tools = result.get("tools")
    assert isinstance(tools, list), f"tools/list missing tools array: {result}"
    by_name = {t.get("name"): t for t in tools if isinstance(t, dict)}
    expected = {
        "inspect": ({"image", "prompt", "max_tokens"}, {"image"}),
        "ocr": ({"image", "region_hint", "max_tokens"}, {"image"}),
        "point": ({"image", "target", "max_tokens"}, {"image", "target"}),
        "ask": ({"prompt", "image", "system", "max_tokens"}, {"prompt"}),
        "status": (set(), set()),
        "unload": (set(), set()),
        "compare": (
            {"ref", "cand", "vlm", "ppd", "tolerance", "resize_mode", "roi", "ignore",
             "max_regions", "merge_pad", "flip_thresh", "out_heatmap", "out_composite",
             "prompt", "max_tokens"},
            {"ref", "cand"},
        ),
        "analyze": ({"image", "roi", "ignore"}, {"image"}),
    }
    for name, (props, required) in expected.items():
        assert name in by_name, f"Missing tool {name}: {sorted(by_name)}"
        tool = by_name[name]
        assert isinstance(tool.get("description"), str) and tool["description"], f"{name} missing description"
        schema = tool.get("inputSchema")
        assert isinstance(schema, dict), f"{name} missing inputSchema"
        assert schema.get("type") == "object", f"{name} inputSchema.type: {schema}"
        schema_props = schema.get("properties")
        assert isinstance(schema_props, dict), f"{name} missing properties: {schema}"
        assert set(schema_props.keys()) == props, f"{name} properties {set(schema_props.keys())} != {props}"
        schema_req = set(schema.get("required", []))
        assert schema_req == required, f"{name} required {schema_req} != {required}"


def test_cli_flags():
    for flag in ("--help", "--version"):
        proc = subprocess.run([SERVER, flag], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=10)
        assert proc.returncode == 0, f"{flag} exited {proc.returncode}: {proc.stdout}"
        assert proc.stdout.strip(), f"{flag} produced no output"
        print(f"PASS {flag} (exit 0)")

    # Negative CLI flag validation (never touches GPU)
    for bad_args in (
        ["--port", "70000", TINY_M3K, TINY_M3T],
        ["--port", "0", TINY_M3K, TINY_M3T],
        ["--unknown-flag", TINY_M3K, TINY_M3T],
        ["--point", "-", "button", TINY_M3K, TINY_M3T],
    ):
        proc = subprocess.run([SERVER, *bad_args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=10)
        assert proc.returncode != 0, f"Expected non-zero for {bad_args}, got 0"
    print("PASS negative CLI flag validation (--port range, unknown flag, --point -)")


def test_mcp_stdio():
    client = StdioMCP([SERVER, "--mcp", TINY_M3K, TINY_M3T])
    try:
        # 1. initialize
        init = client.request("initialize", {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "test_mcp", "version": "1.0"},
        }, timeout=10)
        assert "error" not in init, init
        res = init.get("result")
        assert isinstance(res, dict), init
        assert isinstance(res.get("protocolVersion"), str) and res["protocolVersion"], res
        assert res.get("serverInfo", {}).get("name") == "molmo3", res
        assert isinstance(res.get("instructions"), str) and res["instructions"], res
        print("PASS stdio initialize:", res["protocolVersion"], res["serverInfo"])

        # 2. notifications/initialized must emit NO response; ping response must be next line
        client.notify("notifications/initialized")
        ping = client.request("ping", {}, timeout=10, req_id="ping-1")
        assert ping.get("id") == "ping-1", f"Notification emitted unexpected response: {ping}"
        assert "result" in ping, ping
        print("PASS stdio notifications/initialized produced no response")

        # 3. tools/list
        tl = client.request("tools/list", {}, timeout=10)
        verify_tools_list(tl)
        print("PASS stdio tools/list: 8 tools with valid inputSchema")

        # 4. status BEFORE inference -> loaded false (lazy VRAM = 0 bytes)
        st0 = get_status_obj(client.request("tools/call", {"name": "status", "arguments": {}}, timeout=10))
        assert st0.get("loaded") is False, f"Expected lazy unloaded status before inference: {st0}"
        print("PASS stdio status before inference: loaded=false")

        # 5. text-only ask triggers lazy VRAM load on dedicated discrete GPU
        ask = client.request("tools/call", {
            "name": "ask",
            "arguments": {"prompt": "hello", "max_tokens": 4},
        }, timeout=180)
        ask_text = tool_call_result_text(ask)
        assert isinstance(ask_text, str)
        print("PASS stdio ask (text-only, lazy load):", repr(ask_text))

        # 6. status AFTER inference -> loaded true, discrete RX 6700 XT (40 CUs, >= 1 GiB VRAM)
        st1 = get_status_obj(client.request("tools/call", {"name": "status", "arguments": {}}, timeout=10))
        assert st1.get("loaded") is True, f"Expected loaded status after inference: {st1}"
        assert int(st1.get("cu_count", 0)) >= 8, f"Not discrete GPU (cu_count): {st1}"
        assert int(st1.get("vram_mib", 0)) >= 1024, f"VRAM below discrete floor: {st1}"
        print("PASS stdio status after inference:", {k: st1.get(k) for k in ("loaded", "cu_count", "vram_mib")})

        # 7. unload -> unloaded status, follow-up status confirms false
        unload_text = tool_call_result_text(client.request("tools/call", {
            "name": "unload", "arguments": {},
        }, timeout=30))
        try:
            unload_obj = json.loads(unload_text)
        except json.JSONDecodeError:
            unload_obj = None
        if isinstance(unload_obj, dict):
            assert unload_obj.get("loaded") is False, f"Unload status not false: {unload_obj}"
        else:
            assert unload_text.strip(), "Unload returned empty text"
        st2 = get_status_obj(client.request("tools/call", {"name": "status", "arguments": {}}, timeout=10))
        assert st2.get("loaded") is False, f"Expected unloaded status after unload: {st2}"
        print("PASS stdio unload -> loaded=false")

        # 8. unknown tool -> JSON-RPC error OR result.isError true
        bad = client.request("tools/call", {"name": "no_such_tool", "arguments": {}}, timeout=10)
        if "error" in bad:
            err = bad["error"]
            assert isinstance(err, dict) and "code" in err and "message" in err, bad
        else:
            result = bad.get("result")
            assert isinstance(result, dict) and result.get("isError") is True, bad
        print("PASS stdio unknown tool rejected")

        # 8b. JSON-RPC 2.0 validation: bad version, overlong id, invalid object id -> -32600
        client.send({"jsonrpc": "1.0", "id": 900, "method": "ping"})
        r_ver = client._read_json(10)
        assert r_ver.get("error", {}).get("code") == -32600, r_ver
        client.send({"jsonrpc": "2.0", "id": "x" * 200, "method": "ping"})
        r_oid = client._read_json(10)
        assert r_oid.get("error", {}).get("code") == -32600, r_oid
        client.send({"jsonrpc": "2.0", "id": {"bad": 1}, "method": "ping"})
        r_bid = client._read_json(10)
        assert r_bid.get("error", {}).get("code") == -32600, r_bid
        print("PASS stdio JSON-RPC 2.0 version & id validation (-32600)")

        # 9. shutdown -> {} and clean exit code 0
        sd = client.request("shutdown", {}, timeout=10)
        assert "error" not in sd, sd
        assert sd.get("result") == {}, f"shutdown result must be {{}}: {sd}"
        try:
            rc = client.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            raise AssertionError("Server did not exit after shutdown")
        assert rc == 0, f"Server exited with {rc} after shutdown"
        print("PASS stdio shutdown -> result={} exit 0")
    finally:
        client.close()


def http_request(method: str, url: str, payload=None, headers=None, timeout: float = 180.0):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    hdrs = {"Accept": "application/json"}
    if body is not None:
        hdrs["Content-Type"] = "application/json"
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        ctype = resp.headers.get("Content-Type", "")
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, raw, ctype, resp_headers


def parse_mcp_http(raw: bytes, content_type: str) -> dict:
    text = raw.decode("utf-8", errors="replace").strip()
    assert text, "Empty MCP HTTP response"
    if "text/event-stream" in content_type.lower() or text.startswith("event:") or text.startswith("data:"):
        msgs = []
        for line in text.splitlines():
            if line.startswith("data:"):
                data = line[5:].strip()
                if data and data != "[DONE]":
                    msgs.append(json.loads(data))
        assert msgs, f"No JSON in SSE MCP response: {text!r}"
        return msgs[-1]
    return json.loads(text)


def test_mcp_http_lazy():
    port = 18096
    proc = subprocess.Popen(
        [SERVER, "--lazy", TINY_M3K, TINY_M3T, str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 15.0
        health = None
        while time.time() < deadline:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise AssertionError(f"HTTP server exited early ({proc.returncode}): {out}")
            try:
                status, raw, _, _ = http_request("GET", f"{base}/health", timeout=2)
                if status == 200:
                    health = json.loads(raw)
                    break
            except Exception:
                pass
            time.sleep(0.1)
        assert health is not None, "HTTP server did not become healthy"

        assert health.get("status") == "ok", health
        assert health.get("engine") == "molmo3-sapphire-rdna2", health
        assert health.get("loaded") is False, f"Expected lazy unloaded /health initially: {health}"
        print("PASS HTTP GET /health initial:", {k: health.get(k) for k in ("status", "engine", "loaded")})

        # Exact path matching & HTTP method enforcement + lazy bad-JSON 0-VRAM check
        def expect_http_status(method: str, path: str, expected_code: int, raw_body=None):
            req = urllib.request.Request(f"{base}{path}", data=raw_body, method=method)
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    code = resp.status
            except urllib.error.HTTPError as e:
                code = e.code
            assert code == expected_code, f"{method} {path}: expected {expected_code}, got {code}"

        expect_http_status("GET", "/heaxxx", 404)
        expect_http_status("POST", "/v1/unloaX", 404, b"{}")
        expect_http_status("GET", "/v1/unload", 405)
        expect_http_status("POST", "/health", 405, b"")
        expect_http_status("POST", "/v1/chat/completions", 400, b"{bad json")
        _, h_raw, _, _ = http_request("GET", f"{base}/health", timeout=5)
        assert json.loads(h_raw).get("loaded") is False, "Bad JSON must not trigger lazy VRAM load!"
        print("PASS HTTP exact routing (404), method enforcement (405), and lazy bad-JSON (0 B VRAM)")

        # POST /mcp notification -> 202 with empty body
        st_202, raw_202, _, _ = http_request(
            "POST", f"{base}/mcp",
            payload={"jsonrpc": "2.0", "method": "notifications/initialized"},
            timeout=10,
        )
        assert st_202 == 202 and raw_202 == b"", f"Expected 202 empty body, got {st_202} {raw_202!r}"
        print("PASS HTTP POST /mcp notification -> 202 empty body")

        # POST /mcp: initialize + tools/list + tools/call status over Streamable HTTP
        mcp_headers = {"Accept": "application/json, text/event-stream"}
        session_headers = {}

        def mcp_post(obj: dict):
            h = dict(mcp_headers)
            h.update(session_headers)
            status, raw, ctype, rh = http_request(
                "POST", f"{base}/mcp", payload=obj, headers=h, timeout=30
            )
            assert status == 200, f"POST /mcp status {status}"
            sid = rh.get("mcp-session-id")
            if sid:
                session_headers["Mcp-Session-Id"] = sid
            return parse_mcp_http(raw, ctype)

        mh_init = mcp_post({
            "jsonrpc": "2.0", "id": 101, "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "test_mcp_http", "version": "1.0"},
            },
        })
        assert "error" not in mh_init, mh_init
        assert mh_init.get("result", {}).get("serverInfo", {}).get("name") == "molmo3", mh_init
        mh_tools = mcp_post({"jsonrpc": "2.0", "id": 102, "method": "tools/list", "params": {}})
        verify_tools_list(mh_tools)
        mh_status = mcp_post({
            "jsonrpc": "2.0", "id": 103, "method": "tools/call",
            "params": {"name": "status", "arguments": {}},
        })
        mh_st = get_status_obj(mh_status)
        assert mh_st.get("loaded") is False, f"HTTP MCP status should still be lazy: {mh_st}"
        print("PASS HTTP POST /mcp initialize + tools/list + status (loaded=false)")

        # POST /v1/chat/completions text-only lazy-loads and reports usage & timings
        chat_payload = {
            "model": "molmo3-8b",
            "stream": False,
            "max_tokens": 4,
            "messages": [{"role": "user", "content": "hello"}],
        }
        _, raw, _, _ = http_request("POST", f"{base}/v1/chat/completions",
                                    payload=chat_payload, timeout=180)
        chat = json.loads(raw)
        assert chat.get("object") == "chat.completion", chat
        assert chat.get("choices"), chat
        usage = chat.get("usage")
        timings = chat.get("timings")
        assert isinstance(usage, dict), f"Missing usage object: {chat}"
        assert isinstance(timings, dict), f"Missing timings object: {chat}"
        print("PASS HTTP /v1/chat/completions text-only:",
              repr(chat["choices"][0]["message"]["content"]), "usage keys:", sorted(usage),
              "timings keys:", sorted(timings))

        # POST /v1/unload frees VRAM; /health confirms loaded=false
        _, unload_raw, _, _ = http_request("POST", f"{base}/v1/unload", payload={}, timeout=30)
        if unload_raw.strip():
            try:
                unload_obj = json.loads(unload_raw)
                if isinstance(unload_obj, dict) and "loaded" in unload_obj:
                    assert unload_obj.get("loaded") is False, unload_obj
            except json.JSONDecodeError:
                pass
        _, health_raw, _, _ = http_request("GET", f"{base}/health", timeout=5)
        health2 = json.loads(health_raw)
        assert health2.get("loaded") is False, f"Expected loaded=false after /v1/unload: {health2}"
        print("PASS HTTP /v1/unload -> /health loaded=false")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)


def main():
    ensure_tiny_model()
    test_cli_flags()
    test_mcp_stdio()
    test_mcp_http_lazy()
    print("MCP_TESTS_PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise
