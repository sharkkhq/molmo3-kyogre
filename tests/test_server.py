#!/usr/bin/env python3
"""End-to-end HTTP/SSE integration test for bare-metal build/molmo3_server using build/test_tiny.m3k."""
import json
import struct
import subprocess
import sys
import time
import urllib.request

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


def main():
    build_tiny_m3t("build/test_tiny.m3t")
    port = 18091
    proc = subprocess.Popen(
        ["./build/molmo3_server", "build/test_tiny.m3k", "build/test_tiny.m3t", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Wait for MOLMO3_SERVER_READY
        deadline = time.time() + 10.0
        ready = False
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            print("  [server]", line.strip())
            if "MOLMO3_SERVER_READY" in line:
                ready = True
                break
        assert ready, "Server did not become ready"

        base = f"http://127.0.0.1:{port}"
        # 1. GET /health
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            h = json.loads(r.read())
            assert h["status"] == "ok"
            print("PASS GET /health:", h)

        # 2. GET /v1/models
        with urllib.request.urlopen(f"{base}/v1/models", timeout=5) as r:
            m = json.loads(r.read())
            assert m["data"][0]["id"] == "molmo3-8b"
            print("PASS GET /v1/models:", m["data"][0]["id"])

        # 3. POST /v1/chat/completions (non-streaming + system prompt folding + max_tokens=5)
        payload = json.dumps({
            "model": "molmo3-8b",
            "stream": False,
            "max_tokens": 5,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
                {"role": "user", "content": "World"},
            ],
        }).encode()
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read())
            assert res["object"] == "chat.completion"
            assert res["choices"][0]["finish_reason"] in ("stop", "length")
            print("PASS POST /v1/chat/completions (non-stream):", repr(res["choices"][0]["message"]["content"]))

        # 4. POST /v1/chat/completions (streaming SSE!)
        payload_s = json.dumps({
            "model": "molmo3-8b",
            "stream": True,
            "max_tokens": 5,
            "messages": [
                {"role": "system", "content": "Verify UI."},
                {"role": "user", "content": [{"type": "text", "text": "Check layout."}]},
            ],
        }).encode()
        req_s = urllib.request.Request(f"{base}/v1/chat/completions", data=payload_s,
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req_s, timeout=10) as r:
            raw_sse = r.read().decode("utf-8")
        lines = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ")]
        assert lines[-1] == "data: [DONE]", f"Missing [DONE]: {lines}"
        chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
        assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
        streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        print(f"PASS POST /v1/chat/completions (SSE, {len(chunks)} chunks):", repr(streamed))
        print("SERVER_E2E_PASS")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
