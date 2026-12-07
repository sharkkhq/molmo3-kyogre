#!/usr/bin/env python3
"""Live end-to-end visual verification & throughput benchmark on REAL allenai/Molmo3-8B!"""
import base64
import json
import subprocess
import sys
import time
import urllib.request


def make_ui_screenshot(png_path: str, jpg_path: str):
    """Render a crisp synthetic UI screenshot for visual verification OCR + layout testing."""
    subprocess.run([
        "magick", "-size", "640x360", "xc:#1e1e2e",
        "-fill", "#cdd6f4", "-pointsize", "28", "-annotate", "+30+50", "Kyogre Inference Settings",
        "-fill", "#f38ba8", "-draw", "roundrectangle 30,80 610,135 8,8",
        "-fill", "#11111b", "-pointsize", "22", "-annotate", "+48+115", "ERROR: Port 8090 already in use",
        "-fill", "#a6e3a1", "-draw", "roundrectangle 30,270 230,325 10,10",
        "-fill", "#11111b", "-pointsize", "22", "-annotate", "+55+305", "Save Changes",
        "-fill", "#45475a", "-draw", "roundrectangle 250,270 400,325 10,10",
        "-fill", "#cdd6f4", "-pointsize", "22", "-annotate", "+285+305", "Cancel",
        "-depth", "8", "PNG32:" + png_path,
    ], check=True)
    subprocess.run(["magick", png_path, "-quality", "92", jpg_path], check=True)


def post_chat(base: str, messages: list, stream: bool = True, max_tokens: int = 128):
    payload = json.dumps({
        "model": "molmo3-8b",
        "stream": stream,
        "max_tokens": max_tokens,
        "messages": messages,
    }).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    t_first = None
    chunks = []
    with urllib.request.urlopen(req, timeout=180) as r:
        if stream:
            for raw in r:
                ln = raw.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data: "):
                    continue
                d = ln[6:]
                if d == "[DONE]":
                    break
                obj = json.loads(d)
                delta = obj["choices"][0]["delta"].get("content", "")
                if delta:
                    if t_first is None:
                        t_first = time.time()
                    chunks.append(delta)
        else:
            obj = json.loads(r.read())
            t_first = time.time()
            chunks.append(obj["choices"][0]["message"]["content"])
    t1 = time.time()
    return "".join(chunks), (t_first - t0) if t_first else (t1 - t0), t1 - t0, len(chunks)


def main():
    png_path = "build/ui_verify_test.png"
    jpg_path = "build/ui_verify_test.jpg"
    make_ui_screenshot(png_path, jpg_path)

    port = 18095
    t_boot0 = time.time()
    proc = subprocess.Popen(
        ["./build/molmo3_server", "models/molmo3-8b.m3k", "models/molmo3-8b.m3t", str(port)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        ready = False
        while time.time() - t_boot0 < 60.0:
            line = proc.stdout.readline()
            if not line:
                break
            print("  [server]", line.strip())
            if "MOLMO3_SERVER_READY" in line:
                ready = True
                break
        assert ready, "Molmo3-8B server failed to start"
        print(f"==> Boot + VRAM DMA load time: {time.time() - t_boot0:.2f}s")

        base = f"http://127.0.0.1:{port}"

        # Test 1: Pure text sanity + decode speed benchmark
        print("\n=== Test 1: Text QA (Streaming SSE) ===")
        txt, ttft, tot, ntok = post_chat(base, [
            {"role": "user", "content": "Answer in one short sentence: what is the capital of France?"},
        ], stream=True, max_tokens=48)
        dec_s = max(tot - ttft, 1e-6)
        tps = (ntok - 1) / dec_s if ntok > 1 else 0.0
        print(f"Response ({ntok} chunks, TTFT={ttft*1000:.0f}ms, decode={tps:.1f} tok/s): {txt!r}")
        assert "Paris" in txt, f"Expected Paris in output, got: {txt!r}"

        # Test 2: PNG UI Visual Verification (OCR + layout + colors!)
        print("\n=== Test 2: PNG UI Visual Verification (Streaming SSE) ===")
        b64_png = base64.b64encode(open(png_path, "rb").read()).decode("ascii")
        txt_png, ttft, tot, ntok = post_chat(base, [
            {"role": "system", "content": "You are a concise UI visual verification assistant. Reply in plain text only."},
            {"role": "user", "content": [
                {"type": "text", "text": "Describe this UI screenshot in detail. Read all visible text verbatim, including the heading, any error banner, and every button label with its color."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ]},
        ], stream=True, max_tokens=160)
        dec_s = max(tot - ttft, 1e-6)
        tps = (ntok - 1) / dec_s if ntok > 1 else 0.0
        print(f"Response ({ntok} chunks, TTFT={ttft:.2f}s, decode={tps:.1f} tok/s):\n{txt_png}")
        assert "8090" in txt_png and "Save" in txt_png and "Cancel" in txt_png

        # Test 3: JPEG UI Visual Verification
        print("\n=== Test 3: JPEG UI Visual Verification ===")
        b64_jpg = base64.b64encode(open(jpg_path, "rb").read()).decode("ascii")
        txt_jpg, ttft, tot, ntok = post_chat(base, [
            {"role": "system", "content": "Reply in plain text only, without XML tags."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpg}"}},
                {"type": "text", "text": "Transcribe the exact error text shown in the pink banner."},
            ]},
        ], stream=False, max_tokens=64)
        print(f"Response (total={tot:.2f}s): {txt_jpg!r}")
        assert "8090" in txt_jpg

        print("\nMOLMO3_8B_LIVE_VISUAL_VERIFICATION_PASS!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
