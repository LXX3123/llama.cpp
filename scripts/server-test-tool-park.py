#!/usr/bin/env python3
"""Exercise independent tool-prompt parking with a local hybrid vision model."""

import argparse
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def run(args, mode, directory):
    image = base64.b64encode(args.image.read_bytes()).decode("ascii")
    tool = {"type": "function", "function": {
        "name": "turn", "description": "Turn by the requested integer degrees.",
        "parameters": {"type": "object", "properties": {"degrees": {"type": "integer"}},
                       "required": ["degrees"]}}}
    prefix = "Call turn once. " + "Use exactly the requested integer. " * 64

    def text(degrees, extra="", cache=True):
        return {"model": "test", "messages": [
            {"role": "system", "content": prefix + extra},
            {"role": "user", "content": f"Turn {degrees} degrees."}],
            "tools": [tool], "tool_choice": "required",
            "temperature": 0, "seed": 0, "max_tokens": 80,
            "cache_prompt": cache, "chat_template_kwargs": {"enable_thinking": False}}

    visual = {"model": "test", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        {"type": "text", "text": "Name one visible object."}]}],
        "temperature": 0, "seed": 0, "max_tokens": 16, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False}}
    payloads = [text(30), visual, visual, text(60), visual,
                text(90, " Return positive degrees."), visual,
                text(45, cache=False), text(15), visual, text(75)]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [args.server, "-m", args.model, "--mmproj", args.mmproj, "--alias", "test",
           "--host", "127.0.0.1", "--port", str(port), "-c", "8192", "-np", "1",
           "-ngl", "99", "--cache-ram", "0", "--jinja", "--reasoning", "off", "-lv", "4"]
    env = dict(os.environ, LLAMA_SERVER_TOOL_PARK=str(int(mode != "off")),
               LLAMA_SERVER_TOOL_PARK_DEVICE=str(int(mode == "gpu")),
               LLAMA_SERVER_DEVICE_PREFIX="1")
    results = []
    log = directory / (mode + ".log")
    with log.open("w") as output:
        proc = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text(errors="replace")[-1500:])
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            for i, payload in enumerate(payloads):
                req = urllib.request.Request(url + "/v1/chat/completions",
                                             json.dumps(payload).encode(),
                                             {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as response:
                    data = json.load(response)
                message = data["choices"][0]["message"]
                if "tools" in payload:
                    calls = message.get("tool_calls", [])
                    assert len(calls) == 1, message
                    assert calls[0]["function"]["name"] == "turn", message
                    expected = [30, None, None, 60, None, 90, None, 45, 15, None, 75][i]
                    assert json.loads(calls[0]["function"]["arguments"])["degrees"] == expected, message
                results.append({"message": message, "timings": data["timings"]})
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    (directory / (mode + ".json")).write_text(json.dumps(results, indent=2) + "\n")
    raw = log.read_text(errors="replace")
    restores = raw.count("prompt cache restore took")
    assert bool(restores) == (mode != "off"), (mode, restores)
    assert ("parking tool state on device" in raw) == (mode == "gpu"), mode
    return {"mode": mode, "restores": restores,
            "prompt_tokens": [r["timings"]["prompt_n"] for r in results]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mmproj", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = args.output or Path(tmp)
        directory.mkdir(parents=True, exist_ok=True)
        print(json.dumps([run(args, mode, directory) for mode in ("off", "host", "gpu")], indent=2))


if __name__ == "__main__":
    main()
