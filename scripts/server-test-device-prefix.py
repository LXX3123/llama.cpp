#!/usr/bin/env python3
"""Compare the single-slot hybrid-model prefix cache with and without a device snapshot."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request


def requests():
    instruction = "Answer with the requested word only. " + "This is a prefix reuse test. " * 64
    for system, word, cache in [
        (instruction, "apple", True),
        (instruction, "pear", True),
        (instruction, "pear", True),
        (instruction + " Use uppercase.", "orange", True),
        (instruction + " Use uppercase.", "grape", True),
        (instruction, "mango", False),
        (instruction, "banana", True),
        (instruction, "kiwi", True),
    ]:
        yield {
            "model": "test",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "Please say " + word},
            ],
            "temperature": 0,
            "seed": 0,
            "max_tokens": 8,
            "cache_prompt": cache,
            "chat_template_kwargs": {"enable_thinking": False},
        }


def exercise(args, enabled, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [args.server, "-m", args.model, "--alias", "test", "--host", "127.0.0.1", "--port", str(port),
           "-c", "8192", "-np", "1", "-ngl", "99", "--cache-ram", "0", "--jinja", "--reasoning", "off", "-lv", "4"]
    if args.mmproj:
        cmd.extend(["--mmproj", args.mmproj])
    env = dict(os.environ, LLAMA_SERVER_DEVICE_PREFIX=str(int(enabled)))
    results = []
    with log.open("w") as output:
        proc = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(log.read_text(errors="replace")[-1500:])
                try:
                    with urllib.request.urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            for payload in requests():
                request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                                                 {"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    data = json.load(response)
                times = data["timings"]
                results.append((data["choices"][0], times["prompt_n"], times["predicted_n"]))
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    hits = log.read_text(errors="replace").count("restored device prefix at ")
    if bool(hits) != enabled:
        raise AssertionError(f"device prefix enabled={enabled}, observed {hits} hits. Check hybrid model and flags.")
    return results, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="Path to llama-server")
    parser.add_argument("--model", required=True, help="Hybrid model GGUF with a chat template, e.g. Qwen3.5-2B")
    parser.add_argument("--mmproj", help="Optional vision projector for testing text requests on a multimodal server")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        baseline, _ = exercise(args, False, Path(tmp) / "baseline.log")
        candidate, hits = exercise(args, True, Path(tmp) / "candidate.log")
    for index, (a, b) in enumerate(zip(baseline, candidate)):
        if a != b:
            raise AssertionError(f"request {index} changed: {a!r} vs {b!r}")
    print(f"{len(baseline)} requests matched with {hits} device prefix hits")


if __name__ == "__main__":
    main()
