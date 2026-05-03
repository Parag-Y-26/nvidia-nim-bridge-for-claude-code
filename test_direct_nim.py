"""
Quick test of 1 model per family via NVIDIA NIM directly (bypassing the proxy).
This tells us which models are actually alive right now.
"""
import json
import urllib.request
import urllib.error
import concurrent.futures
import time

import os
API_KEY = os.environ.get("NVIDIA_API_KEY", "")
URL = "https://integrate.api.nvidia.com/v1/chat/completions"

MODELS_TO_TEST = {
    "kimi":     "moonshotai/kimi-k2-instruct",
    "nemotron": "nvidia/llama-3.1-nemotron-nano-8b-v1",   # smallest/fastest nemotron
    "mistral":  "mistralai/devstral-2-123b-instruct-2512",
    "qwen":     "qwen/qwen2.5-coder-32b-instruct",
    "deepseek": "deepseek-ai/deepseek-v4-flash",           # flash variant
    "glm":      "z-ai/glm4.7",                             # try glm4.7 instead of 5.1
    "minimax":  "minimaxai/minimax-m2.5",
}

def test_model(family, model):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Say 'OK' and nothing else."}],
        "max_tokens": 10,
        "stream": False
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            d = json.loads(r.read().decode())
            reply = d["choices"][0]["message"]["content"].strip()
            elapsed = time.time() - t0
            return family, model, True, reply, f"{elapsed:.1f}s"
    except urllib.error.HTTPError as e:
        return family, model, False, e.read().decode()[:200], "err"
    except Exception as e:
        return family, model, False, str(e), "timeout"

print("=" * 65)
print("NVIDIA NIM — Direct Model Test (one per family)")
print("=" * 65)

with concurrent.futures.ThreadPoolExecutor(max_workers=7) as executor:
    futures = {executor.submit(test_model, fam, mod): fam for fam, mod in MODELS_TO_TEST.items()}
    results = []
    for f in concurrent.futures.as_completed(futures):
        results.append(f.result())

# Print sorted by family
results.sort(key=lambda x: x[0])
passing = []
failing = []

for family, model, ok, reply, timing in results:
    status = "OK" if ok else "FAIL"
    icon = "[+]" if ok else "[-]"
    print(f"\n{icon} [{family.upper()}] {model}")
    print(f"    Status: {status}  Time: {timing}")
    print(f"    Reply:  {reply[:120]}")
    if ok:
        passing.append(f"{family} -> {model}")
    else:
        failing.append(f"{family} -> {model}: {reply[:80]}")

print("\n" + "=" * 65)
print(f"PASSING ({len(passing)}): " + ", ".join(p.split(" -> ")[0] for p in passing))
print(f"FAILING ({len(failing)}): " + ", ".join(f.split(" -> ")[0] for f in failing))
print("=" * 65)
