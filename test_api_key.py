"""Quick test: check if the new NVIDIA API key works with NIM models."""
import httpx, os, time, sys

API_KEY = os.environ.get("NVIDIA_API_KEY", "")
BASE = "https://integrate.api.nvidia.com/v1"
headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
print(f"Key: {API_KEY[:15]}...{API_KEY[-10:]}", flush=True)

test_models = [
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "qwen/qwen3.5-397b-a17b",
    "mistralai/mistral-large-3-675b-instruct-2512",
    "openai/gpt-oss-120b",
    "qwen/qwen3.5-122b-a10b",
    "mistralai/mistral-small-4-119b-2603",
    "meta/llama-3.3-70b-instruct",
    "nvidia/nemotron-3-ultra-550b-a55b",
]

for model in test_models:
    try:
        t0 = time.time()
        r = httpx.post(
            f"{BASE}/chat/completions",
            headers=headers,
            json={"model": model, "messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 5},
            timeout=15,
        )
        dt = time.time() - t0
        if r.status_code == 200:
            text = r.json()["choices"][0]["message"].get("content", "")[:30]
            print(f"  OK   {model:55s} ({dt:.1f}s) {text}", flush=True)
        else:
            print(f"  FAIL {model:55s} HTTP {r.status_code}: {r.text[:80]}", flush=True)
    except Exception as e:
        print(f"  ERR  {model:55s} {type(e).__name__}: {e}", flush=True)
print("Done.", flush=True)
