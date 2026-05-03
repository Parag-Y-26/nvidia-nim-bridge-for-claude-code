"""Test the /v1/messages endpoint (Anthropic format) that Claude CLI actually uses."""
import json
import urllib.request
import urllib.error

PROXY_URL = "http://localhost:4000/v1/messages"

# This is exactly the format Claude CLI sends (Anthropic Messages API)
body = {
    "model": "claude-sonnet-4-6",
    "max_tokens": 50,
    "messages": [
        {"role": "user", "content": "Say hello"}
    ]
}

req = urllib.request.Request(
    PROXY_URL,
    data=json.dumps(body).encode("utf-8"),
    headers={
        "x-api-key": "sk-1234",
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"
    }
)

try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print(f"Status: {r.status}")
        print(f"Response: {r.read().decode()[:500]}")
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}")
    print(f"Headers: {dict(e.headers)}")
    print(f"Body: {e.read().decode()[:1000]}")
except Exception as e:
    print(f"Error: {e}")

# Also test /chat/completions (the one we know works)
print("\n--- Testing /chat/completions (control test) ---")
body2 = {
    "model": "claude-sonnet-4-6",
    "max_tokens": 50,
    "messages": [{"role": "user", "content": "Say hello"}]
}
req2 = urllib.request.Request(
    "http://localhost:4000/v1/chat/completions",
    data=json.dumps(body2).encode("utf-8"),
    headers={
        "Authorization": "Bearer sk-1234",
        "Content-Type": "application/json"
    }
)
try:
    with urllib.request.urlopen(req2, timeout=30) as r:
        d = json.loads(r.read().decode())
        print(f"OK: {d['choices'][0]['message']['content'][:100]}")
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}: {e.read().decode()[:500]}")
except Exception as e:
    print(f"Error: {e}")
