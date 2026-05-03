import json, urllib.request, time
P = "http://localhost:4000"
H = {"x-api-key":"sk-1234","anthropic-version":"2023-06-01","Content-Type":"application/json"}

# Test Opus slot (minimax-m2.5)
print("=== Opus (minimax-m2.5) chat ===")
body = {"model":"claude-opus-4-6","max_tokens":30,"stream":False,
        "messages":[{"role":"user","content":"Say hello briefly"}]}
req = urllib.request.Request(f"{P}/v1/messages", data=json.dumps(body).encode(), headers=H)
t0=time.time()
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        d=json.loads(r.read().decode())
        print(f"  OK ({time.time()-t0:.1f}s): {d['content'][0]['text'][:100]}")
except Exception as e: print(f"  FAIL: {e}")

# Test Opus tool calling
print("\n=== Opus (minimax-m2.5) tool call ===")
body = {"model":"claude-opus-4-6","max_tokens":200,"stream":False,
        "system":"Use tools when appropriate.",
        "messages":[{"role":"user","content":"Read the file test.txt"}],
        "tools":[{"name":"read_file","description":"Read a file","input_schema":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]}
req = urllib.request.Request(f"{P}/v1/messages", data=json.dumps(body).encode(), headers=H)
t0=time.time()
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        d=json.loads(r.read().decode())
        print(f"  stop_reason: {d['stop_reason']}")
        for b in d['content']:
            if b['type']=='text': print(f"  text: {b['text'][:80]}")
            elif b['type']=='tool_use': print(f"  TOOL: {b['name']}({json.dumps(b['input'])})")
        print(f"  ({time.time()-t0:.1f}s)")
except Exception as e: print(f"  FAIL: {e}")
