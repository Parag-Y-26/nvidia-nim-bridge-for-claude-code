"""Test the agentic NIM bridge — model list, chat, and tool calling."""
import json, urllib.request, time

P = "http://localhost:4000"
H = {"x-api-key":"sk-1234","anthropic-version":"2023-06-01","Content-Type":"application/json"}

def post(body):
    req = urllib.request.Request(f"{P}/v1/messages", data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

# Test 1: Model list
print("=== Models ===")
with urllib.request.urlopen(f"{P}/v1/models") as r:
    models = json.loads(r.read().decode())["data"]
    print(f"{len(models)} models available")
    for m in models[:5]: print(f"  {m['id']}")
    print(f"  ... +{len(models)-5} more")

# Test 2: Basic chat (Sonnet = devstral, fastest)
print("\n=== Chat (Sonnet -> devstral) ===")
t0 = time.time()
try:
    r = post({"model":"claude-sonnet-4-6","max_tokens":30,"stream":False,
              "messages":[{"role":"user","content":"Say hello in one word"}]})
    print(f"  OK ({time.time()-t0:.1f}s): {r['content'][0]['text'][:80]}")
except Exception as e: print(f"  FAIL: {e}")

# Test 3: Tool calling — the critical agentic test
print("\n=== Tool Calling (Sonnet -> devstral) ===")
t0 = time.time()
try:
    r = post({
        "model":"claude-sonnet-4-6","max_tokens":200,"stream":False,
        "system":"You are a helpful assistant. Use the provided tools when appropriate.",
        "messages":[{"role":"user","content":"What is the weather in Tokyo?"}],
        "tools":[{
            "name":"get_weather",
            "description":"Get current weather for a city",
            "input_schema":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}
        }]
    })
    print(f"  Response ({time.time()-t0:.1f}s):")
    print(f"  stop_reason: {r['stop_reason']}")
    for block in r['content']:
        if block['type'] == 'text': print(f"  text: {block['text'][:100]}")
        elif block['type'] == 'tool_use': print(f"  TOOL CALL: {block['name']}({json.dumps(block['input'])})")
    print(f"  ✅ Tool calling {'WORKS' if r['stop_reason']=='tool_use' else 'responded (no tool call)'}")
except Exception as e: print(f"  FAIL: {e}")

# Test 4: Haiku slot (qwen3.5)
print("\n=== Chat (Haiku -> qwen3.5) ===")
t0 = time.time()
try:
    r = post({"model":"claude-haiku-4-5-20251001","max_tokens":30,"stream":False,
              "messages":[{"role":"user","content":"What is 2+2?"}]})
    print(f"  OK ({time.time()-t0:.1f}s): {r['content'][0]['text'][:80]}")
except Exception as e: print(f"  FAIL: {e}")

print("\n=== Done ===")
