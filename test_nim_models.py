import json
import urllib.request
import urllib.error

import os
API_KEY = os.environ.get("NVIDIA_API_KEY", "")
MODELS_URL = "https://integrate.api.nvidia.com/v1/models"
CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

req = urllib.request.Request(MODELS_URL, headers={"Authorization": f"Bearer {API_KEY}"})
try:
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode("utf-8"))
except Exception as e:
    print("Failed to fetch models:", e)
    exit(1)

models = [m["id"] for m in data.get("data", [])]

keywords = ["kimi", "nemotron", "mistral", "qwen", "deepseek", "glm", "minimax"]
selected_models = []

for kw in keywords:
    matches = [m for m in models if kw.lower() in m.lower()]
    if matches:
        print(f"--- Found models for {kw} ---")
        for m in matches:
            print("  ", m)
            selected_models.append(m)

print(f"\nTotal selected models to test: {len(selected_models)}")

successes = []
failures = []

for model in selected_models:
    print(f"Testing model: {model}...")
    req_data = {
        "model": model,
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 10
    }
    
    req = urllib.request.Request(
        CHAT_URL, 
        data=json.dumps(req_data).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
    )
    
    try:
        with urllib.request.urlopen(req) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            print(f"  [OK] Reply: {res_data['choices'][0]['message']['content'].strip()}")
            successes.append(model)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8")
        print(f"  [ERROR] {e.code}: {body}")
        failures.append((model, e.code))
    except Exception as e:
        print(f"  [ERROR] {e}")
        failures.append((model, str(e)))

print("\n--- Summary ---")
print(f"Successful ({len(successes)}): {', '.join(successes)}")
print(f"Failed ({len(failures)}): {failures}")

with open("successful_models.json", "w") as f:
    json.dump(successes, f)
