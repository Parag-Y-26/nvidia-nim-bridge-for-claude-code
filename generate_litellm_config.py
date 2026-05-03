 import json
import yaml
import urllib.request

import os
API_KEY = os.environ.get("NVIDIA_API_KEY", "")
if not API_KEY:
    raise RuntimeError("Set NVIDIA_API_KEY environment variable before running.")
MODELS_URL = "https://integrate.api.nvidia.com/v1/models"

print("Fetching model list from NVIDIA NIM...")
req = urllib.request.Request(MODELS_URL, headers={"Authorization": f"Bearer {API_KEY}"})
with urllib.request.urlopen(req) as response:
    data = json.loads(response.read().decode("utf-8"))

all_models = [m["id"] for m in data.get("data", [])]
print(f"Total models available: {len(all_models)}")

# Filter for chat/instruct models — skip embed, reward, safety, parse
skip_keywords = ["embed", "reward", "safety", "parse", "content-safety"]

keywords = ["kimi", "nemotron", "mistral", "qwen", "deepseek", "glm", "minimax"]
selected_models = []

for kw in keywords:
    matches = [m for m in all_models if kw.lower() in m.lower()
               and not any(sk in m.lower() for sk in skip_keywords)]
    for m in matches:
        if m not in selected_models:
            selected_models.append(m)

print(f"\nSelected {len(selected_models)} chat models:")
for m in selected_models:
    print(f"  {m}")

# Build LiteLLM config using nvidia_nim/ provider prefix
config = {
    "model_list": [],
    "litellm_settings": {
        "drop_params": True,
        "set_verbose": False
    }
}

# Add each model with a short alias
for m in selected_models:
    short_name = m.split("/")[-1]
    config["model_list"].append({
        "model_name": short_name,
        "litellm_params": {
            "model": f"nvidia_nim/{m}",
            "api_key": "os.environ/NVIDIA_API_KEY",
            "api_base": "https://integrate.api.nvidia.com/v1",
            "drop_params": True
        }
    })

# Claude CLI slot mappings — use confirmed-working models
claude_slots = {
    "claude-opus-4-6":            "nvidia/llama-3.1-nemotron-ultra-253b-v1",
    "claude-sonnet-4-6":          "mistralai/devstral-2-123b-instruct-2512",
    "claude-haiku-4-5-20251001":  "qwen/qwen2.5-coder-32b-instruct",
}

for slot, nim_model in claude_slots.items():
    config["model_list"].append({
        "model_name": slot,
        "litellm_params": {
            "model": f"nvidia_nim/{nim_model}",
            "api_key": "os.environ/NVIDIA_API_KEY",
            "api_base": "https://integrate.api.nvidia.com/v1",
            "drop_params": True
        }
    })

out_path = "litellm_nim.yaml"
with open(out_path, "w", encoding="utf-8") as f:
    yaml.dump(config, f, sort_keys=False, allow_unicode=True)

print(f"\nGenerated {out_path} with {len(config['model_list'])} model entries (nvidia_nim/ provider).")
print("Claude CLI slots:")
for slot, model in claude_slots.items():
    print(f"  {slot} -> {model}")
