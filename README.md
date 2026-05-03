# 🚀 NVIDIA NIM Bridge for Claude CLI

Run **51 free NVIDIA AI models** (DeepSeek, Kimi, Mistral, Qwen, Nemotron, GLM, MiniMax) inside [Claude CLI](https://docs.anthropic.com/en/docs/claude-code) — no Anthropic API key needed.

This bridge acts as a translator between Claude CLI and NVIDIA's free NIM API, letting you use powerful open-source models with Claude CLI's full agentic coding features (tool calling, file editing, command execution).

---

## 📋 What You Need

Before starting, make sure you have these installed on your computer:

| Requirement | How to check | How to install |
|---|---|---|
| **Python 3.9+** | `python --version` | [python.org/downloads](https://python.org/downloads) |
| **Claude CLI** | `claude --version` | `npm install -g @anthropic-ai/claude-code` |
| **NVIDIA NIM API Key** | — | Free at [build.nvidia.com](https://build.nvidia.com) → Sign up → API Key |

---

## 🛠️ Setup (One-Time, ~5 Minutes)

### Step 1: Clone the Repository

Open PowerShell and run:

```powershell
git clone https://github.com/YOUR-USERNAME/nim-bridge-for-claude-cli.git
cd nim-bridge-for-claude-cli
```

### Step 2: Install Python Dependencies

```powershell
pip install fastapi uvicorn httpx
```

That's it — just 3 packages.

### Step 3: Add Your NVIDIA API Key

Open the file `server.py` in any text editor. Find this line near the top:

```python
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY",
    "nvapi-YOUR-KEY-HERE")
```

Replace `nvapi-YOUR-KEY-HERE` with your actual NVIDIA NIM API key.

**Or** set it as an environment variable (recommended):

```powershell
$env:NVIDIA_API_KEY = "nvapi-your-actual-key-here"
```

### Step 4: Set Up PowerShell Shortcuts (Optional but Recommended)

Copy the contents of `profile_snippet.ps1` (below) into your PowerShell profile:

```powershell
notepad $PROFILE.CurrentUserAllHosts
```

Paste this into the file and save:

```powershell
# === NVIDIA NIM Bridge for Claude CLI ===
$env:NVIDIA_API_KEY = "nvapi-YOUR-KEY-HERE"   # <-- Replace with your key
$env:PYTHONIOENCODING = "utf-8"

# Change this path to where you cloned the repo
$NIM_SERVER = "C:\path\to\nim-bridge-for-claude-cli\server.py"
$NIM_PORT = 4000

function Start-NimProxy {
    Write-Host "Starting NIM Bridge proxy on port $NIM_PORT..." -ForegroundColor Cyan
    Start-Process powershell -ArgumentList `
        "-NoExit", "-Command", `
        "`$env:NVIDIA_API_KEY='$env:NVIDIA_API_KEY'; `$env:PYTHONIOENCODING='utf-8'; python '$NIM_SERVER'"
    Write-Host "Proxy window opened. Wait ~5 seconds, then run: claude-nim" -ForegroundColor Green
}

function claude-nim {
    $old_base = $env:ANTHROPIC_BASE_URL; $old_key = $env:ANTHROPIC_API_KEY
    $env:ANTHROPIC_BASE_URL = "http://localhost:$NIM_PORT"
    $env:ANTHROPIC_API_KEY  = "sk-1234"
    Write-Host "Claude CLI running via NIM Bridge (localhost:$NIM_PORT)" -ForegroundColor Yellow
    claude @args
    $env:ANTHROPIC_BASE_URL = $old_base; $env:ANTHROPIC_API_KEY = $old_key
}

Write-Host "NIM Bridge loaded. Commands: Start-NimProxy | claude-nim" -ForegroundColor Magenta
```

Then close and reopen your terminal.

---

## ▶️ How to Use (Every Time)

### 1. Start the Proxy

Open PowerShell and run:

```powershell
Start-NimProxy
```

This opens a new window running the bridge server. **Keep this window open.**

Wait about 5 seconds until you see:
```
Uvicorn running on http://0.0.0.0:4000
```

### 2. Start Claude CLI

In your **original** PowerShell window, run:

```powershell
claude-nim
```

That's it! You're now chatting with an AI model for **free** through Claude CLI.

### 3. Pick a Specific Model

Want to use a specific model? Add `--model`:

```powershell
claude-nim --model "deepseek-ai/deepseek-v4-flash"
```

---

## 📖 Without PowerShell Shortcuts

If you skipped Step 4, you can run everything manually:

**Terminal 1 — Start the proxy:**
```powershell
cd nim-bridge-for-claude-cli
$env:NVIDIA_API_KEY = "nvapi-your-key-here"
python server.py
```

**Terminal 2 — Start Claude CLI:**
```powershell
$env:ANTHROPIC_BASE_URL = "http://localhost:4000"
$env:ANTHROPIC_API_KEY  = "sk-1234"
claude
```

---

## 🎯 Default Model Slots

When you just run `claude-nim`, Claude CLI maps its 3 model slots to these NIM models:

| Claude CLI Slot | NIM Model | Speed |
|---|---|---|
| **Opus** (highest capability) | MiniMax M2.5 | ⚡ Fast |
| **Sonnet** (balanced) | Mistral Devstral 2 123B | ⚡ Fast |
| **Haiku** (fastest) | Qwen 3.5 122B | ⚡ Fast |

You can switch between them inside Claude CLI using the `/model` command.

---

## 📋 All 51 Available Models

### Kimi (Moonshot AI)
```powershell
claude-nim --model "moonshotai/kimi-k2-instruct"
claude-nim --model "moonshotai/kimi-k2-instruct-0905"
claude-nim --model "moonshotai/kimi-k2-thinking"
claude-nim --model "moonshotai/kimi-k2.6"
```

### Nemotron (NVIDIA)
```powershell
claude-nim --model "mistralai/mistral-nemotron"
claude-nim --model "nvidia/llama-3.1-nemotron-51b-instruct"
claude-nim --model "nvidia/llama-3.1-nemotron-70b-instruct"
claude-nim --model "nvidia/llama-3.1-nemotron-nano-8b-v1"
claude-nim --model "nvidia/llama-3.1-nemotron-nano-vl-8b-v1"
claude-nim --model "nvidia/llama-3.1-nemotron-ultra-253b-v1"
claude-nim --model "nvidia/llama-3.3-nemotron-super-49b-v1"
claude-nim --model "nvidia/llama-3.3-nemotron-super-49b-v1.5"
claude-nim --model "nvidia/nemotron-3-nano-30b-a3b"
claude-nim --model "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
claude-nim --model "nvidia/nemotron-3-super-120b-a12b"
claude-nim --model "nvidia/nemotron-4-340b-instruct"
claude-nim --model "nvidia/nemotron-mini-4b-instruct"
claude-nim --model "nvidia/nemotron-nano-12b-v2-vl"
claude-nim --model "nvidia/nemotron-nano-3-30b-a3b"
claude-nim --model "nvidia/nvidia-nemotron-nano-9b-v2"
```

### Mistral
```powershell
claude-nim --model "mistralai/codestral-22b-instruct-v0.1"
claude-nim --model "mistralai/devstral-2-123b-instruct-2512"
claude-nim --model "mistralai/magistral-small-2506"
claude-nim --model "mistralai/ministral-14b-instruct-2512"
claude-nim --model "mistralai/mistral-7b-instruct-v0.3"
claude-nim --model "mistralai/mistral-large"
claude-nim --model "mistralai/mistral-large-2-instruct"
claude-nim --model "mistralai/mistral-large-3-675b-instruct-2512"
claude-nim --model "mistralai/mistral-medium-3-instruct"
claude-nim --model "mistralai/mistral-medium-3.5-128b"
claude-nim --model "mistralai/mistral-small-4-119b-2603"
claude-nim --model "mistralai/mixtral-8x22b-instruct-v0.1"
claude-nim --model "mistralai/mixtral-8x22b-v0.1"
claude-nim --model "mistralai/mixtral-8x7b-instruct-v0.1"
claude-nim --model "nv-mistralai/mistral-nemo-12b-instruct"
claude-nim --model "nvidia/mistral-nemo-minitron-8b-8k-instruct"
```

### Qwen (Alibaba)
```powershell
claude-nim --model "qwen/qwen2.5-coder-32b-instruct"
claude-nim --model "qwen/qwen3-coder-480b-a35b-instruct"
claude-nim --model "qwen/qwen3-next-80b-a3b-instruct"
claude-nim --model "qwen/qwen3-next-80b-a3b-thinking"
claude-nim --model "qwen/qwen3.5-122b-a10b"
claude-nim --model "qwen/qwen3.5-397b-a17b"
```

### DeepSeek
```powershell
claude-nim --model "deepseek-ai/deepseek-coder-6.7b-instruct"
claude-nim --model "deepseek-ai/deepseek-v3.1-terminus"
claude-nim --model "deepseek-ai/deepseek-v3.2"
claude-nim --model "deepseek-ai/deepseek-v4-flash"
claude-nim --model "deepseek-ai/deepseek-v4-pro"
```

### GLM (Zhipu AI)
```powershell
claude-nim --model "z-ai/glm-5.1"
claude-nim --model "z-ai/glm4.7"
claude-nim --model "z-ai/glm5"
```

### MiniMax
```powershell
claude-nim --model "minimaxai/minimax-m2.5"
claude-nim --model "minimaxai/minimax-m2.7"
```

---

## ⚠️ Troubleshooting

### "ConnectionRefused" error
The proxy isn't running. Make sure you ran `Start-NimProxy` and the proxy window shows `Uvicorn running on http://0.0.0.0:4000`.

### "Auth conflict" warning
This is harmless. Claude CLI sees both its own key and the bridge key. Just ignore it.

### Model takes forever / times out
The NVIDIA NIM free tier gets busy. Try a different model — **devstral**, **qwen3.5**, and **minimax-m2.5** are usually the fastest.

### "Bridge Error: NoneType" message
Restart the proxy (`Stop` the proxy window → `Start-NimProxy` again). This happens when a model returns an unexpected response.

### Port 4000 already in use
Another process is using the port. Kill it:
```powershell
$p = Get-NetTCPConnection -LocalPort 4000 | Select -First 1 -Expand OwningProcess
Stop-Process -Id $p -Force
```
Then run `Start-NimProxy` again.

---

## 🏗️ How It Works

```
Claude CLI  →  NIM Bridge (localhost:4000)  →  NVIDIA NIM API (free)
              Translates between:
              Anthropic Messages API ←→ OpenAI Chat Completions API
              Including tool/function calling for agentic features
```

The bridge is a lightweight Python server (~400 lines) that:
1. Receives requests from Claude CLI in Anthropic's format
2. Translates them to OpenAI format (which NVIDIA NIM uses)
3. Forwards them to NVIDIA's servers
4. Translates the response back to Anthropic format
5. Returns it to Claude CLI

All processing happens locally. Your code and prompts go directly to NVIDIA — the bridge never stores anything.

---

## 📄 Files in This Repo

| File | What it does |
|---|---|
| `server.py` | The main bridge server — this is the core |
| `model_commands.txt` | Quick-reference list of all model commands |
| `test_bridge.py` | Tests to verify the bridge is working |
| `test_availability.py` | Tests which models are currently responding |
| `README.md` | This file |

---

## 📝 License

MIT — Use however you want.
