# NIM Bridge — Setup Guide

> **What is this?** A local translator that lets you use Claude Code (the CLI tool)
> with free AI models from NVIDIA, Google Gemini, and Ollama — instead of paying
> for Anthropic's API. It runs on your own computer and pretends to be the
> Anthropic API so Claude Code doesn't know the difference.

---

## How It Works (The Simple Version)

```
Claude Code  →  sends request to localhost:4000  →  NIM Bridge
                                                       ↓
                                               Translates the request
                                                       ↓
                                         Sends it to NVIDIA / Gemini / Ollama
                                                       ↓
                                               Gets the response back
                                                       ↓
                                         Translates it back to Claude format
                                                       ↓
Claude Code  ←  receives response  ←←←←←←←←←←←  NIM Bridge
```

Claude Code thinks it's talking to Anthropic. It's actually talking to whichever
free model you pick.

---

## Step 1 — Install What You Need

You need **Python 3.10+** and three packages. Open PowerShell and run:

```powershell
pip install fastapi uvicorn httpx
```

That's it for dependencies.

---

## Step 2 — Get Your API Keys

You need **at least one** of these (all are free tier):

### NVIDIA NIM Key (gives you 30+ models for free)
1. Go to [build.nvidia.com](https://build.nvidia.com)
2. Sign up / log in
3. Click any model → "Get API Key"
4. Copy the key (starts with `nvapi-...`)

### Google Gemini Key (optional — gives you Gemini models)
1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Click "Get API Key"
3. Copy it

### Ollama Cloud Key (optional — gives you Ollama-hosted models)
1. Go to [ollama.com](https://ollama.com)
2. Sign up and generate an API key

---

## Step 3 — Set Your Keys as Environment Variables

Open PowerShell and set your keys. **Do this every time you open a new terminal**
(or add it to your PowerShell profile so it's automatic):

```powershell
# Required — at least NVIDIA
$env:NVIDIA_API_KEY = "nvapi-your-key-here"

# Optional — add these if you have them
$env:GEMINI_API_KEY = "your-gemini-key-here"
$env:OLLAMA_API_KEY = "your-ollama-key-here"
```

> **Tip:** To make these permanent, add the lines above to your PowerShell
> profile. Run `notepad $PROFILE` to open it.

---

## Step 4 — Start the Bridge

In the same PowerShell window where you set your keys:

```powershell
cd "path\to\nim bridge for claude cli"
python server.py
```

You'll see a startup banner showing how many models are loaded. The bridge is
now running on `http://localhost:4000`.

**Quick check — is it running?**

```powershell
Invoke-RestMethod http://127.0.0.1:4000/health
# Should print: status = healthy
```

---

## Step 5 — Point Claude Code at the Bridge

Open a **new** PowerShell window (keep the bridge running in the first one) and
tell Claude Code to use your local bridge instead of Anthropic:

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4000"
$env:ANTHROPIC_API_KEY = "sk-anything"

claude
```

That's it. Claude Code will now talk to your bridge, which routes everything
to the free models.

> **Note:** The `ANTHROPIC_API_KEY` value doesn't matter — the bridge ignores it.
> But Claude Code requires it to be set, so just put any string.

---

## Which Models Are You Actually Using?

When Claude Code launches, it shows a model picker. Here's what each "Claude"
slot actually maps to:

| What Claude Code Shows | What Actually Runs | Speed |
|---|---|---|
| `claude-opus-4-6` | NVIDIA Nemotron Super 120B | ~1.0s |
| `claude-sonnet-4-6` | Gemini Antigravity Preview | varies |
| `claude-haiku-4-5-20251001` | Gemini 3.5 Flash | fast |
| `claude-sonnet-4-5-20250514` | Qwen 3.5 397B (NIM) | ~5.0s |
| `claude-sonnet-4-20250514` | Mistral Large 675B (NIM) | ~3.1s |
| `claude-opus-4-20250514` | Llama 3.3 70B (NIM) | ~1.0s |
| `claude-3-5-sonnet-20241022` | Qwen 3.5 122B (NIM) | ~1.0s |
| `claude-3-5-haiku-20241022` | Nemotron Super 49B (NIM) | ~1.2s |
| `claude-3-opus-20240229` | Nemotron Super 120B (NIM) | ~1.0s |

You can also pick specific models using the `/model` command inside Claude Code:

```
/model claude-nim-qwen3-5-397b        # Big Qwen model
/model claude-nim-mistral-large-675b   # Mistral's flagship
/model claude-gemini-2-5-flash         # Google's fast model
/model claude-ollama-deepseek-v3-2     # DeepSeek via Ollama
```

---

## Tool Calling (Why This Bridge Exists)

The whole point of this bridge is to make **tool calling work** with non-Anthropic
models. Claude Code uses tools constantly — reading files, running commands,
searching code, etc.

The bridge handles all the messy translation between Claude's tool format and
whatever the backend model expects. It also:

- **Retries automatically** if a model gives a bad response
- **Falls back to other models** if one is down or rate-limited
- **Fixes common model quirks** (like Llama returning tool calls as plain text,
  or Qwen including `<think>` blocks)
- **Preserves MCP tool names** through the translation round-trip

You don't need to configure any of this — it just works.

---

## Troubleshooting

### "Set NVIDIA_API_KEY environment variable"
You forgot to set the key. Run `$env:NVIDIA_API_KEY = "nvapi-..."` before
starting the bridge.

### Claude Code says "connection refused"
The bridge isn't running. Make sure `python server.py` is running in another
terminal.

### Models return errors / 403
Your NVIDIA key might only have "list models" permission. Go back to
build.nvidia.com and generate a new key with chat completion access.

### Gemini models return 401
You didn't set `$env:GEMINI_API_KEY`. Either set it or stick to NIM models.

### Responses are slow
Some big models (397B, 675B, 550B) are slow. Use the Haiku slot or pick a
smaller model like `claude-nim-llama-3-3-70b` for speed.

---

## Optional Configuration

These environment variables let you tweak behavior (all have sensible defaults):

| Variable | Default | What It Does |
|---|---|---|
| `NIM_PORT` | `4000` | Port the bridge listens on |
| `NIM_BRIDGE_EXPOSE_ADVANCED_MODELS` | `true` | Show all models in the picker (set `false` to only show the best ones) |
| `NIM_BRIDGE_DEBUG_LOGS` | `false` | Save request/response JSON for debugging |
| `STRIP_THINKING` | `true` | Hide model "thinking" text (Qwen/Nemotron reasoning) |
| `NIM_ENABLE_GEMINI_FALLBACK` | `false` | Auto-retry with different Gemini models on failure |

---

## Running Tests

To check that the code itself is correct (no network needed):

```powershell
python -m unittest -v test_gemini_tool_translation
```

To check that live models work through the bridge (bridge must be running):

```powershell
python verify_gemini_agents.py
```

---

## What's in This Folder

```
server.py                        The bridge — this is the only file that matters
nim-start.ps1                    PowerShell helper to load bridge commands
test_gemini_tool_translation.py  Automated tests for the translation logic
test_anthropic_endpoint.py       Test script for the /v1/messages endpoint
test_api_key.py                  Quick test to verify your NVIDIA key works
test_bridge.py                   End-to-end bridge test (chat + tools)
test_opus.py                     Test for the Opus model slot
verify_gemini_agents.py          Live Gemini tool-calling verification
README.md                        This file
```

---

## TL;DR — The Fastest Setup

```powershell
# 1. Install
pip install fastapi uvicorn httpx

# 2. Set your key
$env:NVIDIA_API_KEY = "nvapi-your-key"

# 3. Start the bridge
python server.py

# 4. In another terminal, use Claude Code
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4000"
$env:ANTHROPIC_API_KEY = "sk-anything"
claude
```

Done. You're using 30+ AI models for free.
