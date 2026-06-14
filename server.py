"""
NVIDIA NIM Bridge for Claude CLI â€” with full tool calling support.
Translates Anthropic Messages API <-> OpenAI Chat Completions API.
Supports NIM (NVIDIA) and Ollama Cloud backends.
"""
import os, json, uuid, time, traceback, asyncio
from collections import OrderedDict
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn

# --- Config ---------------------------------------------------------------
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
if not NVIDIA_API_KEY:
    raise RuntimeError("Set NVIDIA_API_KEY environment variable before running the bridge.")
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "")
OLLAMA_BASE_URL = "https://api.ollama.com"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
PORT = int(os.environ.get("NIM_PORT", 4000))
TIMEOUT = 300
MAX_RETRIES = 3
RETRY_BASE_DELAY = 1.0  # seconds, doubles each retry
RETRIABLE_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
DEBUG_REQUEST_LOGS = os.environ.get("NIM_BRIDGE_DEBUG_LOGS", "false").lower() == "true"
DEBUG_LOG_DIR = os.environ.get("NIM_BRIDGE_DEBUG_LOG_DIR", os.getcwd())

def write_debug_json(filename: str, payload):
    if not DEBUG_REQUEST_LOGS:
        return
    try:
        os.makedirs(DEBUG_LOG_DIR, exist_ok=True)
        log_path = os.path.join(DEBUG_LOG_DIR, filename)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    except Exception as log_ex:
        print(f"  [Log Error] Failed to log {filename}: {log_ex}")

# --- Shared HTTP Client ---
_shared_client: httpx.AsyncClient | None = None

def get_shared_client() -> httpx.AsyncClient:
    """Get or create a shared httpx client with connection pooling."""
    global _shared_client
    if _shared_client is None or _shared_client.is_closed:
        _shared_client = httpx.AsyncClient(
            timeout=TIMEOUT,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10, keepalive_expiry=60),
        )
    return _shared_client

RETRIABLE_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
    OSError,
)

# ===========================================================================
# Model Aliases & Registry -- LIVE TESTED 2026-06-01
# NIM: 23 tool-calling + 13 chat-only = 36 verified models
# Ollama Cloud: 20 models (claude-ollama-* prefix)
# ===========================================================================

MODEL_ALIASES = {
    # === 9 Claude Desktop Slots ===
    # Slots 1-3: Original (unchanged). Slots 4-9: Best NIM tool-calling models (tested 2026-06-14).
    "claude-opus-4-6":           "nvidia/nemotron-3-super-120b-a12b",         # Slot 1: Nemotron Super 120B (NIM, 1.0s)
    "claude-sonnet-4-6":         "gemini::antigravity-preview-05-2026",       # Slot 2: Gemini Antigravity (unchanged)
    "claude-haiku-4-5-20251001": "gemini::gemini-3.5-flash",                  # Slot 3: Gemini 3.5 Flash (unchanged)
    "claude-sonnet-4-5-20250514": "qwen/qwen3.5-397b-a17b",                  # Slot 4: Qwen 3.5 397B (NIM, 5.0s)
    "claude-sonnet-4-20250514":  "mistralai/mistral-large-3-675b-instruct-2512", # Slot 5: Mistral Large 675B (NIM, 3.1s)
    "claude-opus-4-20250514":    "meta/llama-3.3-70b-instruct",              # Slot 6: Llama 3.3 70B (NIM, 1.0s)
    "claude-3-5-sonnet-20241022": "qwen/qwen3.5-122b-a10b",                  # Slot 7: Qwen 3.5 122B (NIM, 1.0s)
    "claude-3-5-haiku-20241022": "nvidia/llama-3.3-nemotron-super-49b-v1",   # Slot 8: Nemotron Super 49B (NIM, 1.2s)
    "claude-3-opus-20240229":    "nvidia/nemotron-3-super-120b-a12b",        # Slot 9: Nemotron Super 120B alt (NIM, 1.0s)

    # -- NIM TIER 1: Tool-Calling Models (23 verified) --
    # Best models first (these appear in positions 4+ in Claude Desktop picker)
    "claude-nim-nvidia-nemotron-ultra-550b":    "nvidia/nemotron-3-ultra-550b-a55b",
    "claude-nim-nvidia-nemotron-super-49b":     "nvidia/llama-3.3-nemotron-super-49b-v1",
    "claude-nim-nvidia-nemotron-super-120b":    "nvidia/nemotron-3-super-120b-a12b",
    "claude-nim-mistral-large-675b":            "mistralai/mistral-large-3-675b-instruct-2512",
    "claude-nim-qwen3-5-397b":                  "qwen/qwen3.5-397b-a17b",
    "claude-nim-qwen3-5-122b":                  "qwen/qwen3.5-122b-a10b",
    "claude-nim-deepseek-v4-pro":               "deepseek-ai/deepseek-v4-pro",
    "claude-nim-qwen3-next-80b":                "qwen/qwen3-next-80b-a3b-instruct",
    "claude-nim-mistral-small-119b":            "mistralai/mistral-small-4-119b-2603",
    "claude-nim-gpt-oss-120b":                  "openai/gpt-oss-120b",
    "claude-nim-llama-3-3-70b":                 "meta/llama-3.3-70b-instruct",
    "claude-nim-llama-3-1-70b":                 "meta/llama-3.1-70b-instruct",
    "claude-nim-mistral-nemotron":              "mistralai/mistral-nemotron",
    "claude-nim-llama-4-maverick":              "meta/llama-4-maverick-17b-128e-instruct",
    "claude-nim-nvidia-nemotron-omni-30b":      "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "claude-nim-nvidia-nemotron-nano-30b":      "nvidia/nemotron-3-nano-30b-a3b",
    "claude-nim-seed-oss-36b":                  "bytedance/seed-oss-36b-instruct",
    "claude-nim-ministral-14b":                 "mistralai/ministral-14b-instruct-2512",
    "claude-nim-nemotron-nano-12b-vl":          "nvidia/nemotron-nano-12b-v2-vl",
    "claude-nim-step-3-7-flash":                "stepfun-ai/step-3.7-flash",
    "claude-nim-llama-3-2-11b-vision":          "meta/llama-3.2-11b-vision-instruct",
    "claude-nim-llama-3-1-8b":                  "meta/llama-3.1-8b-instruct",
    "claude-nim-nvidia-nemotron-nano-8b":       "nvidia/llama-3.1-nemotron-nano-8b-v1",
    "claude-nim-nvidia-ising-calibration":      "nvidia/llama-3.3-nemotron-super-49b-v1", # Remapped to Super 49B
    "claude-nim-nemotron-mini-4b":              "nvidia/nemotron-mini-4b-instruct",

    # -- NIM TIER 2: Chat-Only Models (13 verified) --
    "claude-nim-deepseek-v4-flash":             "deepseek-ai/deepseek-v4-flash",
    "claude-nim-riva-translate-4b-1":           "mistralai/mistral-small-4-119b-2603",    # Remapped to Mistral Small 119B
    "claude-nim-gliner-pii":                    "qwen/qwen3.5-397b-a17b",                  # Remapped to Qwen 3.5 397B
    "claude-nim-nvidia-nemotron-nano-vl-8b":    "nvidia/llama-3.1-nemotron-nano-vl-8b-v1",
    "claude-nim-stockmark-100b":                "meta/llama-3.3-70b-instruct",            # Remapped to Llama 3.3 70B
    "claude-nim-llama-3-2-3b":                  "meta/llama-3.2-3b-instruct",
    "claude-nim-solar-10-7b":                   "upstage/solar-10.7b-instruct",
    "claude-nim-dracarys-70b":                  "nvidia/llama-3.3-nemotron-super-49b-v1", # Remapped to Super 49B
    "claude-nim-gemma-3n-e4b":                  "google/gemma-3n-e4b-it",
    "claude-nim-gemma-3n-e2b":                  "google/gemma-3n-e2b-it",
    "claude-nim-mistral-7b":                    "mistralai/mistral-7b-instruct-v0.3",
    "claude-nim-sarvam-m":                      "mistralai/mistral-small-4-119b-2603",    # Remapped to Mistral Small 119B
    "claude-nim-mixtral-8x7b":                  "mistralai/mixtral-8x7b-instruct-v0.1",

    # == Ollama Cloud Models (20 models) ==
    "claude-ollama-minimax-m2-5":               "ollama::minimax-m2.5",
    "claude-ollama-ministral-3-3b":             "ollama::ministral-3:3b",
    "claude-ollama-ministral-3-14b":            "ollama::ministral-3:14b",
    "claude-ollama-gemma3-4b":                  "ollama::gemma3:4b",
    "claude-ollama-minimax-m2":                 "ollama::minimax-m2",
    "claude-ollama-ministral-3-8b":             "ollama::ministral-3:8b",
    "claude-ollama-deepseek-v3-2":              "ollama::deepseek-v3.2",
    "claude-ollama-deepseek-v4-flash":          "ollama::deepseek-v4-flash",
    "claude-ollama-gpt-oss-20b":                "ollama::gpt-oss:20b",
    "claude-ollama-devstral-small-2-24b":       "ollama::devstral-small-2:24b",
    "claude-ollama-gemma3-27b":                 "ollama::gemma3:27b",
    "claude-ollama-glm-4-6":                    "ollama::glm-4.6",
    "claude-ollama-gemma4-31b":                 "ollama::gemma4:31b",
    "claude-ollama-minimax-m2-7":               "ollama::minimax-m2.7",
    "claude-ollama-gemma3-12b":                 "ollama::gemma3:12b",
    "claude-ollama-nemotron-3-nano-30b":        "ollama::nemotron-3-nano:30b",
    "claude-ollama-gemini-3-flash-preview":     "ollama::gemini-3-flash-preview",
    "claude-ollama-rnj-1-8b":                   "ollama::rnj-1:8b",
    "claude-ollama-glm-4-7":                    "ollama::glm-4.7",
    "claude-ollama-minimax-m2-1":               "ollama::minimax-m2.1",

    # == Google Gemini Models (claude-gemini-* prefix) ==
    "claude-gemini-2-5-flash":                  "gemini::gemini-2.5-flash",
    "claude-gemini-2-5-pro":                    "gemini::gemini-2.5-pro",
    "claude-gemini-2-0-flash":                  "gemini::gemini-2.0-flash",
    "claude-gemini-2-0-flash-lite":             "gemini::gemini-2.0-flash-lite",
    "claude-gemini-2-5-flash-lite":             "gemini::gemini-2.5-flash-lite",
    "claude-gemini-3-pro-preview":              "gemini::gemini-3-pro-preview",
    "claude-gemini-3-flash-preview":            "gemini::gemini-3-flash-preview",
    "claude-gemini-3-1-pro-preview":            "gemini::gemini-3.1-pro-preview",
    "claude-gemini-3-1-flash-lite":             "gemini::gemini-3.1-flash-lite",
    "claude-gemini-3-5-flash":                  "gemini::gemini-3.5-flash",
    "claude-gemini-flash-latest":               "gemini::gemini-flash-latest",
    "claude-gemini-pro-latest":                 "gemini::gemini-pro-latest",
    "claude-gemini-gemma-4-26b":                "gemini::gemma-4-26b-a4b-it",
    "claude-gemini-gemma-4-31b":                "gemini::gemma-4-31b-it",
    "claude-gemini-antigravity":                "gemini::antigravity-preview-05-2026",
    "claude-gemini-deep-research-max":          "gemini::deep-research-max-preview-04-2026",
    "claude-gemini-deep-research":              "gemini::deep-research-preview-04-2026",
    "claude-gemini-deep-research-pro":          "gemini::deep-research-pro-preview-12-2025",
}

NIM_TO_CLAUDE_ALIAS = {v: k for k, v in MODEL_ALIASES.items()}

# -- NIM Model Lists --
_NIM_CHAT_ONLY_SET = {
    "deepseek-ai/deepseek-v4-flash", "nvidia/riva-translate-4b-instruct-v1.1",
    "nvidia/gliner-pii", "nvidia/llama-3.1-nemotron-nano-vl-8b-v1",
    "stockmark/stockmark-2-100b-instruct", "meta/llama-3.2-3b-instruct",
    "upstage/solar-10.7b-instruct", "abacusai/dracarys-llama-3.1-70b-instruct",
    "google/gemma-3n-e4b-it", "google/gemma-3n-e2b-it",
    "mistralai/mistral-7b-instruct-v0.3", "sarvamai/sarvam-m",
    "mistralai/mixtral-8x7b-instruct-v0.1",
}
PRIMARY_TOOL_MODELS = [
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "mistralai/mistral-large-3-675b-instruct-2512",
    "qwen/qwen3.5-397b-a17b",
    "qwen/qwen3.5-122b-a10b",
    "openai/gpt-oss-120b",
]
SECONDARY_TOOL_MODELS = [
    "deepseek-ai/deepseek-v4-pro",
    "qwen/qwen3-next-80b-a3b-instruct",
    "mistralai/mistral-small-4-119b-2603",
    "mistralai/mistral-nemotron",
    "meta/llama-3.3-70b-instruct",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nvidia/nemotron-3-ultra-550b-a55b",
]
TOOL_CALLING_MODELS = PRIMARY_TOOL_MODELS + SECONDARY_TOOL_MODELS
TOOL_CALLING_MODEL_SET = set(TOOL_CALLING_MODELS)
TOOL_CALLING_ALIASES = [
    "claude-nim-nvidia-nemotron-super-120b",
    "claude-nim-nvidia-nemotron-super-49b",
    "claude-nim-mistral-large-675b",
    "claude-nim-qwen3-5-397b",
    "claude-nim-qwen3-5-122b",
    "claude-nim-gpt-oss-120b",
    "claude-nim-deepseek-v4-pro",
    "claude-nim-qwen3-next-80b",
    "claude-nim-mistral-small-119b",
    "claude-nim-mistral-nemotron",
    "claude-nim-llama-3-3-70b",
    "claude-nim-nvidia-nemotron-omni-30b",
    "claude-nim-nvidia-nemotron-ultra-550b",
]
CHAT_ONLY_MODELS = list(_NIM_CHAT_ONLY_SET)
CHAT_ONLY_ALIASES = [k for k, v in MODEL_ALIASES.items()
    if k.startswith("claude-nim-") and v in _NIM_CHAT_ONLY_SET]
NIM_MODELS = TOOL_CALLING_MODELS + CHAT_ONLY_MODELS

# -- Ollama Cloud Model Lists --
OLLAMA_MODELS = [v[8:] for k, v in MODEL_ALIASES.items() if v.startswith("ollama::")]
OLLAMA_ALIASES = [k for k in MODEL_ALIASES if k.startswith("claude-ollama-")]
OLLAMA_MODEL_SET = set(f"ollama::{m}" for m in OLLAMA_MODELS)

def is_ollama_model(resolved: str) -> bool:
    return resolved.startswith("ollama::")

def get_ollama_model_name(resolved: str) -> str:
    return resolved[8:] if resolved.startswith("ollama::") else resolved

# -- Gemini Model Lists --
GEMINI_ALIASES = [k for k in MODEL_ALIASES if k.startswith("claude-gemini-")]
GEMINI_MODEL_SET = set(v for k, v in MODEL_ALIASES.items() if v.startswith("gemini::"))

# -- Gemini Tool Call State --
GEMINI_TOOL_CALL_TTL_SECONDS = int(os.environ.get("GEMINI_TOOL_CALL_TTL_SECONDS", "1800"))
GEMINI_TOOL_CALL_MAX_SIZE = int(os.environ.get("GEMINI_TOOL_CALL_MAX_SIZE", "4096"))
GEMINI_TOOL_CALL_STATE = OrderedDict()
GEMINI_TOOL_CALL_ALIASES = {}

def is_gemini_model(resolved: str) -> bool:
    return resolved.startswith("gemini::")

def get_gemini_model_name(resolved: str) -> str:
    return resolved[8:] if resolved.startswith("gemini::") else resolved

def clean_schema_for_gemini(schema):
    if not isinstance(schema, dict):
        return schema
    
    cleaned = {}
    
    # 1. Type conversion & Nullable check
    raw_type = schema.get("type")
    if raw_type is not None:
        if isinstance(raw_type, list):
            non_null_types = [t for t in raw_type if t != "null"]
            if non_null_types:
                cleaned["type"] = str(non_null_types[0]).upper()
            if "null" in raw_type or any(t == "null" for t in raw_type):
                cleaned["nullable"] = True
        else:
            cleaned["type"] = str(raw_type).upper()
            
    # 2. Nullable explicit check
    if "nullable" in schema:
        cleaned["nullable"] = bool(schema["nullable"])
        
    # 3. Format, Description
    if "format" in schema:
        cleaned["format"] = str(schema["format"])
    if "description" in schema:
        cleaned["description"] = str(schema["description"])
        
    # 4. Enum
    if "enum" in schema:
        cleaned["enum"] = [str(x) for x in schema["enum"]]
        
    # 5. Items (for ARRAY)
    if "items" in schema:
        cleaned["items"] = clean_schema_for_gemini(schema["items"])
        
    # 6. Properties (for OBJECT)
    if "properties" in schema and isinstance(schema["properties"], dict):
        cleaned_props = {}
        for k, v in schema["properties"].items():
            cleaned_props[k] = clean_schema_for_gemini(v)
        cleaned["properties"] = cleaned_props
        
    # 7. Required (for OBJECT)
    if "required" in schema and isinstance(schema["required"], list):
        cleaned["required"] = [str(x) for x in schema["required"]]
        
    # Infer type if missing
    if "type" not in cleaned:
        if "properties" in cleaned:
            cleaned["type"] = "OBJECT"
        elif "items" in cleaned:
            cleaned["type"] = "ARRAY"
            
    return cleaned

# -- Display names (auto-generated) --
MODEL_DISPLAY = {
    "claude-opus-4-6": "Gemini 2.5 Flash (Opus slot)",
    "claude-sonnet-4-6": "Ollama MiniMax M2.5 (Sonnet slot)",
    "claude-haiku-4-5-20251001": "Gemini 2.5 Flash (Haiku slot)",
}
for _a in TOOL_CALLING_ALIASES:
    MODEL_DISPLAY[_a] = "[NIM T] " + _a.replace("claude-nim-", "")
for _a in CHAT_ONLY_ALIASES:
    MODEL_DISPLAY[_a] = "[NIM C] " + _a.replace("claude-nim-", "")
for _a in OLLAMA_ALIASES:
    MODEL_DISPLAY[_a] = "[OLLAMA] " + _a.replace("claude-ollama-", "")
for _a in GEMINI_ALIASES:
    MODEL_DISPLAY[_a] = "[GEMINI] " + _a.replace("claude-gemini-", "")
MODEL_DISPLAY["claude-nim-nvidia-nemotron-omni-30b"] = "[NIM T] nvidia-nemotron-omni-30b (omni/tool)"
MODEL_DISPLAY["claude-nim-nvidia-nemotron-ultra-550b"] = "[NIM T] nvidia-nemotron-ultra-550b (slow/free endpoint)"

TOOL_FALLBACK_CHAIN = TOOL_CALLING_MODELS
FAST_TOOL_FALLBACK_CHAIN = [
    "qwen/qwen3.5-122b-a10b",
    "mistralai/mistral-small-4-119b-2603",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "openai/gpt-oss-120b",
    "qwen/qwen3-next-80b-a3b-instruct",
]
CHAT_FALLBACK_CHAIN = [
    "deepseek-ai/deepseek-v4-flash",
    "meta/llama-3.2-3b-instruct",
    "mistralai/mistral-7b-instruct-v0.3",
]
GEMINI_FALLBACK_ENABLED = os.environ.get("NIM_ENABLE_GEMINI_FALLBACK", "false").lower() == "true"
GEMINI_FALLBACK_CHAIN = ["gemini-3.1-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"]
FALLBACK_MODELS = ["mistralai/mistral-nemotron", "mistralai/mistral-large-3-675b-instruct-2512"]
BEST_MODELS = TOOL_CALLING_MODELS

CIRCUIT_BREAKER_FAILURE_THRESHOLD = int(os.environ.get("NIM_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "3"))
CIRCUIT_BREAKER_COOLDOWN_SECONDS = int(os.environ.get("NIM_CIRCUIT_BREAKER_COOLDOWN_SECONDS", "120"))
MODEL_HEALTH = {}
_CIRCUIT_BREAKER_REASONS = {"429", "5xx", "malformed_tool_call", "blank_tool_name", "schema_failure"}

def resolve_model(name): return MODEL_ALIASES.get(name, name)

def model_supports_tools(model: str) -> bool:
    resolved = resolve_model(model)
    if is_gemini_model(resolved) or is_ollama_model(resolved):
        return True
    return resolved in TOOL_CALLING_MODEL_SET

def model_supports_streaming(model: str) -> bool:
    resolved = resolve_model(model)
    if is_gemini_model(resolved) or is_ollama_model(resolved):
        return True
    return resolved not in CHAT_ONLY_MODELS

def record_model_success(model: str):
    MODEL_HEALTH.pop(resolve_model(model), None)

def record_model_failure(model: str, reason: str, now: float | None = None):
    resolved = resolve_model(model)
    reason_key = "5xx" if str(reason).startswith("5") else str(reason)
    if reason_key not in _CIRCUIT_BREAKER_REASONS:
        return
    now = time.time() if now is None else now
    state = MODEL_HEALTH.setdefault(resolved, {"failures": 0, "unhealthy_until": 0, "last_reason": None})
    state["failures"] = int(state.get("failures", 0)) + 1
    state["last_reason"] = reason_key
    if state["failures"] >= CIRCUIT_BREAKER_FAILURE_THRESHOLD:
        state["unhealthy_until"] = now + CIRCUIT_BREAKER_COOLDOWN_SECONDS

def is_model_unhealthy(model: str, now: float | None = None) -> bool:
    resolved = resolve_model(model)
    state = MODEL_HEALTH.get(resolved)
    if not state:
        return False
    now = time.time() if now is None else now
    unhealthy_until = float(state.get("unhealthy_until", 0) or 0)
    if unhealthy_until <= now:
        MODEL_HEALTH.pop(resolved, None)
        return False
    return True

def build_fallback_chain(initial_model: str, route: str = "tool", prefer_fast: bool = False, now: float | None = None) -> list[str]:
    resolved = resolve_model(initial_model)
    if route == "gemini":
        base = [get_gemini_model_name(resolved) if is_gemini_model(resolved) else resolved]
        if GEMINI_FALLBACK_ENABLED:
            base.extend(m for m in GEMINI_FALLBACK_CHAIN if m not in base)
    elif route == "chat":
        base = [resolved] + [m for m in CHAT_FALLBACK_CHAIN if m != resolved]
    else:
        chain = FAST_TOOL_FALLBACK_CHAIN if prefer_fast else TOOL_FALLBACK_CHAIN
        base = [resolved] + [m for m in chain if m != resolved]

    filtered = []
    for model_name in base:
        if is_model_unhealthy(model_name, now=now):
            continue
        if route == "tool" and not model_supports_tools(model_name):
            continue
        if model_name not in filtered:
            filtered.append(model_name)
    return filtered


# â”€â”€â”€ Safe accessor helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def safe_get(obj, key, default=None):
    """Safely get a key from a dict-like object, returning default if obj is None."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return default

def safe_dict(obj):
    """Ensure obj is a dict, return empty dict if None or not a dict."""
    if isinstance(obj, dict):
        return obj
    return {}

# â”€â”€â”€ Anthropic â†’ OpenAI translation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def flatten_content(content):
    """Convert Anthropic content blocks to plain string."""
    if content is None: return ""
    if isinstance(content, str): return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if b is None: continue
            if isinstance(b, dict):
                if b.get("type") == "text": parts.append(b.get("text",""))
                elif b.get("type") == "tool_result":
                    tc = b.get("content","")
                    if isinstance(tc, list):
                        parts.append("\n".join(
                            safe_get(x, "text", "")
                            for x in tc if isinstance(x, dict) and safe_get(x, "type") == "text"
                        ))
                    elif isinstance(tc, str): parts.append(tc)
                    elif tc is None: parts.append("")
                elif b.get("type") == "tool_use":
                    parts.append(f'[Tool: {b.get("name","")}({json.dumps(b.get("input",{}))})]')
            elif isinstance(b, str): parts.append(b)
        return "\n".join(parts)
    return str(content)

# â”€â”€â”€ Tool Name Sanitization (NIM-safe: a-zA-Z0-9_- max 64 chars) â”€â”€â”€â”€â”€â”€â”€â”€â”€
import re as _re
import hashlib as _hashlib

_NIM_MAX_TOOL_NAME_LEN = 64
_SAFE_TOOL_NAME_RE = _re.compile(r'[^a-zA-Z0-9_-]')

def sanitize_tool_name(name: str) -> str:
    """Make a tool name NIM-safe: only [a-zA-Z0-9_-], max 64 chars.
    Colons are replaced with double underscores.  Any other illegal char
    becomes an underscore.  If the result exceeds 64 chars it is
    truncated and a short hash suffix is appended for uniqueness."""
    if not name:
        return name
    # Step 1: Replace colons with double underscores (legacy compat)
    out = name.replace(":", "__")
    # Step 2: Replace any remaining illegal characters with underscore
    out = _SAFE_TOOL_NAME_RE.sub('_', out)
    # Step 3: Enforce 64-char limit with hash suffix for uniqueness
    if len(out) > _NIM_MAX_TOOL_NAME_LEN:
        h = _hashlib.sha256(name.encode('utf-8')).hexdigest()[:8]
        out = out[:_NIM_MAX_TOOL_NAME_LEN - 9] + '_' + h
    return out

def desanitize_tool_name(name: str) -> str:
    """Reverse sanitize_tool_name for names that only used colon->__ mapping.
    NOTE: This is best-effort.  The preprocess_mcp_names registry-based
    approach is the preferred round-trip mechanism."""
    if not name:
        return name
    # Only reverse the colon mapping â€” do NOT blindly replace all __
    # because MCP namespaced names legitimately contain __.
    return name

class ToolSchemaTranslator:
    @staticmethod
    def anthropic_tools_to_openai(tools: list) -> list | None:
        """Convert Anthropic tool definitions to OpenAI function format."""
        if not tools:
            return None
        oai_tools = []
        for t in tools:
            if t is None:
                continue
            t = safe_dict(t)
            name = safe_get(t, "name", "")
            name = sanitize_tool_name(name)
            
            # Skip tools with empty/invalid names (NIM rejects them with 400)
            if not name or not name.strip():
                print(f"  [Tool Skip] Skipping tool with empty name: {safe_get(t, 'name', '?')}")
                continue
            
            # Ensure nonempty description (Mistral and Mistral-Nemotron requirement)
            desc = safe_get(t, "description", "")
            if not desc or desc.strip() == "":
                desc = " "
            
            schema = safe_get(t, "input_schema", {}) or {}
            
            # Map input_schema properties to parameters
            parameters = {
                "type": "object",
                "properties": safe_get(schema, "properties", {}) or {},
            }
            if "required" in schema:
                parameters["required"] = schema["required"]
                
            oai_tools.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": parameters,
                }
            })
        return oai_tools if oai_tools else None

    @staticmethod
    def openai_tools_to_anthropic(tools: list) -> list | None:
        """Convert OpenAI function format back to Anthropic tool definitions."""
        if not tools:
            return None
        ant_tools = []
        for t in tools:
            if t is None:
                continue
            t = safe_dict(t)
            fn = safe_dict(t.get("function"))
            name = fn.get("name", "")
            name = desanitize_tool_name(name)
            desc = fn.get("description", "")
            params = safe_dict(fn.get("parameters"))
            
            schema = {
                "type": "object",
                "properties": safe_get(params, "properties", {}) or {},
            }
            if "required" in params:
                schema["required"] = params["required"]
                
            ant_tools.append({
                "name": name,
                "description": desc,
                "input_schema": schema,
            })
        return ant_tools if ant_tools else None

    @staticmethod
    def translate_tool_choice(tool_choice, direction: str = "anthropic_to_openai") -> any:
        """Translates tool selection bidirectionally."""
        if tool_choice is None:
            return "auto" if direction == "anthropic_to_openai" else {"type": "auto"}

        if direction == "anthropic_to_openai":
            if isinstance(tool_choice, str):
                if tool_choice == "auto": return "auto"
                if tool_choice == "any": return "required"
                return "auto"
            elif isinstance(tool_choice, dict):
                tc_type = tool_choice.get("type", "auto")
                if tc_type == "auto": return "auto"
                elif tc_type == "any": return "required"
                elif tc_type == "tool":
                    name = tool_choice.get("name")
                    if name:
                        return {"type": "function", "function": {"name": sanitize_tool_name(name)}}
                return "auto"
            return "auto"
        else:
            if isinstance(tool_choice, str):
                if tool_choice == "none": return {"type": "none"}
                if tool_choice == "auto": return {"type": "auto"}
                if tool_choice == "required": return {"type": "any"}
                return {"type": "auto"}
            elif isinstance(tool_choice, dict):
                tc_type = tool_choice.get("type")
                if tc_type == "function":
                    fn = safe_dict(tool_choice.get("function"))
                    name = fn.get("name")
                    if name:
                        return {"type": "tool", "name": desanitize_tool_name(name)}
                return {"type": "auto"}
            return {"type": "auto"}

def anthropic_tools_to_openai(tools):
    """Legacy helper fallback mapping directly to new translator."""
    return ToolSchemaTranslator.anthropic_tools_to_openai(tools)

def make_valid_tool_call_id(tc_id: str) -> str:
    """Deterministically map any tool call ID to exactly 9 alphanumeric characters for NIM compliance."""
    if not tc_id:
        import uuid
        tc_id = f"toolu_{uuid.uuid4().hex[:12]}"
    import hashlib
    h = hashlib.sha256(tc_id.encode("utf-8")).hexdigest()
    return h[:9]

def _gemini_alias_key(alias: str, conversation_id: str | None = None) -> str:
    scope = conversation_id or ""
    return f"{scope}\x1f{alias}"

def _remove_gemini_state_entry(entry_key: str):
    meta = GEMINI_TOOL_CALL_STATE.pop(entry_key, None)
    if not meta:
        return
    for alias in meta.get("aliases", []):
        GEMINI_TOOL_CALL_ALIASES.pop(_gemini_alias_key(alias, meta.get("conversation_id")), None)

def cleanup_gemini_tool_state(now: float | None = None):
    """Remove expired Gemini tool metadata and evict oldest entries past the size cap."""
    now = time.time() if now is None else now
    expired = [
        entry_key for entry_key, meta in list(GEMINI_TOOL_CALL_STATE.items())
        if now - float(meta.get("created_at", 0) or 0) > GEMINI_TOOL_CALL_TTL_SECONDS
    ]
    for entry_key in expired:
        _remove_gemini_state_entry(entry_key)

    while len(GEMINI_TOOL_CALL_STATE) > GEMINI_TOOL_CALL_MAX_SIZE:
        oldest_key = next(iter(GEMINI_TOOL_CALL_STATE))
        _remove_gemini_state_entry(oldest_key)

def remember_gemini_tool_call(
    openai_call_id: str,
    function_name: str,
    gemini_call_id: str | None = None,
    thought_signature: str | None = None,
    conversation_id: str | None = None,
    aliases: list[str] | None = None,
    created_at: float | None = None,
):
    """Remember Gemini function-call metadata under every ID Claude/NIM may return."""
    if not function_name:
        return None
    created_at = time.time() if created_at is None else created_at
    cleanup_gemini_tool_state(now=created_at)

    alias_set = set()
    for alias in aliases or []:
        if alias:
            alias_set.add(str(alias))
    if openai_call_id:
        alias_set.add(str(openai_call_id))
        alias_set.add(make_valid_tool_call_id(str(openai_call_id)))
    if gemini_call_id:
        alias_set.add(str(gemini_call_id))
        alias_set.add(make_valid_tool_call_id(str(gemini_call_id)))

    if not alias_set:
        generated = f"call_{uuid.uuid4().hex[:12]}"
        alias_set.add(generated)
        alias_set.add(make_valid_tool_call_id(generated))
        openai_call_id = generated

    existing_key = None
    for alias in alias_set:
        existing_key = GEMINI_TOOL_CALL_ALIASES.get(_gemini_alias_key(alias, conversation_id))
        if existing_key:
            break

    entry_key = existing_key or _gemini_alias_key(openai_call_id or sorted(alias_set)[0], conversation_id)
    old_meta = GEMINI_TOOL_CALL_STATE.get(entry_key)
    if old_meta:
        for alias in old_meta.get("aliases", []):
            GEMINI_TOOL_CALL_ALIASES.pop(_gemini_alias_key(alias, old_meta.get("conversation_id")), None)

    meta = {
        "function_name": function_name,
        "gemini_call_id": gemini_call_id,
        "openai_call_id": openai_call_id,
        "aliases": sorted(alias_set),
        "thought_signature": thought_signature,
        "created_at": created_at,
        "conversation_id": conversation_id,
    }
    GEMINI_TOOL_CALL_STATE[entry_key] = meta
    GEMINI_TOOL_CALL_STATE.move_to_end(entry_key)
    for alias in alias_set:
        GEMINI_TOOL_CALL_ALIASES[_gemini_alias_key(alias, conversation_id)] = entry_key

    cleanup_gemini_tool_state(now=created_at)
    return meta

def get_gemini_tool_call_meta(tool_call_id: str, conversation_id: str | None = None):
    if not tool_call_id:
        return None
    cleanup_gemini_tool_state()
    aliases = [str(tool_call_id), make_valid_tool_call_id(str(tool_call_id))]
    scopes = [conversation_id] if conversation_id else [None]
    for scope in scopes:
        for alias in aliases:
            entry_key = GEMINI_TOOL_CALL_ALIASES.get(_gemini_alias_key(alias, scope))
            if not entry_key:
                continue
            meta = GEMINI_TOOL_CALL_STATE.get(entry_key)
            if meta:
                GEMINI_TOOL_CALL_STATE.move_to_end(entry_key)
                return dict(meta)
    return None

def get_gemini_tool_name(tool_call_id: str, conversation_id: str | None = None):
    meta = get_gemini_tool_call_meta(tool_call_id, conversation_id)
    return meta.get("function_name") if meta else None

def get_gemini_function_call_id(tool_call_id: str, conversation_id: str | None = None):
    meta = get_gemini_tool_call_meta(tool_call_id, conversation_id)
    return meta.get("gemini_call_id") if meta else None

def gemini_function_response_part(tool_call_id: str, content, conversation_id: str | None = None) -> dict:
    meta = get_gemini_tool_call_meta(tool_call_id, conversation_id)
    if not meta or not meta.get("function_name"):
        raise ValueError(f"Cannot resolve Gemini function name for tool_call_id={tool_call_id!r}")

    response_payload = content if isinstance(content, (dict, list)) else str(content)
    function_response = {
        "name": meta["function_name"],
        "response": {"result": response_payload},
    }
    if meta.get("gemini_call_id"):
        function_response["id"] = meta["gemini_call_id"]
    return {"functionResponse": function_response}

def gemini_function_call_part(tc: dict, conversation_id: str | None = None) -> dict:
    tc = safe_dict(tc)
    tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"
    fn = safe_dict(tc.get("function"))
    function_name = fn.get("name", "") or ""
    args = fn.get("arguments", {}) or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    elif not isinstance(args, dict):
        args = {}

    meta = get_gemini_tool_call_meta(tc_id, conversation_id)
    gemini_call_id = meta.get("gemini_call_id") if meta else None
    thought_signature = meta.get("thought_signature") if meta else None
    if not function_name and meta:
        function_name = meta.get("function_name", "") or ""
    if not meta and function_name:
        meta = remember_gemini_tool_call(
            tc_id,
            function_name,
            gemini_call_id=gemini_call_id,
            thought_signature=thought_signature,
            conversation_id=conversation_id,
        )

    fc_payload = {"name": function_name, "args": args}
    if gemini_call_id:
        fc_payload["id"] = gemini_call_id
    part_obj = {"functionCall": fc_payload}
    if thought_signature:
        part_obj["thoughtSignature"] = thought_signature
    return part_obj

def gemini_tool_config_from_tool_choice(tool_choice):
    if tool_choice is None:
        return {"functionCallingConfig": {"mode": "AUTO"}}
    if isinstance(tool_choice, str):
        value = tool_choice.lower()
        if value == "none":
            return {"functionCallingConfig": {"mode": "NONE"}}
        if value in ("required", "any"):
            return {"functionCallingConfig": {"mode": "ANY"}}
        return {"functionCallingConfig": {"mode": "AUTO"}}
    if isinstance(tool_choice, dict):
        tc_type = tool_choice.get("type", "auto")
        if tc_type == "none":
            return {"functionCallingConfig": {"mode": "NONE"}}
        if tc_type in ("required", "any"):
            return {"functionCallingConfig": {"mode": "ANY"}}
        if tc_type == "function":
            fn_name = safe_dict(tool_choice.get("function")).get("name")
            if fn_name:
                return {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [fn_name]}}
        if tc_type == "tool":
            fn_name = tool_choice.get("name")
            if fn_name:
                return {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [sanitize_tool_name(fn_name)]}}
    return {"functionCallingConfig": {"mode": "AUTO"}}

def gemini_contents_from_openai_messages(messages: list, conversation_id: str | None = None):
    gemini_contents = []
    system_instruction = None
    for m in messages or []:
        m = safe_dict(m)
        m_role = m.get("role", "user")
        m_content = m.get("content", "") or ""

        if m_role == "system":
            system_instruction = {"parts": [{"text": str(m_content)}]}
            continue

        if m_role == "assistant":
            parts = []
            if m_content:
                parts.append({"text": str(m_content)})
            for tc in (m.get("tool_calls") or []):
                parts.append(gemini_function_call_part(tc, conversation_id=conversation_id))
            if parts:
                gemini_contents.append({"role": "model", "parts": parts})
            continue

        if m_role == "tool":
            gemini_contents.append({
                "role": "user",
                "parts": [gemini_function_response_part(m.get("tool_call_id"), m_content, conversation_id=conversation_id)],
            })
            continue

        gemini_contents.append({"role": "user", "parts": [{"text": str(m_content)}]})
    return gemini_contents, system_instruction

def gemini_response_to_openai(gemini_resp: dict, model_name: str, conversation_id: str | None = None) -> dict:
    gemini_resp = safe_dict(gemini_resp)
    candidates = gemini_resp.get("candidates", [])
    candidate = candidates[0] if candidates else {}
    candidate = safe_dict(candidate)
    g_parts = safe_dict(candidate.get("content")).get("parts", []) or []
    usage_meta = safe_dict(gemini_resp.get("usageMetadata"))

    oai_content = ""
    oai_tool_calls = []
    thinking_content = ""

    for part in g_parts:
        part = safe_dict(part)
        if "thinking" in part:
            thinking_content += str(part["thinking"])
            print(f"  [GEMINI THINKING] Captured {len(str(part['thinking']))} chars of reasoning")
            continue
        if "text" in part:
            oai_content += str(part["text"])

        signature = (
            part.get("thoughtSignature")
            or part.get("thought_signature")
            or part.get("thoughtSignatures")
            or part.get("thought_signatures")
        )

        if "functionCall" in part:
            fc = safe_dict(part["functionCall"])
            if not signature:
                signature = fc.get("thoughtSignature") or fc.get("thought_signature")
            gemini_call_id = fc.get("id")
            openai_call_id = gemini_call_id or f"call_{uuid.uuid4().hex[:12]}"
            function_name = fc.get("name", "") or ""
            args = fc.get("args", {}) or {}
            if not isinstance(args, dict):
                args = {}

            remember_gemini_tool_call(
                openai_call_id,
                function_name,
                gemini_call_id=gemini_call_id,
                thought_signature=signature,
                conversation_id=conversation_id,
            )

            oai_tool_calls.append({
                "id": openai_call_id,
                "type": "function",
                "function": {
                    "name": function_name,
                    "arguments": json.dumps(args),
                }
            })

    oai_msg = {"role": "assistant", "content": oai_content or None}
    if oai_tool_calls:
        oai_msg["tool_calls"] = oai_tool_calls

    finish_reason = candidate.get("finishReason", "STOP")
    oai_finish = "tool_calls" if oai_tool_calls else ("stop" if finish_reason == "STOP" else "stop")

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "model": model_name,
        "choices": [{"index": 0, "message": oai_msg, "finish_reason": oai_finish}],
        "usage": {
            "prompt_tokens": usage_meta.get("promptTokenCount", 0) or 0,
            "completion_tokens": usage_meta.get("candidatesTokenCount", 0) or 0,
            "total_tokens": usage_meta.get("totalTokenCount", 0) or 0,
        },
        "_gemini_thinking_content": thinking_content,
    }

def get_allowed_tool_names(oai_body: dict) -> set[str]:
    allowed = set()
    for tool in oai_body.get("tools", []) or []:
        fn = safe_dict(safe_dict(tool).get("function"))
        name = fn.get("name")
        if name:
            allowed.add(name)
    return allowed

def validate_openai_tool_calls(resp_json: dict, allowed_tool_names: set[str] | None = None):
    resp_json = safe_dict(resp_json)
    choices = resp_json.get("choices") or []
    if not choices:
        return True, []
    choice = safe_dict(choices[0])
    message = safe_dict(choice.get("message"))
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return True, []

    errors = []
    allowed_tool_names = allowed_tool_names or set()
    for idx, tc in enumerate(tool_calls):
        tc = safe_dict(tc)
        tc_id = tc.get("id")
        if not tc_id:
            errors.append(f"tool call {idx} has empty tool call id")
        fn = safe_dict(tc.get("function"))
        name = fn.get("name", "")
        if not name:
            errors.append(f"tool call {idx} has blank tool name")
        elif allowed_tool_names and name not in allowed_tool_names:
            errors.append(f"tool call {idx} name {name!r} is not in allowed tools")
        args = fn.get("arguments", "{}")
        if isinstance(args, dict):
            fn["arguments"] = json.dumps(args)
        elif not isinstance(args, str):
            errors.append(f"tool call {idx} arguments are not a JSON string")
        else:
            try:
                json.loads(args or "{}")
            except Exception:
                errors.append(f"tool call {idx} arguments contain invalid JSON")
    return not errors, errors

class MessageTranslator:
    @staticmethod
    def translate_messages_to_openai(messages: list) -> list:
        """Convert Anthropic message history (with tool_use/tool_result) to OpenAI format.
        
        Handles strict OpenAI ordering and expands user messages containing tool_results
        into separate role:'tool' messages.
        """
        oai_msgs = []
        if not messages:
            return oai_msgs

        for msg in messages:
            if msg is None:
                continue
            msg = safe_dict(msg)
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if content is None:
                oai_msgs.append({"role": role, "content": ""})
                continue

            if isinstance(content, str):
                oai_msgs.append({"role": role, "content": content})
                continue

            if not isinstance(content, list):
                oai_msgs.append({"role": role, "content": str(content)})
                continue

            # Process content blocks
            text_blocks = []
            tool_use_blocks = []
            tool_result_blocks = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type", "")

                if btype == "text":
                    text_blocks.append(block.get("text", "") or "")
                elif btype == "tool_use":
                    tool_use_blocks.append({
                        "id": make_valid_tool_call_id(block.get("id")),
                        "type": "function",
                        "function": {
                            "name": sanitize_tool_name(block.get("name") or ""),
                            "arguments": json.dumps(block.get("input", {}) or {}),
                        }
                    })
                elif btype == "tool_result":
                    rc = block.get("content", "")
                    if rc is None:
                        rc = ""
                    elif isinstance(rc, list):
                        rc_parts = []
                        for x in rc:
                            if isinstance(x, dict):
                                if x.get("type") == "text":
                                    rc_parts.append(x.get("text", "") or "")
                                elif x.get("type") == "image":
                                    rc_parts.append("[image omitted]")
                        rc = "\n".join(rc_parts)
                    tool_result_blocks.append({
                        "role": "tool",
                        "tool_call_id": make_valid_tool_call_id(block.get("tool_use_id")),
                        "content": str(rc),
                    })

            if role == "assistant":
                text_content = "\n".join(text_blocks) if text_blocks else None
                if text_content and tool_use_blocks:
                    # Split into separate assistant messages to satisfy OpenAI / NIM constraints
                    oai_msgs.append({"role": "assistant", "content": text_content})
                    oai_msgs.append({"role": "assistant", "tool_calls": tool_use_blocks})
                elif tool_use_blocks:
                    oai_msgs.append({"role": "assistant", "tool_calls": tool_use_blocks})
                else:
                    oai_msgs.append({"role": "assistant", "content": text_content or ""})
                
            elif role == "user":
                # First, emit any tool_result blocks as separate role:'tool' messages
                for tr in tool_result_blocks:
                    oai_msgs.append(tr)
                
                # Then, if there is also text content, emit it as a user message
                if text_blocks:
                    oai_msgs.append({"role": "user", "content": "\n".join(text_blocks)})
                    
        # Validate tool call matching for debugging
        active_calls = set()
        for idx, m in enumerate(oai_msgs):
            m_role = m.get("role")
            if m_role == "assistant" and "tool_calls" in m:
                for tc in m["tool_calls"]:
                    active_calls.add(tc["id"])
            elif m_role == "tool":
                call_id = m.get("tool_call_id")
                if call_id in active_calls:
                    active_calls.remove(call_id)
            elif m_role == "assistant" and active_calls:
                print(f"  [MCP Warning] Assistant message at index {idx} started while previous tool calls {active_calls} were unresolved.")
                
        return oai_msgs

    @staticmethod
    def translate_response_to_anthropic(oai_resp: dict, model_name: str, tool_name_mapping: dict = None) -> dict:
        """Convert OpenAI response (with tool_calls) to Anthropic format."""
        oai_resp = safe_dict(oai_resp)
        choices = oai_resp.get("choices") or []
        choice = safe_dict(choices[0]) if choices else {}
        msg = safe_dict(choice.get("message"))
        usage = safe_dict(oai_resp.get("usage"))

        content = []
        msg_content = msg.get("content")
        if msg_content:
            content.append({"type": "text", "text": str(msg_content)})

        tool_calls = msg.get("tool_calls") or []
        for tc in tool_calls:
            if tc is None:
                continue
            tc = safe_dict(tc)
            fn = safe_dict(tc.get("function"))
            name = fn.get("name", "") or ""
            # Prefer the registry-based mapping for MCP round-trip
            if tool_name_mapping and name in tool_name_mapping:
                name = tool_name_mapping[name]
            else:
                name = desanitize_tool_name(name)
            args_str = fn.get("arguments", "{}") or "{}"
            
            try:
                inp = json.loads(args_str)
            except Exception:
                inp = {}
                print(f"  [Warning] Failed to parse tool arguments JSON: {args_str}")

            content.append({
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                "name": name,
                "input": inp,
            })

        if not content:
            content = [{"type": "text", "text": ""}]

        stop = "end_turn"
        fr = choice.get("finish_reason") or ""
        if fr == "tool_calls":
            stop = "tool_use"
        elif fr == "length":
            stop = "max_tokens"

        return {
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0) or 0,
                "output_tokens": usage.get("completion_tokens", 0) or 0
            },
        }

def anthropic_msgs_to_openai(messages):
    """Legacy helper fallback mapping directly to new translator."""
    return MessageTranslator.translate_messages_to_openai(messages)
def anthropic_to_openai(body):
    """Full Anthropic request â†’ OpenAI request conversion."""
    body = safe_dict(body)
    messages = []
    system = body.get("system")
    if system:
        messages.append({"role": "system", "content": flatten_content(system)})
    messages.extend(anthropic_msgs_to_openai(body.get("messages",[])))

    oai = {
        "model": resolve_model(body.get("model","")),
        "messages": messages,
        "max_tokens": body.get("max_tokens", 4096),
        "stream": body.get("stream", False),
    }
    tools = anthropic_tools_to_openai(body.get("tools"))
    if tools: oai["tools"] = tools
    
    # Wire tool_choice translator
    if "tool_choice" in body:
        oai["tool_choice"] = ToolSchemaTranslator.translate_tool_choice(body["tool_choice"])
        
    for k in ("temperature","top_p"):
        if k in body and body[k] is not None: oai[k] = body[k]
    if "stop_sequences" in body: oai["stop"] = body["stop_sequences"]
    return oai

# â”€â”€â”€ MCP Namespace Pattern: mcp__<server-name>__<tool-name> â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Server names can contain single underscores, so we split on the LAST
# occurrence of __ (double underscore) to separate server from tool.

def _strip_mcp_prefix(name: str):
    """If *name* follows the mcp__<server>__<tool> pattern, return
    (short_tool_name, original_full_name).  Otherwise return (None, None).
    
    Uses rfind('__') to split on the LAST double-underscore so that
    server names containing single underscores are handled correctly.
    E.g. mcp__plugin_financial-analysis_chronograph__complete_authentication
         â†’ server = plugin_financial-analysis_chronograph
         â†’ tool   = complete_authentication
    """
    if not name.startswith("mcp__"):
        return None, None
    remainder = name[5:]  # strip leading "mcp__"
    # Find the last __ separator in the remainder
    sep_idx = remainder.rfind("__")
    if sep_idx <= 0:
        return None, None
    tool_name = remainder[sep_idx + 2:]
    if not tool_name:
        return None, None
    return tool_name, name  # (short_tool_name, full_original)

def preprocess_mcp_names(body: dict) -> dict:
    """Strip ALL mcp__<server>__<tool> namespace prefixes from tool
    definitions AND message history so NIM models see clean, short names.

    Returns a *tool_name_mapping* dict:
        { sanitized_short_name : original_full_name }
    which the response translators use to restore the prefix.
    """
    tool_name_mapping = {}   # sanitized_short -> original_full

    # â”€â”€ 1. Tool definitions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    tools = body.get("tools", [])
    if isinstance(tools, list):
        new_tools = []
        for t in tools:
            if not isinstance(t, dict):
                new_tools.append(t)
                continue
            name = t.get("name", "")
            short, original = _strip_mcp_prefix(name)
            if short is not None:
                safe_short = sanitize_tool_name(short)
                # Handle collision: if another MCP server already registered
                # the same short name, disambiguate with server prefix
                if safe_short in tool_name_mapping and tool_name_mapping[safe_short] != original:
                    # Extract server name from original:  mcp__<server>__<tool>
                    remainder = name[5:]  # strip "mcp__"
                    sep_idx = remainder.rfind("__")
                    server_name = remainder[:sep_idx] if sep_idx > 0 else "unknown"
                    safe_short = sanitize_tool_name(f"{server_name}__{short}")
                tool_name_mapping[safe_short] = original
                t_copy = dict(t)
                t_copy["name"] = safe_short
                new_tools.append(t_copy)
            else:
                # Even non-MCP names may need length truncation
                safe_name = sanitize_tool_name(name)
                if safe_name != name:
                    tool_name_mapping[safe_name] = name
                    t_copy = dict(t)
                    t_copy["name"] = safe_name
                    new_tools.append(t_copy)
                else:
                    new_tools.append(t)
        body["tools"] = new_tools

    # â”€â”€ 2. Message history (tool_use + tool_result blocks) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    messages = body.get("messages", [])
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type", "")
                    if btype == "tool_use":
                        name = block.get("name", "")
                        short, original = _strip_mcp_prefix(name)
                        if short is not None:
                            safe_short = sanitize_tool_name(short)
                            block["name"] = safe_short
                        elif name in tool_name_mapping.values():
                            # name is a full original that was already mapped
                            for k, v in tool_name_mapping.items():
                                if v == name:
                                    block["name"] = k
                                    break
                        else:
                            safe_name = sanitize_tool_name(name)
                            if safe_name != name:
                                block["name"] = safe_name

    if tool_name_mapping:
        mapped_count = len(tool_name_mapping)
        print(f"  [MCP Preprocess] Stripped {mapped_count} tool name(s): {list(tool_name_mapping.keys())[:5]}{'...' if mapped_count > 5 else ''}")

    return tool_name_mapping

# â”€â”€â”€ OpenAI â†’ Anthropic response translation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def openai_to_anthropic_response(oai_resp, model, tool_name_mapping=None):
    """Convert OpenAI response (with tool_calls) to Anthropic format."""
    return MessageTranslator.translate_response_to_anthropic(oai_resp, model, tool_name_mapping)

class ModelAdapterRegistry:
    @staticmethod
    def apply_request_patches(model_name: str, oai_body: dict):
        """Apply model-specific quirks to the OpenAI request body."""
        model_resolved = resolve_model(model_name)
        model_lower = model_resolved.lower()
        
        # 1. Strip tool definitions only for models that are actually
        # registered as chat-only. Tool-capable models must keep tools even if
        # older audits once failed for them.
        if model_resolved in CHAT_ONLY_MODELS:
            if "tools" in oai_body:
                oai_body.pop("tools", None)
                oai_body.pop("tool_choice", None)
                print(f"  [ModelAdapter] {model_resolved} is chat-only. Stripped tools.")
                
                # Inject a warning system instruction
                messages = oai_body.get("messages", [])
                has_system = False
                warning_text = "\n[System Warning: Tool calling is disabled for this model. Respond using text only. Do not attempt to invoke tools.]"
                for msg in messages:
                    if msg.get("role") == "system":
                        msg["content"] = (msg.get("content", "") or "") + warning_text
                        has_system = True
                        break
                if not has_system:
                    messages.insert(0, {"role": "system", "content": warning_text.strip(" \n")})
        
        # 2. Llama 8B parallel tool calls settings
        if "llama" in model_lower and ("8b" in model_lower or "nano" in model_lower):
            oai_body["parallel_tool_calls"] = False
            print("  [ModelAdapter] Llama 8B/Nano model detected. Set parallel_tool_calls=False.")
            

        # 4. Mistral-specific non-empty description requirements
        if "mistral" in model_lower:
            if "tools" in oai_body:
                for tool in oai_body["tools"]:
                    if "function" in tool:
                        fn = tool["function"]
                        desc = fn.get("description", "")
                        if not desc or not desc.strip():
                            fn["description"] = " "

    @staticmethod
    def apply_response_patches(model_name: str, resp_json: dict):
        """Apply model-specific quirks to the OpenAI response JSON before translation."""
        model_resolved = resolve_model(model_name)
        model_lower = model_resolved.lower()
        choices = resp_json.get("choices", [])
        if not choices:
            return
            
        choice = choices[0]
        if not choice:
            return
            
        message = choice.get("message", {})
        if not message:
            return
            
        content = message.get("content") or ""
        
        # 1. Qwen / Kimi thinking block stripping for non-streaming response
        strip_thinking = os.environ.get("STRIP_THINKING", "true").lower() == "true"
        if strip_thinking and ("qwen" in model_lower or "kimi" in model_lower or "nemotron" in model_lower):
            # Strip reasoning_content and reasoning if present
            if "reasoning_content" in message:
                message.pop("reasoning_content", None)
            if "reasoning" in message:
                message.pop("reasoning", None)
            
            # Strip <think>...</think> from content
            if isinstance(content, str) and "<think>" in content:
                import re
                content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
                message["content"] = content
                print("  [ModelAdapter] Stripped thinking tags from non-streaming response.")

        # 2. Truncated tool call arguments recovery
        finish_reason = choice.get("finish_reason")
        tool_calls = message.get("tool_calls", [])
        if finish_reason == "length" and tool_calls:
            for tc in tool_calls:
                fn = tc.get("function", {})
                args = fn.get("arguments", "")
                # Try parsing the arguments
                try:
                    json.loads(args)
                except json.JSONDecodeError:
                    print("  [ModelAdapter] Truncated tool call arguments detected due to length limit.")
                    # Return a clean error text instead of crashing the parser
                    message["content"] = "The model response was truncated due to length limits. Please retry with a shorter prompt or higher max_tokens."
                    message.pop("tool_calls", None)
                    choice["finish_reason"] = "stop"
                    break

        # 3. Llama plain-text JSON tool call extraction fallback
        if "llama" in model_lower and not tool_calls and isinstance(content, str) and content.strip():
            import re
            # Match standard json block in plain content
            json_pattern = r'({[\s\r\n]*"name"[\s\r\n]*:[\s\r\n]*"[^"]+"[\s\r\n]*,[\s\r\n]*"arguments"[\s\r\n]*:[\s\r\n]*{.*?})'
            match = re.search(json_pattern, content, re.DOTALL)
            if not match:
                # Try simpler pattern
                markdown_pattern = r'```json\s*({.*?})\s*```'
                match = re.search(markdown_pattern, content, re.DOTALL)
                
            if match:
                try:
                    candidate = json.loads(match.group(1))
                    if "name" in candidate and "arguments" in candidate:
                        extracted_name = candidate["name"]
                        extracted_args = candidate["arguments"]
                        
                        tc_id = f"call_{uuid.uuid4().hex[:12]}"
                        message["tool_calls"] = [{
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": extracted_name,
                                "arguments": json.dumps(extracted_args) if isinstance(extracted_args, dict) else str(extracted_args)
                            }
                        }]
                        choice["finish_reason"] = "tool_calls"
                        # Set content to empty or keep whatever text was before the JSON block
                        text_before = content[:match.start()].strip()
                        message["content"] = text_before if text_before else None
                        print(f"  [ModelAdapter] Successfully extracted plain-text tool call for Llama: {extracted_name}")
                except Exception as ex:
                    print(f"  [ModelAdapter] Attempted Llama tool call extraction but failed to parse: {ex}")

# ——— FastAPI App ——————————————————————————————————————————————————————————

app = FastAPI(title="NIM Bridge")

@app.get("/v1/models")
@app.get("/models")
async def list_models():
    """Return model list for Claude Code CLI /model picker.
    
    Gateway model discovery (CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1)
    filters for model IDs starting with 'claude' or 'anthropic'.
    So we expose claude-nim-* aliases for all NIM models.
    """
    import time as _time
    now = int(_time.time())
    data = []

    # â”€â”€ 1. Claude CLI default slots (Opus/Sonnet/Haiku) â”€â”€
    slot_info = {
        "claude-opus-4-6":            "[1] Nemotron Super 120B (NIM, 1.0s)",
        "claude-sonnet-4-6":          "[2] Gemini Antigravity (Agent Preview)",
        "claude-haiku-4-5-20251001":  "[3] Gemini 3.5 Flash (Fast + Capable)",
        "claude-sonnet-4-5-20250514": "[4] Qwen 3.5 397B (NIM, 5.0s)",
        "claude-sonnet-4-20250514":   "[5] Mistral Large 675B (NIM, 3.1s)",
        "claude-opus-4-20250514":     "[6] Llama 3.3 70B (NIM, 1.0s)",
        "claude-3-5-sonnet-20241022": "[7] Qwen 3.5 122B (NIM, 1.0s)",
        "claude-3-5-haiku-20241022":  "[8] Nemotron Super 49B (NIM, 1.2s)",
        "claude-3-opus-20240229":     "[9] Nemotron Super 120B (NIM, 1.0s)",
    }
    for alias, desc in slot_info.items():
        data.append({
            "id": alias,
            "object": "model",
            "created": now,
            "owned_by": "nim-bridge",
            "display_name": desc,
            "description": desc,
        })

    # â”€â”€ 2. Tool-Calling Models (claude-nim-* aliases for gateway discovery) â”€â”€
    for alias in TOOL_CALLING_ALIASES:
        display = MODEL_DISPLAY.get(alias, alias)
        nim_model = MODEL_ALIASES.get(alias, alias)
        data.append({
            "id": alias,
            "object": "model",
            "created": now,
            "owned_by": "nvidia-nim",
            "display_name": display,
            "description": f"{display} -> {nim_model}",
        })

    # â”€â”€ 3. Chat-Only Models (claude-nim-* aliases) â”€â”€
    expose_advanced = os.environ.get("NIM_BRIDGE_EXPOSE_ADVANCED_MODELS", "true").lower() == "true"
    if not expose_advanced:
        return {"object": "list", "data": data}

    for alias in CHAT_ONLY_ALIASES:
        display = MODEL_DISPLAY.get(alias, alias)
        nim_model = MODEL_ALIASES.get(alias, alias)
        data.append({
            "id": alias,
            "object": "model",
            "created": now - 86400,
            "owned_by": "nvidia-nim",
            "display_name": display,
            "description": f"{display} -> {nim_model}",
        })

    # â”€â”€ 4. Also expose raw NIM model IDs (for /model <raw-id> usage) â”€â”€
    for m in TOOL_CALLING_MODELS:
        display = MODEL_DISPLAY.get(m, m.split("/")[-1])
        data.append({
            "id": m,
            "object": "model",
            "created": now,
            "owned_by": "nvidia-nim",
            "display_name": f"[TOOLS] {display}",
            "description": f"[Tool-calling] {display}",
        })
    for m in CHAT_ONLY_MODELS:
        display = MODEL_DISPLAY.get(m, m.split("/")[-1])
        data.append({
            "id": m,
            "object": "model",
            "created": now - 86400,
            "owned_by": "nvidia-nim",
            "display_name": f"[CHAT] {display}",
            "description": f"[Chat only] {display}",
        })

    # â”€â”€ 5. Ollama Cloud Models (claude-ollama-* aliases) â”€â”€
    for alias in OLLAMA_ALIASES:
        display = MODEL_DISPLAY.get(alias, alias)
        ollama_model = MODEL_ALIASES.get(alias, alias)
        data.append({
            "id": alias,
            "object": "model",
            "created": now,
            "owned_by": "ollama-cloud",
            "display_name": display,
            "description": f"{display} -> {ollama_model}",
        })

    # â”€â”€ 6. Google Gemini Models (claude-gemini-* aliases) â”€â”€
    for alias in GEMINI_ALIASES:
        display = MODEL_DISPLAY.get(alias, alias)
        gemini_model = MODEL_ALIASES.get(alias, alias)
        data.append({
            "id": alias,
            "object": "model",
            "created": now,
            "owned_by": "google-gemini",
            "display_name": display,
            "description": f"{display} -> {gemini_model}",
        })

    return {"object": "list", "data": data}

@app.get("/health")
async def health(): return {"status":"healthy"}

@app.post("/v1/messages")
async def messages(request: Request):
    body = await request.json()
    write_debug_json("last_request.json", body)

    tool_name_mapping = preprocess_mcp_names(body)
    original_model = body.get("model","")
    is_stream = body.get("stream", False)
    oai_body = anthropic_to_openai(body)
    metadata = safe_dict(body.get("metadata"))
    conversation_id = (
        metadata.get("conversation_id")
        or metadata.get("thread_id")
        or body.get("conversation_id")
        or request.headers.get("x-conversation-id")
    )
    
    # Apply ModelAdapterRegistry request patches
    ModelAdapterRegistry.apply_request_patches(original_model, oai_body)
    
    write_debug_json("last_oai_request.json", oai_body)
        
    nim_model = oai_body["model"]
    has_tools = "tools" in oai_body
    tool_count = len(oai_body.get("tools", []) or [])
    msg_count = len(oai_body.get("messages", []) or [])

    # Enhanced logging for agentic flows
    print(f"[NIM] {original_model} -> {nim_model} | stream={is_stream} tools={has_tools} ({tool_count} tools, {msg_count} msgs)")

    # Log tool_result messages for debugging agentic loops
    for m in oai_body.get("messages", []):
        if safe_get(m, "role") == "tool":
            content_preview = str(safe_get(m, "content", ""))[:100]
            print(f"  [TOOL_RESULT] id={safe_get(m, 'tool_call_id', '?')} content={content_preview}...")

    # â”€â”€ Google Gemini routing â”€â”€
    if is_gemini_model(nim_model):
        gemini_name = get_gemini_model_name(nim_model)
        if not GEMINI_API_KEY:
            print(f"  [GEMINI ERROR] GEMINI_API_KEY not set")
            return JSONResponse(status_code=401,
                content={"error":{"type":"authentication_error","message":"GEMINI_API_KEY environment variable is not set."}})
        print(f"  [GEMINI] Routing to Gemini API: {gemini_name}")

        # Convert OpenAI messages to Gemini format
        try:
            gemini_contents, system_instruction = gemini_contents_from_openai_messages(
                oai_body.get("messages", []),
                conversation_id=conversation_id,
            )
        except ValueError as conversion_error:
            print(f"  [GEMINI MESSAGE ERROR] {conversion_error}")
            return JSONResponse(status_code=400,
                content={"error":{"type":"invalid_request_error","message":str(conversion_error)}})

        # Build Gemini request
        gemini_body = {"contents": gemini_contents}
        if system_instruction:
            gemini_body["systemInstruction"] = system_instruction

        # Convert tools to Gemini format
        oai_tools = oai_body.get("tools")
        if oai_tools:
            func_decls = []
            for t in oai_tools:
                fn = t.get("function", {})
                params = fn.get("parameters", {})
                # Gemini uses OBJECT/STRING/etc uppercase types
                decl = {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                }
                if params:
                    decl["parameters"] = clean_schema_for_gemini(params)
                func_decls.append(decl)
            gemini_body["tools"] = [{"functionDeclarations": func_decls}]

        if "tool_choice" in oai_body:
            gemini_body["toolConfig"] = gemini_tool_config_from_tool_choice(oai_body.get("tool_choice"))

        # Generation config (standard parameters only)
        gen_config = {}
        if oai_body.get("max_tokens"):
            gen_config["maxOutputTokens"] = oai_body["max_tokens"]
        if oai_body.get("temperature") is not None:
            gen_config["temperature"] = oai_body["temperature"]
        # NOTE: Extended thinking config removed — Gemini API rejects the
        # "thinking" field with HTTP 400 and breaks tool calling.
        print(f"  [GEMINI CONFIG] Standard generation config (no extended thinking)")
        
        if gen_config:
            gemini_body["generationConfig"] = gen_config

        try:
            client = get_shared_client()
            
            models_to_attempt = build_fallback_chain(gemini_name, route="gemini")
            if not models_to_attempt:
                models_to_attempt = [gemini_name]
            
            resp = None
            for idx, model_attempt in enumerate(models_to_attempt):
                url = f"{GEMINI_BASE_URL}/models/{model_attempt}:generateContent?key={GEMINI_API_KEY}"
                resp = await client.post(url, json=gemini_body, headers={"Content-Type": "application/json"})
                
                if resp.status_code in RETRIABLE_STATUS_CODES:
                    record_model_failure(model_attempt, str(resp.status_code))
                    print(f"  [GEMINI RETRIABLE] Model {model_attempt} returned {resp.status_code}.")
                    if idx < len(models_to_attempt) - 1:
                        next_model = models_to_attempt[idx + 1]
                        print(f"  [GEMINI FALLBACK] Trying configured fallback: {next_model}")
                        continue
                
                gemini_name = model_attempt
                break
                
            if resp.status_code != 200:
                print(f"  [GEMINI ERROR] status={resp.status_code} body={resp.text[:300]}")
                return JSONResponse(status_code=resp.status_code,
                    content={"error":{"type":"api_error","message":resp.text}})
            record_model_success(gemini_name)
            gemini_resp = resp.json()

            # Convert Gemini response to OpenAI format and remember tool-call metadata.
            oai_resp = gemini_response_to_openai(gemini_resp, gemini_name, conversation_id=conversation_id)
            thinking_content = oai_resp.pop("_gemini_thinking_content", "")

            result = openai_to_anthropic_response(oai_resp, original_model, tool_name_mapping)
            
            # If extended thinking was used, prepend thinking block to content
            if thinking_content:
                thinking_block = {
                    "type": "thinking",
                    "thinking": thinking_content
                }
                result["content"] = [thinking_block] + result.get("content", [])
                print(f"  [GEMINI RESULT] Included thinking block ({len(thinking_content)} chars)")
            
            for c in result.get("content", []):
                if safe_get(c, "type") == "tool_use":
                    print(f"  [TOOL_CALL] {safe_get(c, 'name')}({json.dumps(safe_get(c, 'input', {}))[:100]})")

            if is_stream:
                async def gemini_sse_generator():
                    msg_id = result.get("id", f"msg_{uuid.uuid4().hex[:24]}")
                    yield sse("message_start", {"type":"message_start","message":{"id":msg_id,"type":"message","role":"assistant","model":original_model,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":result.get("usage",{}).get("input_tokens",0),"output_tokens":0}}})
                    for idx, block in enumerate(result.get("content", [])):
                        block_type = block.get("type", "text")
                        if block_type == "text":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"text","text":""}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"text_delta","text":block.get("text","")}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                        elif block_type == "tool_use":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"tool_use","id":block.get("id",""),"name":block.get("name",""),"input":{}}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"input_json_delta","partial_json":json.dumps(block.get("input",{}))}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                    yield sse("message_delta", {"type":"message_delta","delta":{"stop_reason":result.get("stop_reason","end_turn"),"stop_sequence":None},"usage":{"output_tokens":result.get("usage",{}).get("output_tokens",0)}})
                    yield sse("message_stop", {"type":"message_stop"})
                return StreamingResponse(
                    gemini_sse_generator(),
                    media_type="text/event-stream",
                    headers={"Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"})
            return JSONResponse(content=result)
        except httpx.ReadTimeout:
            print(f"  [GEMINI TIMEOUT] Model {gemini_name} timed out after {TIMEOUT}s")
            return JSONResponse(status_code=408,
                content={"error":{"type":"timeout_error","message":f"Gemini model {gemini_name} timed out."}})
        except Exception as e:
            print(f"  [GEMINI EXCEPTION] {type(e).__name__}: {e}")
            traceback.print_exc()
            return JSONResponse(status_code=500,
                content={"error":{"type":"api_error","message":str(e)}})

    # â”€â”€ Ollama Cloud routing â”€â”€
    if is_ollama_model(nim_model):
        ollama_name = get_ollama_model_name(nim_model)
        if not OLLAMA_API_KEY:
            print(f"  [OLLAMA ERROR] OLLAMA_API_KEY not set â€” cannot route to Ollama Cloud")
            return JSONResponse(status_code=401,
                content={"error":{"type":"authentication_error","message":"OLLAMA_API_KEY environment variable is not set. Set it to use Ollama Cloud models."}})
        print(f"  [OLLAMA] Routing to Ollama Cloud: {ollama_name}")
        ollama_headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}", "Content-Type": "application/json"}

        # Convert OpenAI-format messages to Ollama-native format
        ollama_messages = []
        for m in oai_body.get("messages", []):
            m = safe_dict(m)
            role = m.get("role", "user")

            if role == "tool":
                # Ollama expects tool results as role:"tool" with content as string
                ollama_messages.append({
                    "role": "tool",
                    "content": str(m.get("content", "") or ""),
                })
                continue

            if role == "assistant" and "tool_calls" in m:
                # Ollama expects tool_calls with arguments as dict (not JSON string)
                ollama_tcs = []
                for tc in (m.get("tool_calls") or []):
                    tc = safe_dict(tc)
                    fn = safe_dict(tc.get("function"))
                    args = fn.get("arguments", "{}")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    ollama_tcs.append({
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args,
                        }
                    })
                assistant_msg = {"role": "assistant", "content": m.get("content") or ""}
                if ollama_tcs:
                    assistant_msg["tool_calls"] = ollama_tcs
                ollama_messages.append(assistant_msg)
                continue

            # Regular user/system/assistant messages â€” ensure content is a string
            content = m.get("content")
            if content is None:
                content = ""
            elif isinstance(content, list):
                # OpenAI multi-part content â†’ flatten to string
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        parts.append(part)
                content = "\n".join(parts)
            ollama_messages.append({"role": role, "content": str(content)})

        # Build Ollama native API request body (always non-streaming; we synthesize SSE)
        ollama_body = {
            "model": ollama_name,
            "messages": ollama_messages,
            "stream": False,
        }
        # Forward tools if present â€” convert OpenAI tool schema to Ollama format
        oai_tools = oai_body.get("tools")
        if oai_tools:
            ollama_tools = []
            for t in oai_tools:
                t = safe_dict(t)
                fn = safe_dict(t.get("function"))
                ollama_tools.append({
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {}),
                    }
                })
            ollama_body["tools"] = ollama_tools
        if oai_body.get("temperature") is not None:
            ollama_body["temperature"] = oai_body["temperature"]
        if oai_body.get("max_tokens") is not None:
            ollama_body["num_predict"] = oai_body["max_tokens"]
        try:
            client = get_shared_client()
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=ollama_body, headers=ollama_headers)
            if resp.status_code != 200:
                print(f"  [OLLAMA ERROR] status={resp.status_code} body={resp.text[:300]}")
                return JSONResponse(status_code=resp.status_code,
                    content={"error":{"type":"api_error","message":resp.text}})
            ollama_resp = resp.json()
            # Convert Ollama native response to OpenAI format
            oai_resp = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "model": ollama_name,
                "choices": [{
                    "index": 0,
                    "message": ollama_resp.get("message", {"role": "assistant", "content": ""}),
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": ollama_resp.get("prompt_eval_count", 0) or 0,
                    "completion_tokens": ollama_resp.get("eval_count", 0) or 0,
                    "total_tokens": (ollama_resp.get("prompt_eval_count", 0) or 0) + (ollama_resp.get("eval_count", 0) or 0),
                },
            }
            # Handle tool_calls: Ollama returns arguments as dict, OpenAI expects JSON string
            msg = oai_resp["choices"][0]["message"]
            if "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    if isinstance(fn.get("arguments"), dict):
                        fn["arguments"] = json.dumps(fn["arguments"])
                    if "id" not in tc:
                        tc["id"] = f"call_{uuid.uuid4().hex[:12]}"
                    tc["type"] = "function"
                oai_resp["choices"][0]["finish_reason"] = "tool_calls"
            result = openai_to_anthropic_response(oai_resp, original_model, tool_name_mapping)
            for c in result.get("content", []):
                if safe_get(c, "type") == "tool_use":
                    print(f"  [TOOL_CALL] {safe_get(c, 'name')}({json.dumps(safe_get(c, 'input', {}))[:100]})")

            # If Claude Code requested streaming, synthesize Anthropic SSE from non-streaming response
            if is_stream:
                async def ollama_sse_generator():
                    msg_id = result.get("id", f"msg_{uuid.uuid4().hex[:24]}")
                    # message_start
                    yield sse("message_start", {"type":"message_start","message":{"id":msg_id,"type":"message","role":"assistant","model":original_model,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":result.get("usage",{}).get("input_tokens",0),"output_tokens":0}}})
                    # Emit each content block
                    for idx, block in enumerate(result.get("content", [])):
                        block_type = block.get("type", "text")
                        if block_type == "text":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"text","text":""}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"text_delta","text":block.get("text","")}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                        elif block_type == "tool_use":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"tool_use","id":block.get("id",""),"name":block.get("name",""),"input":{}}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"input_json_delta","partial_json":json.dumps(block.get("input",{}))}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                    # message_delta with stop reason
                    yield sse("message_delta", {"type":"message_delta","delta":{"stop_reason":result.get("stop_reason","end_turn"),"stop_sequence":None},"usage":{"output_tokens":result.get("usage",{}).get("output_tokens",0)}})
                    yield sse("message_stop", {"type":"message_stop"})
                return StreamingResponse(
                    ollama_sse_generator(),
                    media_type="text/event-stream",
                    headers={"Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"})
            return JSONResponse(content=result)
        except httpx.ReadTimeout:
            print(f"  [OLLAMA TIMEOUT] Model {ollama_name} timed out after {TIMEOUT}s")
            return JSONResponse(status_code=408,
                content={"error":{"type":"timeout_error","message":f"Ollama model {ollama_name} timed out."}})
        except Exception as e:
            print(f"  [OLLAMA EXCEPTION] {type(e).__name__}: {e}")
            traceback.print_exc()
            return JSONResponse(status_code=500,
                content={"error":{"type":"api_error","message":str(e)}})
            if is_stream:
                async def gemini_sse_generator():
                    msg_id = result.get("id", f"msg_{uuid.uuid4().hex[:24]}")
                    yield sse("message_start", {"type":"message_start","message":{"id":msg_id,"type":"message","role":"assistant","model":original_model,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":result.get("usage",{}).get("input_tokens",0),"output_tokens":0}}})
                    for idx, block in enumerate(result.get("content", [])):
                        block_type = block.get("type", "text")
                        if block_type == "text":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"text","text":""}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"text_delta","text":block.get("text","")}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                        elif block_type == "tool_use":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"tool_use","id":block.get("id",""),"name":block.get("name",""),"input":{}}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"input_json_delta","partial_json":json.dumps(block.get("input",{}))}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                    yield sse("message_delta", {"type":"message_delta","delta":{"stop_reason":result.get("stop_reason","end_turn"),"stop_sequence":None},"usage":{"output_tokens":result.get("usage",{}).get("output_tokens",0)}})
                    yield sse("message_stop", {"type":"message_stop"})
                return StreamingResponse(
                    gemini_sse_generator(),
                    media_type="text/event-stream",
                    headers={"Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"})
            return JSONResponse(content=result)
        except httpx.ReadTimeout:
            print(f"  [GEMINI TIMEOUT] Model {gemini_name} timed out after {TIMEOUT}s")
            return JSONResponse(status_code=408,
                content={"error":{"type":"timeout_error","message":f"Gemini model {gemini_name} timed out."}})
        except Exception as e:
            print(f"  [GEMINI EXCEPTION] {type(e).__name__}: {e}")
            traceback.print_exc()
            return JSONResponse(status_code=500,
                content={"error":{"type":"api_error","message":str(e)}})

    # â”€â”€ Ollama Cloud routing â”€â”€
    if is_ollama_model(nim_model):
        ollama_name = get_ollama_model_name(nim_model)
        if not OLLAMA_API_KEY:
            print(f"  [OLLAMA ERROR] OLLAMA_API_KEY not set â€” cannot route to Ollama Cloud")
            return JSONResponse(status_code=401,
                content={"error":{"type":"authentication_error","message":"OLLAMA_API_KEY environment variable is not set. Set it to use Ollama Cloud models."}})
        print(f"  [OLLAMA] Routing to Ollama Cloud: {ollama_name}")
        ollama_headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}", "Content-Type": "application/json"}

        # Convert OpenAI-format messages to Ollama-native format
        ollama_messages = []
        for m in oai_body.get("messages", []):
            m = safe_dict(m)
            role = m.get("role", "user")

            if role == "tool":
                # Ollama expects tool results as role:"tool" with content as string
                ollama_messages.append({
                    "role": "tool",
                    "content": str(m.get("content", "") or ""),
                })
                continue

            if role == "assistant" and "tool_calls" in m:
                # Ollama expects tool_calls with arguments as dict (not JSON string)
                ollama_tcs = []
                for tc in (m.get("tool_calls") or []):
                    tc = safe_dict(tc)
                    fn = safe_dict(tc.get("function"))
                    args = fn.get("arguments", "{}")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    ollama_tcs.append({
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args,
                        }
                    })
                assistant_msg = {"role": "assistant", "content": m.get("content") or ""}
                if ollama_tcs:
                    assistant_msg["tool_calls"] = ollama_tcs
                ollama_messages.append(assistant_msg)
                continue

            # Regular user/system/assistant messages â€” ensure content is a string
            content = m.get("content")
            if content is None:
                content = ""
            elif isinstance(content, list):
                # OpenAI multi-part content â†’ flatten to string
                parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        parts.append(part.get("text", ""))
                    elif isinstance(part, str):
                        parts.append(part)
                content = "\n".join(parts)
            ollama_messages.append({"role": role, "content": str(content)})

        # Build Ollama native API request body (always non-streaming; we synthesize SSE)
        ollama_body = {
            "model": ollama_name,
            "messages": ollama_messages,
            "stream": False,
        }
        # Forward tools if present â€” convert OpenAI tool schema to Ollama format
        oai_tools = oai_body.get("tools")
        if oai_tools:
            ollama_tools = []
            for t in oai_tools:
                t = safe_dict(t)
                fn = safe_dict(t.get("function"))
                ollama_tools.append({
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {}),
                    }
                })
            ollama_body["tools"] = ollama_tools
        if oai_body.get("temperature") is not None:
            ollama_body["temperature"] = oai_body["temperature"]
        if oai_body.get("max_tokens") is not None:
            ollama_body["num_predict"] = oai_body["max_tokens"]
        try:
            client = get_shared_client()
            resp = await client.post(f"{OLLAMA_BASE_URL}/api/chat", json=ollama_body, headers=ollama_headers)
            if resp.status_code != 200:
                print(f"  [OLLAMA ERROR] status={resp.status_code} body={resp.text[:300]}")
                return JSONResponse(status_code=resp.status_code,
                    content={"error":{"type":"api_error","message":resp.text}})
            ollama_resp = resp.json()
            # Convert Ollama native response to OpenAI format
            oai_resp = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "model": ollama_name,
                "choices": [{
                    "index": 0,
                    "message": ollama_resp.get("message", {"role": "assistant", "content": ""}),
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": ollama_resp.get("prompt_eval_count", 0) or 0,
                    "completion_tokens": ollama_resp.get("eval_count", 0) or 0,
                    "total_tokens": (ollama_resp.get("prompt_eval_count", 0) or 0) + (ollama_resp.get("eval_count", 0) or 0),
                },
            }
            # Handle tool_calls: Ollama returns arguments as dict, OpenAI expects JSON string
            msg = oai_resp["choices"][0]["message"]
            if "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    if isinstance(fn.get("arguments"), dict):
                        fn["arguments"] = json.dumps(fn["arguments"])
                    if "id" not in tc:
                        tc["id"] = f"call_{uuid.uuid4().hex[:12]}"
                    tc["type"] = "function"
                oai_resp["choices"][0]["finish_reason"] = "tool_calls"
            result = openai_to_anthropic_response(oai_resp, original_model, tool_name_mapping)
            for c in result.get("content", []):
                if safe_get(c, "type") == "tool_use":
                    print(f"  [TOOL_CALL] {safe_get(c, 'name')}({json.dumps(safe_get(c, 'input', {}))[:100]})")

            # If Claude Code requested streaming, synthesize Anthropic SSE from non-streaming response
            if is_stream:
                async def ollama_sse_generator():
                    msg_id = result.get("id", f"msg_{uuid.uuid4().hex[:24]}")
                    # message_start
                    yield sse("message_start", {"type":"message_start","message":{"id":msg_id,"type":"message","role":"assistant","model":original_model,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":result.get("usage",{}).get("input_tokens",0),"output_tokens":0}}})
                    # Emit each content block
                    for idx, block in enumerate(result.get("content", [])):
                        block_type = block.get("type", "text")
                        if block_type == "text":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"text","text":""}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"text_delta","text":block.get("text","")}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                        elif block_type == "tool_use":
                            yield sse("content_block_start", {"type":"content_block_start","index":idx,"content_block":{"type":"tool_use","id":block.get("id",""),"name":block.get("name",""),"input":{}}})
                            yield sse("content_block_delta", {"type":"content_block_delta","index":idx,"delta":{"type":"input_json_delta","partial_json":json.dumps(block.get("input",{}))}})
                            yield sse("content_block_stop", {"type":"content_block_stop","index":idx})
                    # message_delta with stop reason
                    yield sse("message_delta", {"type":"message_delta","delta":{"stop_reason":result.get("stop_reason","end_turn"),"stop_sequence":None},"usage":{"output_tokens":result.get("usage",{}).get("output_tokens",0)}})
                    yield sse("message_stop", {"type":"message_stop"})
                return StreamingResponse(
                    ollama_sse_generator(),
                    media_type="text/event-stream",
                    headers={"Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"})
            return JSONResponse(content=result)
        except httpx.ReadTimeout:
            print(f"  [OLLAMA TIMEOUT] Model {ollama_name} timed out after {TIMEOUT}s")
            return JSONResponse(status_code=408,
                content={"error":{"type":"timeout_error","message":f"Ollama model {ollama_name} timed out."}})
        except Exception as e:
            print(f"  [OLLAMA EXCEPTION] {type(e).__name__}: {e}")
            traceback.print_exc()
            return JSONResponse(status_code=500,
                content={"error":{"type":"api_error","message":str(e)}})

    # â”€â”€ NIM routing â”€â”€
    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"}

    if is_stream:
        return StreamingResponse(
            stream_response(oai_body, headers, original_model, tool_name_mapping),
            media_type="text/event-stream",
            headers={"Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"})

    return await send_nim_completion_with_fallback(oai_body, headers, original_model, tool_name_mapping)

        except RETRIABLE_ERRORS as e:
            last_err = e
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  [RETRY {attempt+1}/{MAX_RETRIES}] {type(e).__name__}: {e} â€” retrying in {delay}s")
            await asyncio.sleep(delay)
            continue
        except httpx.ReadTimeout:
            print(f"  [TIMEOUT] Model {nim_model} timed out after {TIMEOUT}s")
            return JSONResponse(status_code=408,
                content={"error":{"type":"timeout_error","message":f"Model {nim_model} timed out."}})
        except Exception as e:
            print(f"  [EXCEPTION] {type(e).__name__}: {e}")
            traceback.print_exc()
            return JSONResponse(status_code=500,
                content={"error":{"type":"api_error","message":str(e)}})
    # All retries exhausted
    print(f"  [FAILED] All {MAX_RETRIES} retries exhausted for {nim_model}: {last_err}")
    return JSONResponse(status_code=502,
        content={"error":{"type":"api_error","message":f"Connection failed after {MAX_RETRIES} retries: {last_err}"}})

class UpstreamHTTPError(Exception):
    def __init__(self, status_code: int, body: str, model: str):
        super().__init__(f"Upstream {model} returned HTTP {status_code}: {body[:200]}")
        self.status_code = status_code
        self.body = body
        self.model = model

class UpstreamConnectionError(Exception):
    pass

async def _read_response_text(resp) -> str:
    try:
        raw = await resp.aread()
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)
    except Exception:
        try:
            chunks = []
            async for chunk in resp.aiter_text():
                chunks.append(chunk)
            return "".join(chunks)
        except Exception as ex:
            return f"<failed to read response body: {type(ex).__name__}: {ex}>"

async def open_upstream_stream_with_retries(oai_body, headers, route: str = "tool", prefer_fast: bool = False):
    """Open an upstream stream with retries/fallback before any downstream SSE is emitted."""
    initial_model = oai_body.get("model", "")
    chain = build_fallback_chain(initial_model, route=route, prefer_fast=prefer_fast)
    if not chain:
        chain = [initial_model]
    last_err = None

    for upstream_model in chain:
        for attempt in range(MAX_RETRIES):
            body_attempt = dict(oai_body)
            body_attempt["model"] = upstream_model
            resp_ctx = None
            try:
                client = get_shared_client()
                resp_ctx = client.stream("POST", f"{NIM_BASE_URL}/chat/completions", json=body_attempt, headers=headers)
                resp = await resp_ctx.__aenter__()
                if resp.status_code == 200:
                    oai_body["model"] = upstream_model
                    record_model_success(upstream_model)
                    if upstream_model != initial_model:
                        print(f"  [STREAM FALLBACK] {initial_model} -> {upstream_model}")
                    return resp_ctx, resp, upstream_model

                err = await _read_response_text(resp)
                print(f"  [STREAM ERROR] model={upstream_model} status={resp.status_code} body={err[:300]}")
                if resp_ctx:
                    await resp_ctx.__aexit__(None, None, None)
                if resp.status_code in RETRIABLE_STATUS_CODES:
                    record_model_failure(upstream_model, str(resp.status_code))
                    last_err = UpstreamHTTPError(resp.status_code, err, upstream_model)
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    print(f"  [STREAM RETRY {attempt+1}/{MAX_RETRIES}] HTTP {resp.status_code} retrying in {delay}s")
                    await asyncio.sleep(delay)
                    continue
                raise UpstreamHTTPError(resp.status_code, err, upstream_model)
            except RETRIABLE_ERRORS as e:
                last_err = e
                record_model_failure(upstream_model, "5xx")
                if resp_ctx:
                    try:
                        await resp_ctx.__aexit__(None, None, None)
                    except Exception:
                        pass
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                print(f"  [STREAM RETRY {attempt+1}/{MAX_RETRIES}] {type(e).__name__}: {e} retrying in {delay}s")
                await asyncio.sleep(delay)
                continue
    raise UpstreamConnectionError(f"Could not open upstream stream after retries/fallback: {last_err}")

async def send_nim_completion_with_fallback(oai_body, headers, original_model, tool_name_mapping=None):
    has_tools = bool(oai_body.get("tools"))
    route = "tool" if has_tools else "chat"
    chain = build_fallback_chain(oai_body.get("model", ""), route=route)
    if not chain:
        chain = [oai_body.get("model", "")]
    allowed_tool_names = get_allowed_tool_names(oai_body)
    last_err = None

    for upstream_model in chain:
        strict_retry_used = False
        attempt = 0
        while attempt < MAX_RETRIES:
            body_attempt = dict(oai_body)
            body_attempt["model"] = upstream_model
            try:
                client = get_shared_client()
                resp = await client.post(f"{NIM_BASE_URL}/chat/completions", json=body_attempt, headers=headers)
                if resp.status_code != 200:
                    err_text = resp.text
                    print(f"  [NIM ERROR] model={upstream_model} status={resp.status_code} body={err_text[:300]}")
                    if resp.status_code in RETRIABLE_STATUS_CODES:
                        record_model_failure(upstream_model, str(resp.status_code))
                        last_err = UpstreamHTTPError(resp.status_code, err_text, upstream_model)
                        delay = RETRY_BASE_DELAY * (2 ** attempt)
                        await asyncio.sleep(delay)
                        attempt += 1
                        continue
                    return JSONResponse(status_code=resp.status_code, content={"error": {"type": "api_error", "message": err_text}})

                resp_json = resp.json()
                ModelAdapterRegistry.apply_response_patches(original_model, resp_json)
                valid, validation_errors = validate_openai_tool_calls(resp_json, allowed_tool_names)
                if not valid:
                    reason = "blank_tool_name" if any("blank tool name" in e for e in validation_errors) else "malformed_tool_call"
                    record_model_failure(upstream_model, reason)
                    print(f"  [TOOL VALIDATION] model={upstream_model} errors={validation_errors}")
                    can_strict_retry = has_tools and not strict_retry_used and body_attempt.get("tool_choice") != "none"
                    if can_strict_retry:
                        strict_retry_used = True
                        oai_body = dict(oai_body)
                        oai_body["tool_choice"] = "required"
                        print(f"  [TOOL VALIDATION] Retrying {upstream_model} once with required tool_choice.")
                        continue
                    last_err = "; ".join(validation_errors)
                    break

                record_model_success(upstream_model)
                if upstream_model != resolve_model(original_model):
                    print(f"  [NIM FALLBACK] {resolve_model(original_model)} -> {upstream_model}")
                result = openai_to_anthropic_response(resp_json, original_model, tool_name_mapping)
                for c in result.get("content", []):
                    if safe_get(c, "type") == "tool_use":
                        print(f"  [TOOL_CALL] {safe_get(c, 'name')}({json.dumps(safe_get(c, 'input', {}))[:100]})")
                return JSONResponse(content=result)
            except RETRIABLE_ERRORS as e:
                last_err = e
                record_model_failure(upstream_model, "5xx")
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                print(f"  [RETRY {attempt+1}/{MAX_RETRIES}] model={upstream_model} {type(e).__name__}: {e} retrying in {delay}s")
                await asyncio.sleep(delay)
                attempt += 1
                continue
            except Exception as e:
                print(f"  [EXCEPTION] {type(e).__name__}: {e}")
                traceback.print_exc()
                return JSONResponse(status_code=500, content={"error": {"type": "api_error", "message": str(e)}})
            attempt += 1

    print(f"  [FAILED] Fallback exhausted for {oai_body.get('model')}: {last_err}")
    return JSONResponse(status_code=502, content={"error": {"type": "api_error", "message": f"Fallback exhausted: {last_err}"}})

async def stream_response(oai_body, headers, model, tool_name_mapping=None):
    """Stream: translate OpenAI SSE â†’ Anthropic SSE with tool call support. # MCP_PHASE3"""
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    block_index = 0
    current_tool_calls = {}  # tc_idx -> {id, name, args, block_index, started}
    text_block_started = False
    output_tokens = 0
    stop_reason = "end_turn"
    emitted_tool_use = False

    # MCP_PHASE3: Thinking states
    is_thinking = False
    thinking_block_emitted = False
    strip_thinking = os.environ.get("STRIP_THINKING", "true").lower() == "true"

    oai_body["stream"] = True
    oai_body["stream_options"] = {"include_usage": True}

    # Retry loop for transient connection/DNS errors
    connected = False
    last_err = None
    try:
        resp_ctx, resp, upstream_model = await open_upstream_stream_with_retries(
            oai_body,
            headers,
            route="tool" if oai_body.get("tools") else "chat",
        )
        connected = True
    except Exception as open_err:
        print(f"  [STREAM FAILED] {type(open_err).__name__}: {open_err}")
        yield sse("message_start", {"type":"message_start","message":{"id":msg_id,"type":"message","role":"assistant","model":model,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":0,"output_tokens":0}}})
        yield sse("ping", {"type":"ping"})
        yield sse("content_block_start", {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})
        yield sse("content_block_delta", {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":f"[Connection Error after retries: {open_err}]"}})
        yield sse("content_block_stop", {"type":"content_block_stop","index":0})
        yield sse("message_delta", {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":None},"usage":{"output_tokens":0}})
        yield sse("message_stop", {"type":"message_stop"})
        return

    yield sse("message_start", {"type":"message_start","message":{"id":msg_id,"type":"message","role":"assistant","model":model,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":0,"output_tokens":0}}})
    yield sse("ping", {"type":"ping"})

    for attempt in range(0):
        try:
            client = get_shared_client()
            resp_ctx = client.stream("POST", f"{NIM_BASE_URL}/chat/completions", json=oai_body, headers=headers)
            resp = await resp_ctx.__aenter__()
            connected = True
            break
        except RETRIABLE_ERRORS as e:
            last_err = e
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  [STREAM RETRY {attempt+1}/{MAX_RETRIES}] {type(e).__name__}: {e} â€” retrying in {delay}s")
            await asyncio.sleep(delay)
            continue
        except Exception as e:
            last_err = e
            break

    if not connected:
        print(f"  [STREAM FAILED] Could not connect after {MAX_RETRIES} retries: {last_err}")
        yield sse("content_block_start", {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})
        yield sse("content_block_delta", {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":f"[Connection Error after {MAX_RETRIES} retries: {last_err}]"}})
        yield sse("content_block_stop", {"type":"content_block_stop","index":0})
        block_index = 1
    else:
        try:
            if resp.status_code != 200:
                err = ""
                async for c in resp.aiter_text(): err += c
                print(f"  [STREAM ERROR] status={resp.status_code} body={err[:300]}")
                yield sse("content_block_start", {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})
                yield sse("content_block_delta", {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":f"[Error {resp.status_code}: {err[:200]}]"}})
                yield sse("content_block_stop", {"type":"content_block_stop","index":0})
                block_index = 1
            else:
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "): continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]": break
                    try: chunk = json.loads(data_str)
                    except: continue

                    # Process each chunk inside its own try/except
                    try:
                        chunk = safe_dict(chunk)

                        # Usage tracking
                        usage_obj = chunk.get("usage")
                        if usage_obj is not None and isinstance(usage_obj, dict):
                            output_tokens = usage_obj.get("completion_tokens", output_tokens) or output_tokens

                        choices = chunk.get("choices")
                        if not choices or not isinstance(choices, list):
                            continue
                        c0 = choices[0]
                        if c0 is None:
                            continue
                        c0 = safe_dict(c0)
                        delta = safe_dict(c0.get("delta"))
                        finish = c0.get("finish_reason")

                        # MCP_PHASE3: Qwen/Kimi/Nemotron thinking stream detection
                        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                        text = delta.get("content") or ""

                        # For reasoning_content API field: only mark as reasoning if text is NOT
                        # also present in the same chunk (transition chunks have both)
                        is_reasoning_chunk = bool(reasoning) and not text

                        if "<think>" in text:
                            is_thinking = True
                            if strip_thinking:
                                parts = text.split("<think>", 1)
                                text = parts[0]

                        if is_thinking:
                            is_reasoning_chunk = True
                            if "</think>" in text:
                                is_thinking = False
                                if strip_thinking:
                                    parts = text.split("</think>", 1)
                                    text = parts[1] if len(parts) > 1 else ""
                                    is_reasoning_chunk = False

                        if is_reasoning_chunk:
                            # If we are stripping thinking tokens, completely skip emission
                            if strip_thinking:
                                continue
                            else:
                                # Non-stripped: emit reasoning block as text block
                                if not thinking_block_emitted:
                                    yield sse("content_block_start", {"type":"content_block_start","index":block_index,"content_block":{"type":"text","text":""}})
                                    text_block_started = True
                                    thinking_block_emitted = True
                                
                                val_to_emit = reasoning if reasoning else text
                                if not reasoning:
                                    val_to_emit = val_to_emit.replace("<think>", "").replace("</think>", "")
                                if val_to_emit:
                                    yield sse("content_block_delta", {"type":"content_block_delta","index":block_index,"delta":{"type":"text_delta","text":val_to_emit}})
                                continue

                        # Text content
                        if text != "":
                            if not text_block_started:
                                yield sse("content_block_start", {"type":"content_block_start","index":block_index,"content_block":{"type":"text","text":""}})
                                text_block_started = True
                            yield sse("content_block_delta", {"type":"content_block_delta","index":block_index,"delta":{"type":"text_delta","text":text}})

                        # Tool calls
                        raw_tool_calls = delta.get("tool_calls")
                        if raw_tool_calls and isinstance(raw_tool_calls, list):
                            for tc in raw_tool_calls:
                                if tc is None:
                                    continue
                                tc = safe_dict(tc)
                                tc_idx = tc.get("index", 0) or 0
                                tc_id = tc.get("id")
                                fn = safe_dict(tc.get("function"))
                                fn_name = fn.get("name") or ""
                                fn_args = fn.get("arguments") or ""

                                tc_state = current_tool_calls.get(tc_idx)
                                if tc_state is None:
                                    if not tc_id and not fn_name and not fn_args:
                                        continue
                                    tc_state = {
                                        "id": tc_id or f"call_{uuid.uuid4().hex[:24]}",
                                        "name": "",
                                        "args": "",
                                        "block_index": None,
                                        "started": False,
                                    }
                                    current_tool_calls[tc_idx] = tc_state
                                elif tc_id and not tc_state.get("id"):
                                    tc_state["id"] = tc_id

                                if fn_name:
                                    original_fn_name = fn_name
                                    if tool_name_mapping and fn_name in tool_name_mapping:
                                        original_fn_name = tool_name_mapping[fn_name]
                                    tc_state["name"] = original_fn_name

                                if fn_args:
                                    tc_state["args"] += fn_args

                                if not tc_state["started"]:
                                    # Some NIM streams send id/arguments before name.
                                    # Wait until the function name is known so Claude
                                    # Code never receives a blank-name tool_use block.
                                    if not tc_state["name"]:
                                        continue

                                    if text_block_started:
                                        yield sse("content_block_stop", {"type":"content_block_stop","index":block_index})
                                        block_index += 1
                                        text_block_started = False

                                    tc_state["block_index"] = block_index
                                    tc_state["started"] = True
                                    emitted_tool_use = True
                                    print(f"  [STREAM TOOL_CALL] {tc_state['name']} (id={tc_state['id']})")
                                    yield sse("content_block_start", {"type":"content_block_start","index":block_index,"content_block":{"type":"tool_use","id":tc_state["id"],"name":tc_state["name"]}})
                                    block_index += 1

                                    if tc_state["args"]:
                                        yield sse("content_block_delta", {"type":"content_block_delta","index":tc_state["block_index"],"delta":{"type":"input_json_delta","partial_json":tc_state["args"]}})
                                elif fn_args:
                                    yield sse("content_block_delta", {"type":"content_block_delta","index":tc_state["block_index"],"delta":{"type":"input_json_delta","partial_json":fn_args}})

                        if finish:
                            if finish == "tool_calls": stop_reason = "tool_use" if emitted_tool_use else "end_turn"
                            elif finish == "length": stop_reason = "max_tokens"
                            break

                    except Exception as chunk_err:
                        print(f"  [CHUNK ERROR] {type(chunk_err).__name__}: {chunk_err}")
                        print(f"  [CHUNK DATA] {data_str[:200]}")
                        continue

        except httpx.ReadTimeout:
            print(f"  [STREAM TIMEOUT] Model timed out after {TIMEOUT}s")
            if not text_block_started:
                yield sse("content_block_start", {"type":"content_block_start","index":block_index,"content_block":{"type":"text","text":""}})
                text_block_started = True
            yield sse("content_block_delta", {"type":"content_block_delta","index":block_index,"delta":{"type":"text_delta","text":f"[Timeout: model did not respond within {TIMEOUT}s]"}})
        except Exception as e:
            print(f"  [STREAM EXCEPTION] {type(e).__name__}: {e}")
            if not text_block_started:
                yield sse("content_block_start", {"type":"content_block_start","index":block_index,"content_block":{"type":"text","text":""}})
                text_block_started = True
            yield sse("content_block_delta", {"type":"content_block_delta","index":block_index,"delta":{"type":"text_delta","text":f"[Bridge Error: {type(e).__name__}: {e}]"}})
        finally:
            # Close the streaming response context
            try:
                await resp_ctx.__aexit__(None, None, None)
            except Exception:
                pass

    # Close any open text block
    if text_block_started:
        yield sse("content_block_stop", {"type":"content_block_stop","index":block_index})
        block_index += 1

    # Close any open tool call blocks
    for tc_idx, tc_info in current_tool_calls.items():
        if not tc_info.get("started"):
            print(f"  [STREAM TOOL_CALL SKIP] Missing function name for id={tc_info.get('id', '?')}")
            continue
        bi = tc_info["block_index"]
        yield sse("content_block_stop", {"type":"content_block_stop","index":bi})
        if bi >= block_index:
            block_index = bi + 1

    # If no blocks were emitted at all, emit an empty text block
    if block_index == 0 and not text_block_started and not emitted_tool_use:
        yield sse("content_block_start", {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})
        yield sse("content_block_stop", {"type":"content_block_stop","index":0})

    yield sse("message_delta", {"type":"message_delta","delta":{"stop_reason":stop_reason,"stop_sequence":None},"usage":{"output_tokens":output_tokens}})
    yield sse("message_stop", {"type":"message_stop"})

def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

# â”€â”€â”€ OpenAI pass-through â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    body = safe_dict(body)
    body["model"] = resolve_model(body.get("model",""))
    for msg in (body.get("messages",[]) or []):
        if msg is None: continue
        if isinstance(safe_get(msg, "content"), list):
            msg["content"] = flatten_content(msg["content"])
    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            client = get_shared_client()
            resp = await client.post(f"{NIM_BASE_URL}/chat/completions", json=body, headers=headers)
            return JSONResponse(status_code=resp.status_code, content=resp.json())
        except RETRIABLE_ERRORS as e:
            last_err = e
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            print(f"  [PASSTHROUGH RETRY {attempt+1}/{MAX_RETRIES}] {type(e).__name__}: {e} â€” retrying in {delay}s")
            await asyncio.sleep(delay)
            continue
        except Exception as e:
            print(f"  [PASSTHROUGH ERROR] {type(e).__name__}: {e}")
            return JSONResponse(status_code=500,
                content={"error":{"type":"api_error","message":str(e)}})
    print(f"  [PASSTHROUGH FAILED] All {MAX_RETRIES} retries exhausted: {last_err}")
    return JSONResponse(status_code=502,
        content={"error":{"type":"api_error","message":f"Connection failed after {MAX_RETRIES} retries: {last_err}"}})

# â”€â”€â”€ Main â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
if __name__ == "__main__":
    print("=" * 68)
    print("  NIM + Ollama Cloud Bridge for Claude CLI")
    print("=" * 68)
    print(f"  Port           : {PORT}")
    print(f"  NIM Tool models: {len(TOOL_CALLING_MODELS)} (agentic)")
    print(f"  NIM Chat models: {len(CHAT_ONLY_MODELS)} (no tool calling)")
    print(f"  Ollama Cloud   : {len(OLLAMA_ALIASES)} models {'(API key set)' if OLLAMA_API_KEY else '(NO API KEY)'}")
    gemini_status = "(API key set)" if GEMINI_API_KEY else "(NO API KEY)"
    print(f"  Gemini         : {len(GEMINI_ALIASES)} models {gemini_status}")
    print(f"  Total aliases  : {len(MODEL_ALIASES)}")
    print()
    print("  Claude CLI Slot Mappings:")
    slot_labels = {
        "claude-opus-4-6":           "Opus  ",
        "claude-sonnet-4-6":         "Sonnet",
        "claude-haiku-4-5-20251001": "Haiku ",
    }
    for alias in slot_labels:
        nim = MODEL_ALIASES[alias]
        label = slot_labels[alias]
        short = nim.replace("gemini::", "").replace("ollama::", "")
        print(f"    {label} -> {short}")
    print()
    print("  Gateway Discovery Models (use /model in Claude Code):")
    for i, alias in enumerate(TOOL_CALLING_ALIASES[:5], 1):
        display = MODEL_DISPLAY.get(alias, alias)
        print(f"    {i}. {display}")
    if len(TOOL_CALLING_ALIASES) > 5:
        print(f"    ... and {len(TOOL_CALLING_ALIASES) - 5} more NIM tool-calling models")
    print(f"    + {len(CHAT_ONLY_ALIASES)} NIM chat-only models")
    print(f"    + {len(OLLAMA_ALIASES)} Ollama Cloud models")
    print(f"    + {len(GEMINI_ALIASES)} Google Gemini models")
    print()
    print("  Set NIM_BRIDGE_EXPOSE_ADVANCED_MODELS=false to hide Gemini/Ollama/chat-only aliases")
    print("=" * 68)
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")

