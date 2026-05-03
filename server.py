"""
NVIDIA NIM Bridge for Claude CLI — with full tool calling support.
Translates Anthropic Messages API ↔ OpenAI Chat Completions API.
"""
import os, json, uuid, time, traceback
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn

# ─── Config ──────────────────────────────────────────────────────────────────
NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
if not NVIDIA_API_KEY:
    raise RuntimeError("Set NVIDIA_API_KEY environment variable before running the bridge.")
NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
PORT = int(os.environ.get("NIM_PORT", 4000))
TIMEOUT = 300

MODEL_ALIASES = {
    "claude-opus-4-6":           "minimaxai/minimax-m2.5",
    "claude-sonnet-4-6":         "mistralai/devstral-2-123b-instruct-2512",
    "claude-haiku-4-5-20251001": "qwen/qwen3.5-122b-a10b",
}

# Agentic models only — all support function/tool calling
NIM_MODELS = [
    # ── Kimi ──
    "moonshotai/kimi-k2-instruct",
    "moonshotai/kimi-k2-instruct-0905",
    "moonshotai/kimi-k2-thinking",
    "moonshotai/kimi-k2.6",
    # ── Nemotron ──
    "mistralai/mistral-nemotron",
    "nvidia/llama-3.1-nemotron-51b-instruct",
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "nvidia/llama-3.1-nemotron-nano-8b-v1",
    "nvidia/llama-3.1-nemotron-nano-vl-8b-v1",
    "nvidia/llama-3.1-nemotron-ultra-253b-v1",
    "nvidia/llama-3.3-nemotron-super-49b-v1",
    "nvidia/llama-3.3-nemotron-super-49b-v1.5",
    "nvidia/nemotron-3-nano-30b-a3b",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/nemotron-4-340b-instruct",
    "nvidia/nemotron-mini-4b-instruct",
    "nvidia/nemotron-nano-12b-v2-vl",
    "nvidia/nemotron-nano-3-30b-a3b",
    "nvidia/nvidia-nemotron-nano-9b-v2",
    # ── Mistral ──
    "mistralai/codestral-22b-instruct-v0.1",
    "mistralai/devstral-2-123b-instruct-2512",
    "mistralai/magistral-small-2506",
    "mistralai/ministral-14b-instruct-2512",
    "mistralai/mistral-7b-instruct-v0.3",
    "mistralai/mistral-large",
    "mistralai/mistral-large-2-instruct",
    "mistralai/mistral-large-3-675b-instruct-2512",
    "mistralai/mistral-medium-3-instruct",
    "mistralai/mistral-medium-3.5-128b",
    "mistralai/mistral-small-4-119b-2603",
    "mistralai/mixtral-8x22b-instruct-v0.1",
    "mistralai/mixtral-8x22b-v0.1",
    "mistralai/mixtral-8x7b-instruct-v0.1",
    "nv-mistralai/mistral-nemo-12b-instruct",
    "nvidia/mistral-nemo-minitron-8b-8k-instruct",
    # ── Qwen ──
    "qwen/qwen2.5-coder-32b-instruct",
    "qwen/qwen3-coder-480b-a35b-instruct",
    "qwen/qwen3-next-80b-a3b-instruct",
    "qwen/qwen3-next-80b-a3b-thinking",
    "qwen/qwen3.5-122b-a10b",
    "qwen/qwen3.5-397b-a17b",
    # ── DeepSeek ──
    "deepseek-ai/deepseek-coder-6.7b-instruct",
    "deepseek-ai/deepseek-v3.1-terminus",
    "deepseek-ai/deepseek-v3.2",
    "deepseek-ai/deepseek-v4-flash",
    "deepseek-ai/deepseek-v4-pro",
    # ── GLM ──
    "z-ai/glm-5.1",
    "z-ai/glm4.7",
    "z-ai/glm5",
    # ── MiniMax ──
    "minimaxai/minimax-m2.5",
    "minimaxai/minimax-m2.7",
]

def resolve_model(name): return MODEL_ALIASES.get(name, name)

# ─── Safe accessor helpers ───────────────────────────────────────────────────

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

# ─── Anthropic → OpenAI translation ─────────────────────────────────────────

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

def anthropic_tools_to_openai(tools):
    """Convert Anthropic tool definitions to OpenAI function format."""
    if not tools: return None
    oai_tools = []
    for t in tools:
        if t is None: continue
        oai_tools.append({
            "type": "function",
            "function": {
                "name": safe_get(t, "name", ""),
                "description": safe_get(t, "description", ""),
                "parameters": safe_get(t, "input_schema", {}),
            }
        })
    return oai_tools if oai_tools else None

def anthropic_msgs_to_openai(messages):
    """Convert Anthropic messages (with tool_use/tool_result) to OpenAI format."""
    oai_msgs = []
    if not messages: return oai_msgs

    for msg in messages:
        if msg is None: continue
        msg = safe_dict(msg)
        role = msg.get("role","user")
        content = msg.get("content","")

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
        text_parts = []
        tool_calls = []
        tool_results = []

        for block in content:
            if not isinstance(block, dict): continue
            btype = block.get("type","")

            if btype == "text":
                text_parts.append(block.get("text","") or "")
            elif btype == "tool_use":
                tool_calls.append({
                    "id": block.get("id", f"call_{uuid.uuid4().hex[:8]}"),
                    "type": "function",
                    "function": {
                        "name": block.get("name","") or "",
                        "arguments": json.dumps(block.get("input",{}) or {}),
                    }
                })
            elif btype == "tool_result":
                rc = block.get("content","")
                if rc is None:
                    rc = ""
                elif isinstance(rc, list):
                    rc = "\n".join(
                        safe_get(x, "text", "")
                        for x in rc if isinstance(x, dict)
                    )
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id","") or "",
                    "content": str(rc),
                })

        if role == "assistant":
            m = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else None}
            if tool_calls: m["tool_calls"] = tool_calls
            oai_msgs.append(m)
        elif tool_results:
            # User message with tool_results → emit each as role=tool
            if text_parts:
                oai_msgs.append({"role": "user", "content": "\n".join(text_parts)})
            for tr in tool_results:
                oai_msgs.append(tr)
        else:
            oai_msgs.append({"role": "user", "content": "\n".join(text_parts) if text_parts else ""})

    return oai_msgs

def anthropic_to_openai(body):
    """Full Anthropic request → OpenAI request conversion."""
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
    for k in ("temperature","top_p"):
        if k in body and body[k] is not None: oai[k] = body[k]
    if "stop_sequences" in body: oai["stop"] = body["stop_sequences"]
    return oai

# ─── OpenAI → Anthropic response translation ────────────────────────────────

def openai_to_anthropic_response(oai_resp, model):
    """Convert OpenAI response (with tool_calls) to Anthropic format."""
    oai_resp = safe_dict(oai_resp)
    choices = oai_resp.get("choices") or []
    choice = safe_dict(choices[0]) if choices else {}
    msg = safe_dict(choice.get("message"))
    usage = safe_dict(oai_resp.get("usage"))

    content = []
    msg_content = msg.get("content")
    if msg_content:
        content.append({"type":"text","text": str(msg_content)})

    for tc in (msg.get("tool_calls") or []):
        if tc is None: continue
        tc = safe_dict(tc)
        fn = safe_dict(tc.get("function"))
        try: inp = json.loads(fn.get("arguments","{}") or "{}")
        except: inp = {}
        content.append({
            "type": "tool_use",
            "id": tc.get("id", f"toolu_{uuid.uuid4().hex[:12]}") or f"toolu_{uuid.uuid4().hex[:12]}",
            "name": fn.get("name","") or "",
            "input": inp,
        })

    if not content:
        content = [{"type":"text","text":""}]

    stop = "end_turn"
    fr = choice.get("finish_reason","") or ""
    if fr == "tool_calls": stop = "tool_use"
    elif fr == "length": stop = "max_tokens"

    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message", "role": "assistant", "model": model,
        "content": content,
        "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": usage.get("prompt_tokens",0) or 0,
                  "output_tokens": usage.get("completion_tokens",0) or 0},
    }

# ─── FastAPI App ─────────────────────────────────────────────────────────────

app = FastAPI(title="NIM Bridge")

@app.get("/v1/models")
@app.get("/models")
async def list_models():
    data = [{"id":a,"object":"model","owned_by":"nim-bridge"} for a in MODEL_ALIASES]
    data += [{"id":m,"object":"model","owned_by":"nvidia-nim"} for m in NIM_MODELS]
    return {"object":"list","data":data}

@app.get("/health")
async def health(): return {"status":"healthy"}

@app.post("/v1/messages")
async def messages(request: Request):
    body = await request.json()
    original_model = body.get("model","")
    is_stream = body.get("stream", False)
    oai_body = anthropic_to_openai(body)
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

    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"}

    if is_stream:
        return StreamingResponse(
            stream_response(oai_body, headers, original_model),
            media_type="text/event-stream",
            headers={"Cache-Control":"no-cache","Connection":"keep-alive","X-Accel-Buffering":"no"})

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(f"{NIM_BASE_URL}/chat/completions", json=oai_body, headers=headers)
            if resp.status_code != 200:
                print(f"  [NIM ERROR] status={resp.status_code} body={resp.text[:300]}")
                return JSONResponse(status_code=resp.status_code,
                    content={"error":{"type":"api_error","message":resp.text}})
            resp_json = resp.json()
            result = openai_to_anthropic_response(resp_json, original_model)
            # Log tool calls in response
            for c in result.get("content", []):
                if safe_get(c, "type") == "tool_use":
                    print(f"  [TOOL_CALL] {safe_get(c, 'name')}({json.dumps(safe_get(c, 'input', {}))[:100]})")
            return JSONResponse(content=result)
    except httpx.ReadTimeout:
        print(f"  [TIMEOUT] Model {nim_model} timed out after {TIMEOUT}s")
        return JSONResponse(status_code=408,
            content={"error":{"type":"timeout_error","message":f"Model {nim_model} timed out."}})
    except Exception as e:
        print(f"  [EXCEPTION] {type(e).__name__}: {e}")
        traceback.print_exc()
        return JSONResponse(status_code=500,
            content={"error":{"type":"api_error","message":str(e)}})

async def stream_response(oai_body, headers, model):
    """Stream: translate OpenAI SSE → Anthropic SSE with tool call support."""
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    yield sse("message_start", {"type":"message_start","message":{"id":msg_id,"type":"message","role":"assistant","model":model,"content":[],"stop_reason":None,"stop_sequence":None,"usage":{"input_tokens":0,"output_tokens":0}}})
    yield sse("ping", {"type":"ping"})

    block_index = 0
    current_tool_calls = {}  # tc_idx -> {id, name, args, block_index}
    text_block_started = False
    output_tokens = 0
    stop_reason = "end_turn"

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            oai_body["stream"] = True
            # Also request stream_options for usage in streaming
            oai_body["stream_options"] = {"include_usage": True}
            async with client.stream("POST", f"{NIM_BASE_URL}/chat/completions", json=oai_body, headers=headers) as resp:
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
                        # so one bad chunk doesn't kill the whole stream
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

                            # Text content
                            text = delta.get("content")
                            if text is not None and text != "":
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

                                    if tc_id:  # New tool call starting
                                        # Close any open text block first
                                        if text_block_started:
                                            yield sse("content_block_stop", {"type":"content_block_stop","index":block_index})
                                            block_index += 1
                                            text_block_started = False

                                        # Close previous tool call block if exists at this index
                                        if current_tool_calls and tc_idx not in current_tool_calls:
                                            # A new tool call after a previous one — close prev block
                                            pass  # block_stop will be handled when we see the next tc_id or finish

                                        current_tool_calls[tc_idx] = {"id": tc_id, "name": fn_name, "args": "", "block_index": block_index}
                                        print(f"  [STREAM TOOL_CALL] {fn_name} (id={tc_id})")
                                        yield sse("content_block_start", {"type":"content_block_start","index":block_index,"content_block":{"type":"tool_use","id":tc_id,"name":fn_name}})

                                    if fn_args and tc_idx in current_tool_calls:
                                        current_tool_calls[tc_idx]["args"] += fn_args
                                        yield sse("content_block_delta", {"type":"content_block_delta","index":current_tool_calls[tc_idx]["block_index"],"delta":{"type":"input_json_delta","partial_json":fn_args}})

                            if finish:
                                if finish == "tool_calls": stop_reason = "tool_use"
                                elif finish == "length": stop_reason = "max_tokens"
                                break

                        except Exception as chunk_err:
                            # Log but don't crash the stream for individual chunk errors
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
        traceback.print_exc()
        if not text_block_started:
            yield sse("content_block_start", {"type":"content_block_start","index":block_index,"content_block":{"type":"text","text":""}})
            text_block_started = True
        yield sse("content_block_delta", {"type":"content_block_delta","index":block_index,"delta":{"type":"text_delta","text":f"[Bridge Error: {type(e).__name__}: {e}]"}})

    # Close any open text block
    if text_block_started:
        yield sse("content_block_stop", {"type":"content_block_stop","index":block_index})
        block_index += 1

    # Close any open tool call blocks
    for tc_idx, tc_info in current_tool_calls.items():
        bi = tc_info["block_index"]
        yield sse("content_block_stop", {"type":"content_block_stop","index":bi})
        if bi >= block_index:
            block_index = bi + 1

    # If no blocks were emitted at all, emit an empty text block
    if block_index == 0 and not text_block_started and not current_tool_calls:
        yield sse("content_block_start", {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}})
        yield sse("content_block_stop", {"type":"content_block_stop","index":0})

    yield sse("message_delta", {"type":"message_delta","delta":{"stop_reason":stop_reason,"stop_sequence":None},"usage":{"output_tokens":output_tokens}})
    yield sse("message_stop", {"type":"message_stop"})

def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"

# ─── OpenAI pass-through ────────────────────────────────────────────────────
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
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(f"{NIM_BASE_URL}/chat/completions", json=body, headers=headers)
            return JSONResponse(status_code=resp.status_code, content=resp.json())
    except Exception as e:
        print(f"  [PASSTHROUGH ERROR] {type(e).__name__}: {e}")
        return JSONResponse(status_code=500,
            content={"error":{"type":"api_error","message":str(e)}})

# ─── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  NVIDIA NIM Bridge for Claude CLI (Agentic)")
    print("=" * 60)
    print(f"  Port: {PORT} | Models: {len(NIM_MODELS)} agentic + {len(MODEL_ALIASES)} slots")
    for s,n in MODEL_ALIASES.items(): print(f"    {s} -> {n}")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
