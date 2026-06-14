#!/usr/bin/env python3
"""
Live Gemini tool-calling verification for the bridge.

Start the bridge first:
    python server.py

Then run:
    python verify_gemini_agents.py
"""

import argparse
import asyncio
import json
import os
from typing import Any

import httpx

os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")

try:
    import server
except Exception:
    server = None


BRIDGE_URL = "http://127.0.0.1:4000/v1/messages"

TEST_TOOLS = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a location.",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name, e.g. San Francisco",
                }
            },
            "required": ["location"],
        },
    }
]


def gemini_aliases() -> list[str]:
    if server is not None and getattr(server, "GEMINI_ALIASES", None):
        return list(server.GEMINI_ALIASES)
    return [
        "claude-gemini-2-5-flash",
        "claude-gemini-2-5-pro",
        "claude-gemini-2-0-flash",
        "claude-gemini-2-0-flash-lite",
        "claude-gemini-2-5-flash-lite",
    ]


def tool_use_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [b for b in message.get("content", []) if b.get("type") == "tool_use"]


def is_rate_limit_detail(detail: Any) -> bool:
    text = str(detail)
    return "RESOURCE_EXHAUSTED" in text or '"code": 429' in text or "HTTP 429" in text


async def post_message(client: httpx.AsyncClient, payload: dict[str, Any]) -> tuple[int, Any]:
    response = await client.post(BRIDGE_URL, json=payload)
    if response.status_code != 200:
        return response.status_code, response.text[:1000]
    return response.status_code, response.json()


async def verify_model(client: httpx.AsyncClient, model: str) -> dict[str, Any]:
    first_payload = {
        "model": model,
        "max_tokens": 256,
        "stream": False,
        "tools": TEST_TOOLS,
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [
            {"role": "user", "content": "Use the weather tool for San Francisco."}
        ],
    }

    first_status, first = await post_message(client, first_payload)
    if first_status != 200:
        if is_rate_limit_detail(first):
            return {"model": model, "status": "RATE_LIMIT", "stage": "tool_call", "detail": first}
        return {"model": model, "status": "FAIL", "stage": "tool_call", "detail": first}

    tool_uses = tool_use_blocks(first)
    if not tool_uses:
        return {
            "model": model,
            "status": "FAIL",
            "stage": "tool_call",
            "detail": f"stop={first.get('stop_reason')} content={first.get('content')}",
        }

    tool_use = tool_uses[0]
    second_payload = {
        "model": model,
        "max_tokens": 256,
        "stream": False,
        "tools": TEST_TOOLS,
        "messages": [
            {"role": "user", "content": "Use the weather tool for San Francisco."},
            {"role": "assistant", "content": [tool_use]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_use["id"],
                        "content": "Weather result: 65 F and clear.",
                    }
                ],
            },
        ],
    }

    second_status, second = await post_message(client, second_payload)
    if second_status != 200:
        if is_rate_limit_detail(second):
            return {"model": model, "status": "RATE_LIMIT", "stage": "tool_result", "detail": second}
        return {"model": model, "status": "FAIL", "stage": "tool_result", "detail": second}

    text_blocks = [b.get("text", "") for b in second.get("content", []) if b.get("type") == "text"]
    if not text_blocks:
        return {
            "model": model,
            "status": "FAIL",
            "stage": "tool_result",
            "detail": f"stop={second.get('stop_reason')} content={second.get('content')}",
        }

    return {
        "model": model,
        "status": "PASS",
        "tool": tool_use.get("name"),
        "backend_model": second.get("model"),
        "text": " ".join(text_blocks)[:120],
    }


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", help="Specific Gemini alias to test.")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    models = args.model or gemini_aliases()
    print("Gemini bridge verifier")
    print(f"Bridge URL: {BRIDGE_URL}")
    print(f"Models: {len(models)}")
    print(f"GEMINI_API_KEY set: {bool(os.environ.get('GEMINI_API_KEY'))}")

    async with httpx.AsyncClient(timeout=args.timeout) as client:
        try:
            health = await client.get("http://127.0.0.1:4000/health")
            print(f"Bridge health: HTTP {health.status_code}")
        except Exception as exc:
            print(f"Bridge is not reachable: {type(exc).__name__}: {exc}")
            return 2

        results = []
        for model in models:
            print(f"\nTesting {model}...")
            result = await verify_model(client, model)
            results.append(result)
            if result["status"] == "PASS":
                backend = result.get("backend_model") or model
                print(f"PASS tool={result.get('tool')} backend={backend}")
            elif result["status"] == "RATE_LIMIT":
                print(f"RATE_LIMIT stage={result.get('stage')} detail={result.get('detail')}")
            else:
                print(f"FAIL stage={result.get('stage')} detail={result.get('detail')}")

    print("\nSummary")
    passed = sum(1 for r in results if r["status"] == "PASS")
    rate_limited = sum(1 for r in results if r["status"] == "RATE_LIMIT")
    print(f"Passed: {passed}/{len(results)}")
    if rate_limited:
        print(f"Rate limited: {rate_limited}/{len(results)}")
    for result in results:
        print(json.dumps(result, sort_keys=True))

    hard_failures = [r for r in results if r["status"] not in ("PASS", "RATE_LIMIT")]
    return 0 if not hard_failures else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
