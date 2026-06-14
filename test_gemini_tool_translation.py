import asyncio
import json
import os
import unittest

import httpx

os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")

import server


def run(coro):
    return asyncio.run(coro)


def advertised_model_ids(expose_advanced=True):
    old_value = os.environ.get("NIM_BRIDGE_EXPOSE_ADVANCED_MODELS")
    os.environ["NIM_BRIDGE_EXPOSE_ADVANCED_MODELS"] = "true" if expose_advanced else "false"
    try:
        model_list = run(server.list_models())
        return {m["id"] for m in model_list["data"]}
    finally:
        if old_value is None:
            os.environ.pop("NIM_BRIDGE_EXPOSE_ADVANCED_MODELS", None)
        else:
            os.environ["NIM_BRIDGE_EXPOSE_ADVANCED_MODELS"] = old_value


class _FakeStreamContext:
    def __init__(self, response=None, enter_exc=None, on_enter=None):
        self.response = response
        self.enter_exc = enter_exc
        self.on_enter = on_enter
        self.closed = False

    async def __aenter__(self):
        if self.on_enter:
            self.on_enter()
        if self.enter_exc:
            raise self.enter_exc
        return self.response

    async def __aexit__(self, exc_type, exc, tb):
        self.closed = True


class _FakeStreamResponse:
    def __init__(self, status_code=200, lines=None, body="", line_exc=None):
        self.status_code = status_code
        self._lines = lines or []
        self._body = body
        self._line_exc = line_exc

    async def aiter_lines(self):
        for line in self._lines:
            yield line
        if self._line_exc:
            raise self._line_exc

    async def aread(self):
        return self._body.encode("utf-8")


class _FakeStreamClient:
    def __init__(self, contexts):
        self.contexts = list(contexts)
        self.attempts = 0

    def stream(self, *args, **kwargs):
        self.attempts += 1
        if not self.contexts:
            raise AssertionError("unexpected extra stream attempt")
        ctx = self.contexts.pop(0)
        if isinstance(ctx, BaseException):
            raise ctx
        return ctx


class GeminiToolTranslationTests(unittest.TestCase):
    def setUp(self):
        server.GEMINI_TOOL_CALL_STATE.clear()
        server.GEMINI_TOOL_CALL_ALIASES.clear()
        server.MODEL_HEALTH.clear()
        self._orig_get_shared_client = server.get_shared_client
        self._orig_ttl = server.GEMINI_TOOL_CALL_TTL_SECONDS
        self._orig_max = server.GEMINI_TOOL_CALL_MAX_SIZE
        self._orig_threshold = server.CIRCUIT_BREAKER_FAILURE_THRESHOLD
        self._orig_retry_delay = server.RETRY_BASE_DELAY
        server.RETRY_BASE_DELAY = 0

    def tearDown(self):
        server.get_shared_client = self._orig_get_shared_client
        server.GEMINI_TOOL_CALL_TTL_SECONDS = self._orig_ttl
        server.GEMINI_TOOL_CALL_MAX_SIZE = self._orig_max
        server.CIRCUIT_BREAKER_FAILURE_THRESHOLD = self._orig_threshold
        server.RETRY_BASE_DELAY = self._orig_retry_delay

    def test_remembers_gemini_function_call_metadata_by_original_and_safe_id(self):
        server.remember_gemini_tool_call(
            "call.original-1",
            "read_file",
            gemini_call_id="gemini-call-1",
            thought_signature="sig-exact",
            conversation_id="conv-a",
        )

        safe_id = server.make_valid_tool_call_id("call.original-1")
        by_original = server.get_gemini_tool_call_meta("call.original-1", "conv-a")
        by_safe = server.get_gemini_tool_call_meta(safe_id, "conv-a")

        self.assertEqual(by_original["function_name"], "read_file")
        self.assertEqual(by_safe["function_name"], "read_file")
        self.assertEqual(by_safe["gemini_call_id"], "gemini-call-1")
        self.assertEqual(by_safe["thought_signature"], "sig-exact")
        self.assertIsNone(server.get_gemini_tool_call_meta("call.original-1", "conv-b"))

    def test_function_response_uses_original_function_name_and_gemini_id(self):
        server.remember_gemini_tool_call("call_abc", "search_docs", "gemini-fc-123")

        part = server.gemini_function_response_part("call_abc", '{"ok": true}')

        self.assertEqual(part["functionResponse"]["name"], "search_docs")
        self.assertEqual(part["functionResponse"]["id"], "gemini-fc-123")
        self.assertEqual(part["functionResponse"]["response"], {"result": '{"ok": true}'})

    def test_function_response_fails_when_name_cannot_be_resolved(self):
        with self.assertRaisesRegex(ValueError, "Cannot resolve Gemini function name"):
            server.gemini_function_response_part("missing-call", "result")

    def test_gemini_response_parsing_preserves_call_id_and_thought_signature(self):
        gemini_resp = {
            "candidates": [{
                "content": {"parts": [{
                    "functionCall": {
                        "id": "gemini-fc-7",
                        "name": "lookup",
                        "args": {"query": "alpha"},
                    },
                    "thoughtSignature": "signature-A",
                }]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2, "totalTokenCount": 3},
        }

        oai_resp = server.gemini_response_to_openai(gemini_resp, "gemini-3-pro-preview")
        tool_call = oai_resp["choices"][0]["message"]["tool_calls"][0]
        meta = server.get_gemini_tool_call_meta(tool_call["id"])

        self.assertEqual(tool_call["id"], "gemini-fc-7")
        self.assertEqual(tool_call["function"]["name"], "lookup")
        self.assertEqual(json.loads(tool_call["function"]["arguments"]), {"query": "alpha"})
        self.assertEqual(meta["gemini_call_id"], "gemini-fc-7")
        self.assertEqual(meta["thought_signature"], "signature-A")

    def test_assistant_function_call_serialization_includes_id_and_signature(self):
        server.remember_gemini_tool_call(
            "call_1",
            "lookup",
            gemini_call_id="gemini-native-1",
            thought_signature="sig-1",
        )

        part = server.gemini_function_call_part({
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": '{"query":"x"}'},
        })

        self.assertEqual(part["functionCall"]["id"], "gemini-native-1")
        self.assertEqual(part["functionCall"]["name"], "lookup")
        self.assertEqual(part["functionCall"]["args"], {"query": "x"})
        self.assertEqual(part["thoughtSignature"], "sig-1")

    def test_tool_choice_maps_to_gemini_function_calling_config(self):
        self.assertEqual(
            server.gemini_tool_config_from_tool_choice("none"),
            {"functionCallingConfig": {"mode": "NONE"}},
        )
        self.assertEqual(
            server.gemini_tool_config_from_tool_choice("auto"),
            {"functionCallingConfig": {"mode": "AUTO"}},
        )
        self.assertEqual(
            server.gemini_tool_config_from_tool_choice("required"),
            {"functionCallingConfig": {"mode": "ANY"}},
        )
        self.assertEqual(
            server.gemini_tool_config_from_tool_choice(
                {"type": "function", "function": {"name": "search_docs"}}
            ),
            {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": ["search_docs"],
                }
            },
        )

    def test_latest_nemotron_ultra_model_is_advertised(self):
        model_id = "nvidia/nemotron-3-ultra-550b-a55b"
        alias = "claude-nim-nvidia-nemotron-ultra-550b"

        self.assertEqual(server.MODEL_ALIASES["claude-opus-4-6"], "gemini::gemini-2.5-flash")
        self.assertEqual(server.MODEL_ALIASES[alias], model_id)
        self.assertIn(model_id, server.TOOL_CALLING_MODELS)
        self.assertIn(alias, server.TOOL_CALLING_ALIASES)

        model_list = run(server.list_models())
        advertised_ids = {m["id"] for m in model_list["data"]}
        self.assertIn(alias, advertised_ids)
        self.assertIn(model_id, advertised_ids)

    def test_nemotron_omni_model_is_advertised_as_tool_model(self):
        model_id = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
        alias = "claude-nim-nvidia-nemotron-omni-30b"

        self.assertEqual(server.MODEL_ALIASES[alias], model_id)
        self.assertIn(model_id, server.TOOL_CALLING_MODELS)
        self.assertIn(alias, server.TOOL_CALLING_ALIASES)
        self.assertTrue(server.model_supports_tools(alias))
        self.assertTrue(server.model_supports_tools(model_id))

        model_list = run(server.list_models())
        advertised_ids = {m["id"] for m in model_list["data"]}
        self.assertIn(alias, advertised_ids)
        self.assertIn(model_id, advertised_ids)

    def test_default_slots_are_tool_capable_and_advertised(self):
        default_slots = [
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-haiku-4-5-20251001",
            "claude-sonnet-4-5-20250514",
            "claude-sonnet-4-20250514",
            "claude-opus-4-20250514",
            "claude-3-5-sonnet-20241022",
            "claude-3-5-haiku-20241022",
            "claude-3-opus-20240229",
        ]

        advertised_ids = advertised_model_ids()
        for alias in default_slots:
            with self.subTest(alias=alias):
                model_id = server.resolve_model(alias)
                self.assertIn(alias, advertised_ids)
                self.assertTrue(model_id.startswith(("gemini::", "ollama::")))
                self.assertTrue(server.model_supports_tools(alias))
                self.assertTrue(server.model_supports_tools(model_id))

    def test_curated_nim_tool_aliases_are_consistent_and_advertised(self):
        self.assertEqual(len(server.TOOL_CALLING_ALIASES), len(set(server.TOOL_CALLING_ALIASES)))

        advertised_ids = advertised_model_ids()
        for alias in server.TOOL_CALLING_ALIASES:
            with self.subTest(alias=alias):
                self.assertIn(alias, server.MODEL_ALIASES)
                model_id = server.resolve_model(alias)
                self.assertIn(model_id, server.TOOL_CALLING_MODEL_SET)
                self.assertIn(alias, advertised_ids)
                self.assertIn(model_id, advertised_ids)
                self.assertTrue(server.model_supports_tools(alias))
                self.assertTrue(server.model_supports_tools(model_id))

    def test_gemini_and_ollama_aliases_are_visible_for_model_picker(self):
        advertised_ids = advertised_model_ids()
        self.assertGreater(len(server.GEMINI_ALIASES), 0)
        self.assertGreater(len(server.OLLAMA_ALIASES), 0)

        for alias in server.GEMINI_ALIASES + server.OLLAMA_ALIASES:
            with self.subTest(alias=alias):
                self.assertTrue(alias.startswith(("claude-gemini-", "claude-ollama-")))
                self.assertIn(alias, advertised_ids)
                self.assertTrue(server.model_supports_tools(alias))

    def test_compact_discovery_still_keeps_tool_models_visible(self):
        advertised_ids = advertised_model_ids(expose_advanced=False)

        for alias in server.TOOL_CALLING_ALIASES:
            self.assertIn(alias, advertised_ids)
        self.assertNotIn(server.GEMINI_ALIASES[0], advertised_ids)
        self.assertNotIn(server.OLLAMA_ALIASES[0], advertised_ids)

    def test_gemini_tool_state_ttl_cleanup(self):
        server.GEMINI_TOOL_CALL_TTL_SECONDS = 1
        server.remember_gemini_tool_call("old-call", "read_file", created_at=100)

        server.cleanup_gemini_tool_state(now=102.1)

        self.assertIsNone(server.get_gemini_tool_call_meta("old-call"))

    def test_gemini_tool_state_max_size_eviction(self):
        server.GEMINI_TOOL_CALL_MAX_SIZE = 2
        server.remember_gemini_tool_call("call-1", "one")
        server.remember_gemini_tool_call("call-2", "two")
        server.remember_gemini_tool_call("call-3", "three")

        self.assertIsNone(server.get_gemini_tool_call_meta("call-1"))
        self.assertEqual(server.get_gemini_tool_call_meta("call-2")["function_name"], "two")
        self.assertEqual(server.get_gemini_tool_call_meta("call-3")["function_name"], "three")

    def test_stream_retry_happens_before_first_sse_event(self):
        response = _FakeStreamResponse(
            lines=[
                'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":null}]}',
                "data: [DONE]",
            ]
        )
        fake_client = _FakeStreamClient([
            httpx.ConnectError("temporary connect failure"),
            _FakeStreamContext(response),
        ])
        server.get_shared_client = lambda: fake_client

        async def first_event():
            gen = server.stream_response(
                {"model": "nvidia/nemotron-3-super-120b-a12b", "messages": [], "stream": True},
                {},
                "claude-opus-4-6",
            )
            return await gen.__anext__()

        event = run(first_event())

        self.assertEqual(fake_client.attempts, 2)
        self.assertTrue(event.startswith("event: message_start"))

    def test_stream_does_not_retry_after_partial_sse_emission(self):
        response = _FakeStreamResponse(
            lines=['data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}'],
            line_exc=httpx.ReadError("socket closed mid-stream"),
        )
        fake_client = _FakeStreamClient([_FakeStreamContext(response)])
        server.get_shared_client = lambda: fake_client

        async def collect_events():
            gen = server.stream_response(
                {"model": "nvidia/nemotron-3-super-120b-a12b", "messages": [], "stream": True},
                {},
                "claude-opus-4-6",
            )
            return [event async for event in gen]

        events = run(collect_events())

        self.assertEqual(fake_client.attempts, 1)
        self.assertTrue(any("partial" in event for event in events))
        self.assertTrue(any("Bridge Error" in event for event in events))

    def test_fallback_chain_skips_unhealthy_models(self):
        server.CIRCUIT_BREAKER_FAILURE_THRESHOLD = 2
        model = "nvidia/nemotron-3-super-120b-a12b"
        server.record_model_failure(model, "429", now=100)
        server.record_model_failure(model, "429", now=101)

        chain = server.build_fallback_chain(model, route="tool", now=102)

        self.assertNotIn(model, chain)
        self.assertIn("nvidia/llama-3.3-nemotron-super-49b-v1", chain)

    def test_malformed_tool_call_validation(self):
        resp = {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [{
                        "id": "",
                        "type": "function",
                        "function": {"name": "missing", "arguments": "{bad json"},
                    }]
                },
            }]
        }

        valid, errors = server.validate_openai_tool_calls(resp, {"read_file"})

        self.assertFalse(valid)
        self.assertTrue(any("empty tool call id" in err for err in errors))
        self.assertTrue(any("invalid JSON" in err for err in errors))
        self.assertTrue(any("not in allowed tools" in err for err in errors))


if __name__ == "__main__":
    unittest.main()
