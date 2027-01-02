"""Standalone HTTP-level regression tests for boolean tool-argument normalization."""

import http.client
import json
import threading
import sys
from pathlib import Path
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import MagicMock

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import serve  # noqa: E402


TOOLS = [{"type": "function", "function": {"name": "switch", "parameters": {
    "type": "object", "properties": {
        "enabled": {"type": "boolean"},
        "disabled": {"type": "boolean"},
        "label": {"type": "string"},
        "maybe": {"type": ["boolean", "string"]},
    }}}}]
XML = (
    "<tool_call>\n<function=switch>\n"
    "<parameter=enabled>True</parameter>\n"
    "<parameter=disabled>FALSE</parameter>\n"
    "<parameter=label>FALSE</parameter>\n"
    "<parameter=maybe>FALSE</parameter>\n"
    "</function>\n</tool_call>"
)


class BooleanToolHTTPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = MagicMock()
        cls.model.is_inkling = False
        cls.model.name = "test-model"
        cls.model.engine.preempt = False
        cls.model.engine.begin_fg_wait.return_value = 1
        cls.model.chat_reasoning_budget.return_value = -1
        cls.model.prepare_chat.return_value = ("prompt", [], [], (None, None, None, None))
        cls.model.compute_splits.return_value = (None, None, None, None)
        cls.model.stats = {
            "prompt_tokens": 1, "effective_prompt_tokens": 1, "original_prompt_tokens": 1,
            "completion_tokens": 1, "cached_tokens": 0, "prefilled": 1,
            "prefill_s": 0.0, "cache": "none", "decode_s": 0.0,
            "tok_s": 1.0, "spec_str": "", "compaction": None,
        }
        cls.model.compaction_config.report_effective_usage = False
        cls.model._count_text_tokens.return_value = 0

        class Handler(serve.Handler):
            model = cls.model

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server_thread.join(timeout=5)

    def post(self, payload):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            conn.request("POST", "/v1/chat/completions", body=data,
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.getheader("Content-Type"), response.read()
        finally:
            conn.close()

    def request_body(self, stream=False):
        return {"messages": [{"role": "user", "content": "test"}],
                "tools": TOOLS, "stream": stream}

    def test_json_tool_call_arguments_and_finish_reason(self):
        self.model.run.return_value = iter([(XML, "stop")])
        status, _, raw = self.post(self.request_body())
        self.assertEqual(status, 200)
        result = json.loads(raw)
        choice = result["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        args = json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])
        self.assertIs(args["enabled"], True)
        self.assertIs(args["disabled"], False)
        self.assertEqual(args["label"], "FALSE")
        self.assertEqual(args["maybe"], "FALSE")

    def test_sse_tool_call_arguments_finish_reason_and_done(self):
        self.model.run.return_value = iter([(XML, "stop")])
        status, content_type, raw = self.post(self.request_body(stream=True))
        self.assertEqual(status, 200)
        self.assertTrue(content_type.startswith("text/event-stream"))
        events = [json.loads(part[6:]) for part in raw.decode().split("\n\n")
                  if part.startswith("data: {")]
        tool_event = next(event for event in events if event["choices"][0]["delta"].get("tool_calls"))
        call = tool_event["choices"][0]["delta"]["tool_calls"][0]
        args = json.loads(call["function"]["arguments"])
        self.assertIs(args["enabled"], True)
        self.assertIs(args["disabled"], False)
        self.assertEqual(args["label"], "FALSE")
        self.assertEqual(args["maybe"], "FALSE")
        self.assertTrue(any(event["choices"][0]["finish_reason"] == "tool_calls" for event in events))
        self.assertIn("data: [DONE]", raw.decode())

    def test_invalid_json_returns_400(self):
        status, _, raw = self.post(b"{")
        self.assertEqual(status, 400)
        self.assertIn("invalid_request_error", json.loads(raw)["error"]["type"])


if __name__ == "__main__":
    unittest.main()
