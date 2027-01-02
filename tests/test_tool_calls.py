#!/usr/bin/env python3
"""Unit tests for parse_tool_calls: string arguments must stay text when the tool schema says so (#14)."""

import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import serve  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "pick", "parameters": {"type": "object", "properties": {
        "n": {"type": "integer"}, "flag": {"type": "boolean"}, "items": {"type": "array"},
        "note": {"type": ["string", "null"]}, "mode": {"enum": ["1", "2"]},
        "alt": {"anyOf": [{"type": "string"}, {"type": "integer"}]}, "free": {}}}}},
]


def call(name, **params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def args(text, tools=TOOLS):
    _, calls = serve.parse_tool_calls(text, tools)
    return json.loads(calls[0]["function"]["arguments"])


class StringArgumentsTest(unittest.TestCase):
    def test_string_params_stay_text(self):
        for raw in ["42", "true", "null", "[1, 2]", '{"a": [1, 2]}', "line1\nline2"]:
            a = args(call("write", path="x.json", content=raw))
            self.assertEqual(a["content"], raw)
            self.assertIsInstance(a["content"], str)

    def test_typed_params_still_decoded(self):
        a = args(call("pick", n="42", flag="true", items="[1, 2]", free="3"))
        self.assertEqual(a["n"], 42)
        self.assertIs(a["flag"], True)
        self.assertEqual(a["items"], [1, 2])
        self.assertEqual(a["free"], 3)  # no type in the schema: previous behaviour

    def test_schemas_that_accept_a_string(self):
        a = args(call("pick", note="7", mode="1", alt="5"))
        self.assertEqual((a["note"], a["mode"], a["alt"]), ("7", "1", "5"))

    def test_without_schema_previous_behaviour(self):
        self.assertEqual(args(call("write", content="42"), None)["content"], 42)
        self.assertEqual(args(call("unknown", x="42"))["x"], 42)
        self.assertEqual(args(call("write", content="42"), [None, "x", {"function": "y"}])["content"], 42)

    def test_multiple_calls_and_content(self):
        content, calls = serve.parse_tool_calls("Hi " + call("write", path="a", content="1") + call("pick", n="2"), TOOLS)
        self.assertEqual(content, "Hi")
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls],
                         [{"path": "a", "content": "1"}, {"n": 2}])

    def test_fenced_json_tool_fallback(self):
        doc_tools = [{"type": "function", "function": {"name": "edit_file", "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}, "target": {"type": "string"},
                                             "replacement": {"type": "string"}},
            "required": ["path", "target", "replacement"]}}}]
        text = '```json\n{\n  "path": "src/engine/cache.py",\n  "target": "cache = None",\n  "replacement": "cache = {}"\n}\n```'
        content, calls = serve.parse_tool_calls(text, doc_tools)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "edit_file")
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]),
                         {"path": "src/engine/cache.py", "target": "cache = None", "replacement": "cache = {}"})

    def test_boolean_xml_normalization(self):
        tools = [{"name": "switch", "parameters": {"properties": {
            "enabled": {"type": "boolean"}, "label": {"type": "string"},
            "union": {"type": ["boolean", "string"]}, "count": {"type": "integer"},
            "data": {"type": "object"}}}}]
        for raw, expected in [("True", True), ("False", False), ("true", True), ("false", False), ('"true"', True),
                              ('" FALSE "', False), ("TrUe", True), ("  FaLsE  ", False)]:
            with self.subTest(raw=raw):
                self.assertIs(args(call("switch", enabled=raw), tools)["enabled"], expected)
        for word in ("yes", "no", "1", "0"):
            with self.subTest(word=word):
                self.assertEqual(args(call("switch", enabled=f'"{word}"'), tools)["enabled"], word)
        values = args(call("switch", label="42", count="7", data='{"ok": true, "items": [1, 2]}'), tools)
        self.assertEqual(values, {"label": "42", "count": 7, "data": {"ok": True, "items": [1, 2]}})
        self.assertEqual(args(call("switch", union='"true"'), tools), {"union": '"true"'})

    def test_boolean_xml_requires_unambiguous_direct_boolean(self):
        boolean = {"name": "switch", "parameters": {"properties": {"flag": {"type": "boolean"}}}}
        cases = [("string", [{"name": "switch", "parameters": {"properties": {"flag": {"type": "string"}}}}], '"true"'),
                 ("unknown", [{"name": "other", "parameters": {"properties": {"flag": {"type": "boolean"}}}}], "true"),
                 ("none", None, "true"), ("duplicate", [boolean, boolean], "true")]
        for name, tools, expected in cases:
            with self.subTest(schema=name):
                self.assertEqual(args(call("switch", flag='"true"'), tools), {"flag": expected})

    def test_boolean_fallback_and_mixed_tools(self):
        tools = [{"name": "flag", "parameters": {"properties": {"active": {"type": "boolean"}}}},
                 {"name": "other", "parameters": {"properties": {"active": {"type": "boolean"}}}}]
        content, calls = serve.parse_tool_calls(call("flag", active="true") +
                                                 call("other", active="false"), tools)
        self.assertEqual(content, "")
        self.assertEqual([json.loads(c["function"]["arguments"])["active"] for c in calls], [True, False])
        for text, expected in [('{"active": " TRUE "}', True),
                               ('```json\n{"active": "false"}\n```', False)]:
            with self.subTest(text=text):
                _, calls = serve.parse_tool_calls(text, tools[:1])
                self.assertIs(json.loads(calls[0]["function"]["arguments"])["active"], expected)
        ambiguous = '{"active": "true"}'
        self.assertEqual(serve.parse_tool_calls(ambiguous, tools), (ambiguous, []))

    def test_fenced_json_fallback_requires_matching_schema_and_tools(self):
        text = '```json\n{"path": "a", "target": "b", "replacement": "c"}\n```'
        self.assertEqual(serve.parse_tool_calls(text, None)[1], [])
        self.assertEqual(serve.parse_tool_calls(text, TOOLS)[1], [])
        self.assertEqual(serve.parse_tool_calls(text, TOOLS)[0], text)
        # prose around JSON is not silently converted
        prose = "Here you go:\n" + text
        self.assertEqual(serve.parse_tool_calls(prose, TOOLS)[1], [])


if __name__ == "__main__":
    unittest.main()
