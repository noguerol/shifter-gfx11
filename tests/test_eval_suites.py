import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))


class _Enc:
    def __init__(self, ids):
        self.ids = ids


class FakeTok:
    def encode(self, s):
        return _Enc([ord(c) for c in s])

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


import longctx as lc


class LongContextHelpersTest(unittest.TestCase):
    def test_haystack_inserts_at_depths_and_exact_length(self):
        h = lc.Haystack(FakeTok(), [ord("a")] * 500)
        built = h.make(120, [(0.0, "START"), (0.5, "MID"), (1.0, "END")],
                       prefix="P:", suffix=":S", offset=0)
        self.assertEqual(built["content_tokens_requested"], 120)
        text = built["text"]
        self.assertTrue(text.startswith("P:"))
        self.assertTrue(text.endswith(":S"))
        self.assertLess(text.index("START"), text.index("MID"))
        self.assertLess(text.index("MID"), text.index("END"))
        # all three insert texts survive decode/re-encode
        self.assertEqual(text, lc.Haystack(FakeTok(), [ord("a")] * 500).make(
            120, [(0.0, "START"), (0.5, "MID"), (1.0, "END")],
            prefix="P:", suffix=":S", offset=0)["text"])

    def test_hygiene_flags(self):
        self.assertTrue(lc.hygiene("")["malformed_hygiene"])
        self.assertTrue(lc.hygiene("ok", "length")["truncated"])
        self.assertTrue(lc.hygiene("<|im_start|>x")["control_token_leak"])
        self.assertTrue(lc.hygiene("x\ufffdy")["replacement_char"])
        loop = " ".join(["alpha beta gamma delta epsilon zeta eta theta"] * 8)
        self.assertTrue(lc.hygiene(loop)["malformed_hygiene"])
        self.assertFalse(lc.hygiene("This is a normal sentence with enough words.")["malformed_hygiene"])

    def test_json_validation(self):
        exp = {"a": 1, "b": True}
        good = lc.validate_json_output('{"a": 1, "b": true}', exp)
        self.assertTrue(good["correct"]); self.assertFalse(good["malformed"])
        bad = lc.validate_json_output('{"a": 1', exp)
        self.assertTrue(bad["malformed"]); self.assertFalse(bad["correct"])
        fenced = lc.validate_json_output('```json\n{"a": 1, "b": true}\n```', exp)
        self.assertTrue(fenced["malformed"]); self.assertTrue(fenced["correct"])
        wrong = lc.validate_json_output('{"a": 2, "b": true}', exp)
        self.assertFalse(wrong["correct"]); self.assertFalse(wrong["malformed"])

    def test_tool_call_validation(self):
        res = {"ok": True, "content": "", "tool_calls": [{"function": {
            "name": "read_file", "arguments": '{"path": "README.md", "start_line": "1", "end_line": 80}'}}]}
        v = lc.validate_tool_call(res, "read_file", {"path": "README.md", "start_line": 1, "end_line": 80})
        self.assertTrue(v["correct"]); self.assertFalse(v["malformed"])
        res2 = {"ok": True, "content": "", "tool_calls": [{"function": {
            "name": "read_file", "arguments": '{bad json'}}]}
        v2 = lc.validate_tool_call(res2, "read_file", {"path": "README.md"})
        self.assertTrue(v2["malformed"]); self.assertFalse(v2["correct"])
        res3 = {"ok": True, "content": "", "tool_calls": []}
        self.assertTrue(lc.validate_tool_call(res3, "read_file", {})["malformed"])

    def test_xml_validation(self):
        exp = {"status": "ok", "owner": "ops"}
        good = lc.validate_xml_output('<report id="42"><status>ok</status><owner>ops</owner></report>', "report", exp)
        self.assertTrue(good["correct"]); self.assertFalse(good["malformed"])
        bad = lc.validate_xml_output('<report><status>ok</report>', "report", exp)
        self.assertTrue(bad["malformed"]); self.assertFalse(bad["correct"])
        missing = lc.validate_xml_output('<report><status>ok</status></report>', "report", exp)
        self.assertTrue(missing["malformed"]); self.assertFalse(missing["correct"])

    def test_code_validation(self):
        good = lc.validate_code_output(
            "def add(a, b):\n    return a + b\n",
            "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n")
        self.assertTrue(good["correct"]); self.assertFalse(good["malformed"])
        syn = lc.validate_code_output("def add(a, b:\n    return a + b\n", "assert add(2,3)==5")
        self.assertTrue(syn["malformed"]); self.assertFalse(syn["syntax_ok"])
        wrong = lc.validate_code_output("def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5\n")
        self.assertFalse(wrong["correct"])

    def test_qwen_tool_xml(self):
        good = ("<tool_call>\n<function=edit_file>\n<parameter=path>\nREADME.md\n</parameter>\n"
                "<parameter=target>\nold\n</parameter>\n<parameter=replacement>\nnew\n</parameter>\n"
                "</function>\n</tool_call>")
        v = lc.qwen_tool_xml_validate(good, {"path": "README.md", "target": "old", "replacement": "new"})
        self.assertTrue(v["correct"]); self.assertFalse(v["malformed"]); self.assertTrue(v["has_wrapper"])
        inner = good.split("<tool_call>\n", 1)[1].rsplit("\n</tool_call>", 1)[0]
        vi = lc.qwen_tool_xml_validate(inner, {"path": "README.md", "target": "old", "replacement": "new"})
        self.assertTrue(vi["correct"]); self.assertFalse(vi["malformed"]); self.assertFalse(vi["has_wrapper"])
        broken = good.replace("</function>", "")
        self.assertTrue(lc.qwen_tool_xml_validate(broken, {"path": "README.md", "target": "old", "replacement": "new"})["malformed"])
        missing = good.replace("<parameter=target>\nold\n</parameter>\n", "")
        self.assertTrue(lc.qwen_tool_xml_validate(missing, {"path": "README.md", "target": "old", "replacement": "new"})["malformed"])


if __name__ == "__main__":
    unittest.main()
