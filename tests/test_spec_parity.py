import tempfile
import unittest
from pathlib import Path

from tools.spec_parity import Invalid, compare, load_ids, run_worker


class FakeWorker:
    vocab = 32
    capacity = 64

    def __init__(self, replies=None):
        self.calls = []
        self.position = 0
        self.replies = list(replies or [])

    def request(self, request):
        self.calls.append(request)
        op = request["op"]
        if op == "reset":
            self.position = 0
            return {"pos": 0}
        if op == "feed":
            self.position = len(request["ids"])
            return {"pos": self.position}
        if op == "begin":
            return {"ok": True}
        if op == "next_spec":
            if self.replies:
                reply = self.replies.pop(0)
                if "pos" not in reply:
                    reply["pos"] = self.position + len(reply.get("toks", []))
                self.position = reply["pos"]
                return reply
            count = min(request["max"], 3)
            batch = list(range(10, 10 + count))
            drafted = count - 1
            self.position += count
            return {"toks": batch, "consumed": [True] * count,
                    "drafted": drafted, "accepted": count - 1,
                    "pos": self.position}
        raise AssertionError("unexpected operation: " + op)


class ParityTests(unittest.TestCase):
    def test_width_and_step_requests(self):
        worker = FakeWorker()
        run_worker(worker, [1], 6, 4)
        self.assertEqual([c["max"] for c in worker.calls if c["op"] == "next_spec"], [4, 4])

        worker = FakeWorker()
        run_worker(worker, [1], 3, 4, step_at=1)
        self.assertEqual([c["max"] for c in worker.calls if c["op"] == "next_spec"], [1, 4])

    def test_missed_step_when_round_overshoots_requested_position(self):
        worker = FakeWorker()
        with self.assertRaisesRegex(Invalid, "step position was missed"):
            run_worker(worker, [1], 5, 3, step_at=2)
        self.assertEqual(len([c for c in worker.calls if c["op"] == "next_spec"]), 1)

    def test_compare_token_and_path_positions(self):
        result = compare(([4, 5, 6], ["step", "verify", "step"]),
                         ([4, 9, 6], ["verify", "step", "verify"]))
        self.assertFalse(result["equal"])
        self.assertEqual(result["first_token_mismatch"], 2)
        self.assertEqual(result["first_path_mismatch"], 1)

        result = compare(([4, 5], ["step", "verify"]),
                         ([4, 5], ["verify", "step"]))
        self.assertTrue(result["equal"])
        self.assertEqual(result["first_token_mismatch"], None)
        self.assertEqual(result["first_path_mismatch"], 1)

        result = compare(([4, 5], ["step", "verify"]),
                         ([4, 5], ["step", "step"]))
        self.assertTrue(result["equal"])
        self.assertEqual(result["first_path_mismatch"], 2)

        result = compare(([4, 5], ["step", "verify"]),
                         ([4, 9], ["step", "step"]))
        self.assertFalse(result["equal"])
        self.assertEqual(result["first_token_mismatch"], 2)
        self.assertIsNone(result["first_path_mismatch"])

    def test_load_ids_rejects_bool(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ids.json"
            path.write_text("[true]", encoding="utf-8")
            with self.assertRaises(Invalid):
                load_ids(path)

    def test_invalid_consumed_position_and_accepted(self):
        bad_replies = [
            {"toks": [10], "consumed": [1], "drafted": 0, "accepted": 0},
            {"toks": [10], "consumed": [True], "drafted": 0, "accepted": 0, "pos": 99},
            {"toks": [10], "consumed": [True], "drafted": 0, "accepted": True},
        ]
        for reply in bad_replies:
            with self.subTest(reply=reply):
                with self.assertRaisesRegex(Invalid, "invalid next_spec reply"):
                    run_worker(FakeWorker([reply]), [1], 1, 2)

    def test_capacity(self):
        worker = FakeWorker()
        worker.capacity = 4
        with self.assertRaisesRegex(Invalid, "capacity"):
            run_worker(worker, [1, 2], 3, 2)
        self.assertEqual(worker.calls, [])


if __name__ == "__main__":
    unittest.main()
