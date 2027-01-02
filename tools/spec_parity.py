#!/usr/bin/env python3
"""Compare upstream greedy token generation and speculative execution paths.

Example::

    python3 tools/spec_parity.py --ids prompt.json --limit 192 --left 2 --right 8 -- build/engine --model MODEL --serve --spec-k 4

The input JSON file must contain an array of non-negative integer token IDs.
Reported token and path mismatch positions are 1-based. Width is the maximum
returned batch size, including its anchor token. No EOS token is used: each
pass runs for the fixed requested token quota, even if an EOS token appears.

Qwen4 uses the full expert count for a step. Verification can use fewer experts
via HX_SPEC_TOPK. A switch between these paths can change the next prediction
even at temperature zero. For diagnostic runs, set
HX_SPEC_TOPK_COPY=0, HX_SPEC_ADAPTIVE=0, and ENGINE_SPEC_CONF=0.40,0.15,0.
These settings are diagnostic only and do not guarantee parity; model/runtime
differences can still drift. ``--step N`` forces ``next_spec max=1`` on the
right pass at round-start token position N, exercising the ordinary
single-token step path for that round.

Exit codes are 0 for equal token sequences, 1 for a token mismatch, and 2 for
invalid input or an engine/protocol error. Path differences are reported but
do not by themselves change the exit code.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


class Invalid(Exception):
    pass


class Worker:
    def __init__(self, command):
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=None,
                                         text=True, encoding="utf-8")
        except OSError as exc:
            raise Invalid(f"cannot start engine: {exc}") from exc
        try:
            ready = self.read_reply()
            if ready.get("ready") is not True:
                raise Invalid("engine did not send ready reply")
            vocab = ready.get("vocab")
            capacity = ready.get("capacity")
            if type(vocab) is not int or vocab <= 0:
                raise Invalid("invalid engine vocabulary size")
            if type(capacity) is not int or capacity <= 0:
                raise Invalid("invalid engine context capacity")
            self.vocab = vocab
            self.capacity = capacity
        except Exception:
            self.close()
            raise

    def read_reply(self):
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise Invalid("engine exited before a protocol reply")
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Invalid("engine sent invalid JSON") from exc
            if isinstance(value, dict) and value.get("progress") is True:
                continue
            if not isinstance(value, dict):
                raise Invalid("engine reply must be a JSON object")
            if "error" in value:
                raise Invalid("engine reported an error")
            return value

    def request(self, obj):
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        return self.read_reply()

    def close(self):
        proc = self.proc
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stdout:
            proc.stdout.close()


def require_ok(reply, operation):
    if reply.get("ok") is not True:
        raise Invalid(f"engine rejected {operation}")


def run_worker(worker, ids, limit, width, step_at=None):
    if not ids:
        raise Invalid("ids must not be empty")
    if any(type(token) is not int or token < 0 or token >= worker.vocab for token in ids):
        raise Invalid("ids contain an out-of-vocabulary token")
    if len(ids) + limit > worker.capacity:
        raise Invalid("prompt and limit exceed engine context capacity")
    tokens, paths = [], []
    reset = worker.request({"op": "reset"})
    if type(reset.get("pos")) is not int or reset["pos"] != 0:
        raise Invalid("invalid reset position")
    feed = worker.request({"op": "feed", "ids": ids})
    if type(feed.get("pos")) is not int or feed["pos"] != len(ids):
        raise Invalid("invalid feed position")
    require_ok(worker.request({"op": "begin", "temperature": 0,
                               "stop": []}), "begin")
    round_start = 1
    step_seen = False
    position = len(ids)
    while len(tokens) < limit:
        if step_at is not None and round_start > step_at and not step_seen:
            raise Invalid("step position was missed")
        force_step = step_at is not None and round_start == step_at
        step_seen = step_seen or force_step
        maximum = 1 if force_step else width
        reply = worker.request({"op": "next_spec", "max": maximum})
        batch, consumed = reply.get("toks"), reply.get("consumed")
        drafted, accepted, pos = reply.get("drafted"), reply.get("accepted"), reply.get("pos")
        if (not isinstance(batch, list) or not batch or
                not all(type(t) is int and 0 <= t < worker.vocab for t in batch) or
                len(batch) > maximum or
                not isinstance(consumed, list) or len(consumed) != len(batch) or
                not all(type(c) is bool and c for c in consumed) or
                type(drafted) is not int or not 0 <= drafted < maximum or
                type(accepted) is not int or accepted != len(batch) - 1 or
                accepted > drafted or type(pos) is not int or pos != position + len(batch)):
            raise Invalid("invalid next_spec reply")
        if force_step and drafted != 0:
            raise Invalid("forced step did not use the step path")
        position = pos
        path = "step" if drafted == 0 else "verify"
        take = min(len(batch), limit - len(tokens))
        tokens.extend(batch[:take])
        paths.extend([path] * take)
        round_start = len(tokens) + 1
    if step_at is not None and not step_seen:
        raise Invalid("step position was missed")
    return tokens, paths


def load_ids(filename):
    try:
        data = json.loads(Path(filename).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise Invalid(f"cannot read ids JSON: {exc}") from exc
    if (not isinstance(data, list) or
            not all(type(token) is int and token >= 0 for token in data)):
        raise Invalid("ids file must contain an array of non-negative integer token ids")
    return data


def compare(left, right):
    left_tokens, left_paths = left
    right_tokens, right_paths = right
    common = min(len(left_tokens), len(right_tokens))
    token_mismatch = next(
        (i for i in range(common) if left_tokens[i] != right_tokens[i]), None)
    if token_mismatch is None and len(left_tokens) != len(right_tokens):
        token_mismatch = common
    prefix_length = common if token_mismatch is None else token_mismatch
    path_mismatch = next(
        (i for i in range(prefix_length) if left_paths[i] != right_paths[i]), None)
    return {
        "equal": token_mismatch is None,
        "first_token_mismatch": None if token_mismatch is None else token_mismatch + 1,
        "first_path_mismatch": None if path_mismatch is None else path_mismatch + 1,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare upstream token/path parity")
    parser.add_argument("--ids", required=True, metavar="JSON_FILE")
    parser.add_argument("--limit", type=int, default=192)
    parser.add_argument("--left", type=int, default=2)
    parser.add_argument("--right", type=int, default=8)
    parser.add_argument("--step", type=int)
    parser.add_argument("engine", nargs=argparse.REMAINDER,
                        help="-- ENGINE ARGS")
    args = parser.parse_args(argv)
    try:
        if args.limit < 1:
            raise Invalid("limit must be positive")
        if not 1 <= args.left <= 8 or not 1 <= args.right <= 8:
            raise Invalid("engine widths must be between 1 and 8")
        if args.step is not None and not 1 <= args.step <= args.limit:
            raise Invalid("step must be between 1 and limit")
        command = args.engine
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            raise Invalid("missing ENGINE ARGS after --")
        ids = load_ids(args.ids)
        worker = Worker(command)
        try:
            left = run_worker(worker, ids, args.limit, args.left)
            right = run_worker(worker, ids, args.limit, args.right, args.step)
            result = compare(left, right)
            print(json.dumps(result, separators=(",", ":")))
            return 0 if result["equal"] else 1
        finally:
            worker.close()
    except (Invalid, OSError, UnicodeError) as exc:
        message = str(exc) if isinstance(exc, Invalid) else "engine or file I/O failed"
        print(json.dumps({"error": message}, separators=(",", ":")), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
