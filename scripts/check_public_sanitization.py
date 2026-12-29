#!/usr/bin/env python3
"""Fail if public repositories contain private hosts, paths, IPs or blocklisted terms.

Scans tracked files (or all text files with --root) while skipping third-party,
build and binary artifacts. Set PUBLIC_SANITIZE_BLOCKLIST to a private file of
one regex per line for additional machine/user-specific terms.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", "build", ".venv", "third_party", "node_modules", "__pycache__", ".cache"}
SKIP_SUFFIXES = {".safetensors", ".gguf", ".bin", ".png", ".jpg", ".jpeg", ".webp", ".pyc", ".o", ".so", ".a"}
MAX_BYTES = 64 * 1024 * 1024

GENERIC = [
    ("private_home_path", re.compile(r"/(?:home|Users)/(?!<)[A-Za-z0-9_.-]+")),
    ("var_home_path", re.compile("/var" + "/home/")),
    ("mnt_path", re.compile(r"/mnt/[A-Za-z0-9_.-]+")),
    ("private_ipv4", re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
        r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b")),
    ("tail" + "scale", re.compile("tail" + r"scale|ts\.net|tail" + "net", re.I)),
]


def load_blocklist():
    p = os.environ.get("PUBLIC_SANITIZE_BLOCKLIST")
    if not p:
        return []
    out = []
    for line in Path(p).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append((f"blocklist:{line}", re.compile(line, re.I)))
    return out


def candidate_files(root: Path, all_files: bool):
    git = root / ".git"
    if git.exists() and not all_files:
        try:
            rel = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
            return [root / x for x in rel]
        except Exception:
            pass
    files = []
    for dp, ds, fs in os.walk(root):
        ds[:] = [d for d in ds if d not in SKIP_DIRS]
        for fn in fs:
            files.append(Path(dp) / fn)
    return files


def is_text(data: bytes) -> bool:
    return b"\x00" not in data[:4096]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--all-files", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    rules = GENERIC + load_blocklist()
    hits = []
    for p in candidate_files(root, a.all_files):
        rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)
        if any(part in SKIP_DIRS for part in p.parts) or p.suffix.lower() in SKIP_SUFFIXES:
            continue
        try:
            if p.stat().st_size > MAX_BYTES:
                continue
            data = p.read_bytes()
        except OSError:
            continue
        if not is_text(data):
            continue
        txt = data.decode("utf-8", "ignore")
        file_rules = GENERIC if p.name in {"tokenizer.json", "vocab.json", "merges.txt", "tiktoken.model"} else rules
        for i, line in enumerate(txt.splitlines(), 1):
            for name, rx in file_rules:
                m = rx.search(line)
                if m:
                    hits.append(f"{rel}:{i}: [{name}] {m.group(0)}")
    if hits:
        for h in hits[:80]:
            print(h, file=sys.stderr)
        print(f"[sanitize] FAIL: {len(hits)} private trace(s) found", file=sys.stderr)
        return 1
    print(f"[sanitize] OK: {root} ({len(rules)} rules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
