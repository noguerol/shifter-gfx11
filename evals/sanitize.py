"""Helpers to keep public evaluation artifacts free of private host/path data."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


def public_url(url: str) -> str:
    """Replace any non-loopback host with localhost while keeping scheme/port/path."""
    try:
        s = urlsplit(str(url))
        host = s.hostname or ""
        if host in ("127.0.0.1", "localhost", "::1"):
            return str(url)
        netloc = f"127.0.0.1:{s.port}" if s.port else "127.0.0.1"
        return urlunsplit((s.scheme or "http", netloc, s.path, s.query, s.fragment))
    except Exception:
        return "http://127.0.0.1:18091/v1"


def public_artifact_path(path) -> str | None:
    if not path:
        return None
    name = Path(str(path)).name
    return f"evals/{name}"


def public_tokenizer_path(_path) -> str:
    return "model/tokenizer.json"


def public_corpus_path(_path) -> str:
    return "corpus"


def public_cmd(cmd, url=None) -> list[str]:
    """Return a publication-safe command list (relative script paths, placeholders, loopback URL)."""
    out = []
    prev = None
    for raw in cmd:
        s = str(raw)
        if s == sys.executable or (
            "/" in s and Path(s).name.startswith("python") and not s.startswith("http")
        ):
            out.append("python")
        elif s.startswith(("http://", "https://")):
            out.append(public_url(s))
        elif prev == "--tokenizer":
            out.append(public_tokenizer_path(s))
        elif prev == "--corpus":
            out.append(public_corpus_path(s))
        elif prev == "--out":
            out.append(public_artifact_path(s) or s)
        else:
            p = Path(s)
            if p.suffix == ".py" and (p.exists() or p.parent.name == "evals"):
                out.append(f"evals/{p.name}")
            else:
                out.append(s)
        prev = s
    return out


def sanitize_text(text: str) -> str:
    """Scrub private URLs/paths from free-form stderr snippets."""
    text = re.sub(r"https?://[^\s\"']+", lambda m: public_url(m.group(0)), text)
    text = re.sub(r"(?:" + "/home/[^/\s]+|/Users/[^/\s]+|/var" + "/home/[^/\s]+)", "/home/<user>", text)
    text = re.sub(r"/mnt/[^\s\"']+", "/path/to/artifacts", text)
    return text
