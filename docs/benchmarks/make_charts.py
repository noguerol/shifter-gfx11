#!/usr/bin/env python3
"""Generate the HX 370 35 W comparison charts from docs/benchmarks/data.json.

No third-party dependencies: writes light/dark SVGs under docs/charts/.
Run from the repository root: python3 docs/benchmarks/make_charts.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "charts"
DATA = json.loads((HERE / "data.json").read_text())

FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
RUNS = ("shifter-gfx11", "shifter-780m", "llama.cpp")
LABELS = {
    "shifter-gfx11": "shifter-gfx11 (this fork)",
    "shifter-780m": "shifter-780m (stock)",
    "llama.cpp": "llama.cpp b13327 (vanilla)",
}

THEMES = {
    "light": {
        "bg": "#ffffff",
        "border": "#d0d7de",
        "panel": "#f6f8fa",
        "grid": "#d8dee4",
        "text": "#1f2328",
        "muted": "#59636e",
        "faint": "#8c959f",
        "fill": {
            "shifter-gfx11": "#0969da",
            "shifter-780m": "#bf8700",
            "llama.cpp": "#6e7781",
        },
        "kv": {
            "shifter-gfx11": "#79c0ff",
            "shifter-780m": "#e3b341",
            "llama.cpp": "#afb8c1",
        },
        "on_fill": "#ffffff",
        "on_kv": "#1f2328",
        "accent": "#0550ae",
        "runtime": "#d0d7de",
        "on_runtime": "#1f2328",
    },
    "dark": {
        "bg": "#0d1117",
        "border": "#30363d",
        "panel": "#161b22",
        "grid": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "faint": "#6e7681",
        "fill": {
            "shifter-gfx11": "#58a6ff",
            "shifter-780m": "#d29922",
            "llama.cpp": "#8b949e",
        },
        "kv": {
            "shifter-gfx11": "#1f6feb",
            "shifter-780m": "#9e6a03",
            "llama.cpp": "#484f58",
        },
        "on_fill": "#0d1117",
        "on_kv": "#e6edf3",
        "accent": "#79c0ff",
        "runtime": "#30363d",
        "on_runtime": "#e6edf3",
    },
}


def t(x: float, y: float, s: str, size: float = 11.5, weight: int = 400,
      fill: str = "#000", anchor: str = "start", opacity: float | None = None) -> str:
    op = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{op}>{escape(s)}</text>')


def rect(x: float, y: float, w: float, h: float, fill: str, stroke: str | None = None,
         sw: float = 1, rx: float = 0, dash: str | None = None, opacity: float | None = None) -> str:
    extra = ""
    if stroke:
        extra += f' stroke="{stroke}" stroke-width="{sw}"'
    if rx:
        extra += f' rx="{rx:.1f}"'
    if dash:
        extra += f' stroke-dasharray="{dash}"'
    if opacity is not None:
        extra += f' opacity="{opacity:.2f}"'
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{extra}/>'


def line(x1: float, y1: float, x2: float, y2: float, stroke: str, sw: float = 1,
         dash: str | None = None, opacity: float | None = None) -> str:
    extra = f' opacity="{opacity:.2f}"' if opacity is not None else ""
    if dash:
        extra += f' stroke-dasharray="{dash}"'
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{extra}/>')


def circle(cx: float, cy: float, r: float, fill: str, stroke: str, sw: float = 2) -> str:
    return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>')


def polyline(points: list[tuple[float, float]], stroke: str, sw: float = 3) -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (f'<polyline points="{pts}" fill="none" stroke="{stroke}" stroke-width="{sw}" '
            f'stroke-linejoin="round" stroke-linecap="round"/>')


def card(theme: dict, title: str, subtitle: str, height: int, desc: str) -> list[str]:
    w = 960
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{height}" viewBox="0 0 {w} {height}" role="img">',
        f"<title>{escape(title)}</title>",
        f"<desc>{escape(desc)}</desc>",
        rect(0.5, 0.5, w - 1, height - 1, theme["bg"], theme["border"], 1, 12),
        t(26, 34, title, 17, 700, theme["text"]),
        t(26, 55, subtitle, 11.5, 400, theme["muted"]),
    ]


def legend(theme: dict, y: float, labels: list[tuple[str, str]] | None = None) -> list[str]:
    """Coloured-square legend row starting at x=26."""
    out: list[str] = []
    x = 26.0
    for key, label in labels or [(r, LABELS[r]) for r in RUNS]:
        out.append(rect(x, y - 9, 11, 11, theme["fill"][key], rx=2.5))
        out.append(t(x + 16, y, label, 11.5, 500, theme["muted"]))
        x += 16 + len(label) * 6.5 + 22
    return out


def footnotes(theme: dict, lines: list[str], y0: float, step: float = 19) -> list[str]:
    return [t(26, y0 + i * step, ln, 10.0, 400, theme["muted"]) for i, ln in enumerate(lines)]


def callout(theme: dict, y: float, h: float, text: str) -> list[str]:
    return [
        rect(26, y, 908, h, theme["panel"], theme["border"], 1, 8),
        t(480, y + h / 2 + 4, text, 11.5, 600, theme["text"], "middle"),
    ]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half) * 100, (centre + half) * 100


# --------------------------------------------------------------------------- #
# 1. Single-slot decode speed
# --------------------------------------------------------------------------- #
def chart_decode(theme: dict) -> str:
    h = 520
    out = card(
        theme,
        "Single-slot decode speed on HX 370 (35 W)",
        "Tokens/s (higher is better) · Qwen4-35B-A3B · 12 samples/task (6 prompts × 2 cycles) · ~2.7K-token prompt · 128 greedy tokens",
        h,
        "Grouped bar chart comparing single-slot decode throughput on code, prose and copy tasks for shifter-gfx11, stock shifter-780m and vanilla llama.cpp at 35 W.",
    )
    out += legend(theme, 81)

    x0, x1, y0, y1 = 60.0, 920.0, 104.0, 390.0
    ymax = 140.0

    def yy(v: float) -> float:
        return y1 - (v / ymax) * (y1 - y0)

    # horizontal grid and y labels
    for v in range(0, 141, 20):
        y = yy(v)
        out.append(line(x0, y, x1, y, theme["grid"], 1 if v else 1.4))
        out.append(t(x0 - 10, y + 4, str(v), 10.5, 500, theme["muted"], "end"))

    tasks = (("code", "Code"), ("prose", "Prose"), ("copy", "Copy / edit"))
    group_w = (x1 - x0) / len(tasks)
    bar_w, gap = 46.0, 8.0
    for gi, (key, label) in enumerate(tasks):
        centre = x0 + (gi + 0.5) * group_w
        out.append(t(centre, y1 + 24, label, 12.0, 600, theme["text"], "middle"))
        bundle_w = bar_w * 3 + gap * 2
        start = centre - bundle_w / 2
        for ri, run in enumerate(RUNS):
            d = DATA["decode"][run][key]
            bx = start + ri * (bar_w + gap)
            by = yy(d["mean"])
            bh = y1 - by
            out.append(rect(bx, by, bar_w, bh, theme["fill"][run], rx=3))
            # observed min-max whisker
            cx = bx + bar_w / 2
            lo_y, hi_y = yy(d["min"]), yy(d["max"])
            out.append(line(cx, hi_y, cx, lo_y, theme["text"], 1.3, opacity=0.55))
            out.append(line(cx - 7, hi_y, cx + 7, hi_y, theme["text"], 1.3, opacity=0.55))
            out.append(line(cx - 7, lo_y, cx + 7, lo_y, theme["text"], 1.3, opacity=0.55))
            out.append(t(cx, hi_y - 7, f'{d["mean"]:.1f}', 10.5, 700, theme["text"], "middle"))

    # speed-up callout
    g = DATA["decode"]["shifter-gfx11"]
    u = DATA["decode"]["shifter-780m"]
    l = DATA["decode"]["llama.cpp"]
    def ratios(a: dict, b: dict) -> str:
        return " · ".join(f'{a[k]["mean"] / b[k]["mean"]:.1f}×' if a is g and b is l else f'{a[k]["mean"] / b[k]["mean"]:.2f}×' for k, _ in tasks)
    speed_txt = (
        f"vs llama.cpp: {ratios(g, l)} (code · prose · copy)     |     "
        f"vs shifter-780m: {ratios(g, u)}"
    )
    out += callout(theme, 420, 34, speed_txt)
    out += footnotes(theme, [
        "Bars = mean of 12 samples/task; whiskers = observed min–max. Serial HTTP, greedy, no thinking, same hx/http_bench.py prompts for all runtimes.",
        "llama.cpp: Unsloth UD-IQ3_XXS GGUF (3.06 bpw) + Q8 KV + lazy Engram (prefix cache active in HTTP decode run, decode rate unaffected). shifter-780m: stock EXL3 3 bpw.",
        "Only shifter-gfx11 was tested multi-slot: 90.2 aggregate tok/s at B=4 in direct decode_batch (not directly comparable to single-slot HTTP means).",
    ], 482, 17)
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# 2. Cold prefill throughput
# --------------------------------------------------------------------------- #
def chart_prefill(theme: dict) -> str:
    h = 510
    out = card(
        theme,
        "Cold prefill throughput on HX 370 (35 W)",
        "Tokens/s (higher is better) · Qwen4-35B-A3B · cold prompt, 32 generated tokens · llama.cpp with cache_prompt=false",
        h,
        "Line chart comparing cold prefill throughput at roughly 4K, 16K and 32K prompt tokens for shifter-gfx11, stock shifter-780m and vanilla llama.cpp at 35 W.",
    )
    out += legend(theme, 81)

    x0, x1, y0, y1 = 74.0, 924.0, 104.0, 365.0
    ymax = 1200.0
    xmax = 36000.0

    def yy(v: float) -> float:
        return y1 - (v / ymax) * (y1 - y0)

    def xx(v: float) -> float:
        return x0 + (v / xmax) * (x1 - x0)

    for v in range(0, 1201, 200):
        y = yy(v)
        out.append(line(x0, y, x1, y, theme["grid"], 1 if v else 1.4))
        out.append(t(x0 - 10, y + 4, f"{v:,}", 10.5, 500, theme["muted"], "end"))

    label_pos = {
        "shifter-gfx11": "above",
        "shifter-780m": "below",
        "llama.cpp": "above",
    }
    for run in RUNS:
        pts = [(xx(p["tokens"]), yy(p["tok_s"])) for p in DATA["prefill"][run]]
        out.append(polyline(pts, theme["fill"][run], 3))
        for p, (px, py) in zip(DATA["prefill"][run], pts):
            out.append(circle(px, py, 4.6, theme["bg"], theme["fill"][run], 2.6))
            dy = -10 if label_pos[run] == "above" else 18
            out.append(t(px, py + dy, f'{p["tok_s"]:,}', 10.5, 700, theme["text"], "middle"))

    # x labels
    for p in DATA["prefill"]["shifter-gfx11"]:
        px = xx(p["tokens"])
        th = p["tokens"] // 1024
        out.append(t(px, y1 + 24, f"{th}K", 12.0, 600, theme["text"], "middle"))
        out.append(t(px, y1 + 39, f'{p["tokens"]:,} tok', 9.8, 400, theme["muted"], "middle"))

    g, u, l = (DATA["prefill"][r] for r in RUNS)
    vs_llama = [a["tok_s"] / b["tok_s"] for a, b in zip(g, l)]
    vs_up = [a["tok_s"] / b["tok_s"] for a, b in zip(g, u)]
    out += callout(
        theme, 432, 34,
        f"shifter-gfx11: {min(vs_llama):.1f}×–{max(vs_llama):.1f}× llama.cpp · "
        f"{min(vs_up):.2f}×–{max(vs_up):.2f}× stock shifter-780m"
    )
    out += footnotes(theme, [
        "Cold prefill via hx/ctx_http.py on the same corpus; no prefix reuse. llama.cpp needed cache_prompt=false to avoid its automatic prefix cache.",
        "Cold prefill (2 cold passes): 4K 938–982 tok/s (4.2–4.4 s), 16K 1,056–1,063 (15.5 s), 32K 1,059 (31.0 s); the 32K TTFT is 31.0 s vs 33.8 s (shifter-780m) vs 81.6 s (llama.cpp).",
    ], 486, 17)
    out.append("</svg>")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# 3. Quality: MMLU-300 and GSM8K-100
# --------------------------------------------------------------------------- #
def chart_quality(theme: dict) -> str:
    h = 510
    out = card(
        theme,
        "Quality on the small release eval",
        "Percent correct (higher is better) · MMLU-300 · GSM8K-100 · Combined 400 · greedy, no thinking · whiskers = 95% Wilson CI",
        h,
        "Grouped bar chart of quality evaluation accuracy on MMLU-300, GSM8K-100 and the combined 400-question sample for shifter-gfx11, stock shifter-780m and vanilla llama.cpp, with 95% Wilson confidence intervals.",
    )
    out += legend(theme, 81)

    x0, x1, y0, y1 = 74.0, 924.0, 104.0, 388.0
    ymax = 110.0

    def yy(v: float) -> float:
        return y1 - (v / ymax) * (y1 - y0)

    for v in range(0, 101, 20):
        y = yy(v)
        out.append(line(x0, y, x1, y, theme["grid"], 1 if v else 1.4))
        out.append(t(x0 - 10, y + 4, f"{v}%", 10.5, 500, theme["muted"], "end"))

    groups = (
        ("mmlu", "MMLU-300", "multiple choice"),
        ("gsm", "GSM8K-100", "arithmetic"),
        ("combined", "Combined 400", "MMLU + GSM8K"),
    )
    group_w = (x1 - x0) / len(groups)
    bar_w, gap = 54.0, 7.0
    for gi, (key, label, sub) in enumerate(groups):
        centre = x0 + (gi + 0.5) * group_w
        out.append(t(centre, y1 + 24, label, 12.0, 600, theme["text"], "middle"))
        out.append(t(centre, y1 + 39, sub, 9.8, 400, theme["muted"], "middle"))
        bundle_w = bar_w * 3 + gap * 2
        start = centre - bundle_w / 2
        for ri, run in enumerate(RUNS):
            v = DATA["quality"][run][key]
            bx = start + ri * (bar_w + gap)
            by = yy(v["pct"])
            out.append(rect(bx, by, bar_w, y1 - by, theme["fill"][run], rx=3))
            cx = bx + bar_w / 2
            lo, hi = v["ci95"]
            out.append(line(cx, yy(hi), cx, yy(lo), theme["text"], 1.2, opacity=0.55))
            out.append(line(cx - 5, yy(hi), cx + 5, yy(hi), theme["text"], 1.2, opacity=0.55))
            out.append(line(cx - 5, yy(lo), cx + 5, yy(lo), theme["text"], 1.2, opacity=0.55))
            out.append(t(cx, by + 16, f'{v["pct"]:.1f}%', 9.8, 700, theme["on_fill"], "middle"))
            out.append(t(cx, by + 29, f'{v["correct"]}/{v["n"]}', 8.6, 500, theme["on_fill"], "middle"))

    out += footnotes(theme, [
        "All three runtimes evaluated with the same protocol: MMLU-300 (32 tokens, stop newline, strict parser), GSM8K-100 (1024 tokens); greedy, no thinking; raw JSONL + dataset hashes in evals/.",
        "MMLU / GSM8K counts (Q2-PRO primary): shifter-gfx11 232/300 + 97/100; stock shifter-780m 231/300 + 97/100; llama.cpp 226/300 + 96/100 (MMLU trunc 3/1/5; no-fmt 18/6/23). Legacy 3.0 bpw: 234/300 + 96/100.",
        "Small 300/100 sample, indicative only; whiskers = 95% Wilson CI. Agentic smoke suite (10 tool calls + 6 JSON + 6 code edits): all three runtimes score 22/22.",
    ], 438, 17)
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart_aggregate(theme: dict) -> str:
    h = 540
    out = card(
        theme,
        "Multi-slot aggregate decode throughput on HX 370 (35 W)",
        "Direct decode_batch steady-state · aggregate = tokens/s across all active slots · per-slot speed and speedup vs single-slot code mean",
        h,
        "Bar chart of aggregate multi-slot decode throughput B=2, B=3 and B=4 with per-slot speed and speedup against the single-slot code mean, plus speculative conditional reference.",
    )
    lx, ly = 26.0, 84.0
    out.append(rect(lx, ly - 9, 11, 11, theme["fill"]["shifter-gfx11"], theme["border"], 1, 2.5))
    out.append(t(lx + 16, ly, "aggregate decode throughput (tokens/s summed across slots)", 11.2, 500, theme["muted"]))
    lx += 440
    out.append(line(lx, ly, lx + 22, ly, "#cf222e", 2, dash="5 3"))
    out.append(t(lx + 28, ly, "single-slot code mean reference", 11.2, 500, theme["muted"]))
    x0, x1, ytop, ybot = 150.0, 912.0, 110.0, 380.0
    ymax = 120.0
    def yy(v: float) -> float:
        return ybot - (v / ymax) * (ybot - ytop)
    for v in range(0, 121, 20):
        y = yy(v)
        out.append(line(x0, y, x1, y, theme["grid"], 1 if v else 1.4))
        out.append(t(x0 - 10, y + 4, f"{v}", 10.5, 500, theme["muted"], "end"))
    ms = DATA["multi_slot"]["shifter-gfx11"]
    steady = ms["decode_batch_steady"]
    per = steady["per_slot"]
    speed = steady["speedup_vs_single_code"]
    ref = ms["single_slot_reference"]["code_mean"]
    bars = [("B=2", "2", steady["B2"], per["B2"], speed["B2"]),
            ("B=3", "3", steady["B3"], per["B3"], speed["B3"]),
            ("B=4", "4", steady["B4"], per["B4"], speed["B4"])]
    group_w = (x1 - x0) / len(bars)
    bw = 110.0
    for i, (label, b, agg, ps, sp) in enumerate(bars):
        cx = x0 + (i + 0.5) * group_w
        bx = cx - bw / 2
        by = yy(agg)
        col = theme["fill"]["shifter-gfx11"]
        out.append(rect(bx, by, bw, ybot - by, col, theme["border"], 1, 4))
        out.append(t(cx, by - 24, f"{agg:.1f} tok/s", 12.0, 700, theme["text"], "middle"))
        out.append(t(cx, by - 10, f"{sp:.2f}× vs code", 9.8, 600, theme["accent"], "middle"))
        out.append(t(cx, ybot + 23, label, 12.5, 700, theme["text"], "middle"))
        out.append(t(cx, ybot + 39, f"per-slot {ps:.1f} tok/s", 9.6, 500, theme["muted"], "middle"))
    # single-slot code mean reference line
    yr = yy(ref)
    out.append(line(x0, yr, x1, yr, "#cf222e", 2, dash="5 3"))
    out.append(t(x1 - 4, yr - 7, f"single-slot code mean {ref:.1f} tok/s", 9.4, 600, "#cf222e", "end"))
    # conditional spec note
    out.append(t(x0, 430, "Speculative verify @100% acceptance (conditional, not expected throughput): "
                         "B2K2 101.9 · B2K3 108.3 · B4K1 110.9 tok/s", 10.0, 500, theme["muted"]))
    out += footnotes(theme, [
        "Direct decode_batch steady-state at 35 W, median of 12 rounds; aggregate tokens/s = sum of tokens from all active slots per second; per-slot = aggregate / B.",
        "Reference line: Q2-PRO single-slot code mean 64.6 tok/s (HTTP 12 samples/task); prose 55.3 and copy 104.5 tok/s.",
        "Scaling is memory-bandwidth limited: B=2 63.7 (0.99×), B=3 79.6 (1.23×), B=4 90.2 (1.40×); per-slot drops 31.9 → 26.5 → 22.6 tok/s. Previous campaign B2/B3/B4: 63.8/78.6/88.7.",
        "HTTP multi-slot end-to-end wall time includes cold prefill and staggered turns; it is not decode throughput and is not used in this chart.",
    ], 462, 17)
    out.append("</svg>")
    return "\n".join(out) + "\n"


def chart_context(theme: dict) -> str:
    h = 548
    out = card(
        theme,
        "Memory accounting at 262,144 positions on 32 GB (35 W service)",
        "Model weights + runtime/workspace/state + full-context KV/QSA + headroom vs 26 GiB usable RAM · lower total is better",
        h,
        "Stacked horizontal bars of weights, runtime, full-context KV/QSA and memory headroom for shifter-gfx11, stock shifter-780m and llama.cpp on HX 370.",
    )

    # legend
    lx, ly = 26.0, 84.0
    out.append(rect(lx, ly - 9, 11, 11, theme["fill"]["shifter-gfx11"], rx=2.5))
    out.append(t(lx + 16, ly, "model weights (runtime colour)", 11.2, 500, theme["muted"]))
    lx += 208
    out.append(rect(lx, ly - 9, 11, 11, theme["runtime"], theme["border"], 1, 2.5))
    out.append(t(lx + 16, ly, "runtime / state / scratch", 11.2, 500, theme["muted"]))
    lx += 188
    out.append(rect(lx, ly - 9, 11, 11, theme["kv"]["shifter-gfx11"], rx=2.5))
    out.append(t(lx + 16, ly, "KV / QSA at 262K (lighter)", 11.2, 500, theme["muted"]))
    lx += 202
    out.append(rect(lx, ly - 9, 11, 11, theme["panel"], theme["border"], 1, 2.5, dash="3 2"))
    out.append(t(lx + 16, ly, "headroom vs 26 GiB usable RAM", 11.2, 500, theme["muted"]))

    x0, x1 = 216.0, 912.0
    ytop, ybot = 112.0, 362.0
    total_gib = DATA["context"]["usable_gib"]

    def xx(v: float) -> float:
        return x0 + (v / total_gib) * (x1 - x0)

    for v in (0, 4, 8, 12, 16, 20, 24, 26):
        x = xx(v)
        out.append(line(x, ytop, x, ybot, theme["grid"], 1 if v != 26 else 1.4,
                        dash=None if v != 26 else "4 3"))
        anchor = "start" if v == 0 else ("end" if v == 26 else "middle")
        out.append(t(x, ybot + 20, f"{v}" + (" GiB" if v in (0, 26) else ""), 10.5,
                     500 if v != 26 else 700,
                     theme["muted"] if v != 26 else theme["text"], anchor))

    rows = [
        ("shifter-gfx11", "shifter-gfx11", "262,144 configured · Q4 KV · nominal 14.4"),
        ("shifter-780m", "shifter-780m", "262,144 configured · FP16 KV · nominal 23.5"),
        ("llama.cpp", "llama.cpp b13327", "262,144 configured · Q8 KV · nominal ~18.7"),
    ]
    centres = (160.0, 238.0, 316.0)
    bh = 38.0
    for (key, title, sub), cy in zip(rows, centres):
        d = DATA["context"][key]
        by = cy - bh / 2
        out.append(t(x0 - 14, cy - 1, title, 12.0, 700, theme["text"], "end"))
        out.append(t(x0 - 14, cy + 13, sub, 9.8, 400, theme["muted"], "end"))

        # model weights
        w_end = xx(d["weights_gib"])
        ww = w_end - x0
        out.append(rect(x0, by, ww, bh, theme["fill"][key], theme["border"], 1, 3))
        out.append(t(x0 + 9, cy + 4, f'{d["weights_gib"]:.1f} GiB', 10.5, 600, theme["on_fill"]))
        if d.get("ignored_blk40_gib"):
            out.append(t(x0 + 9, cy + 17, "effective loaded", 8.6, 500, theme["on_fill"], opacity=0.85))

        # runtime / workspace / state
        r_end = xx(d["weights_gib"] + d["runtime_gib"])
        rw = r_end - w_end
        out.append(rect(w_end, by, rw, bh, theme["runtime"], theme["border"], 1, 0))
        if rw >= 38:
            rt = f'{d["runtime_gib"]:.1f}'
            if d.get("runtime_is_derived"):
                rt += "*"
            else:
                rt += " GiB"
            out.append(t(w_end + rw / 2, cy + 4, rt, 10.0, 600, theme["on_runtime"], "middle"))
        else:
            out.append(t(w_end + rw / 2, by - 6, f'~{d["runtime_gib"]:.1f}*', 9.2, 600, theme["text"], "middle"))

        # KV / QSA
        kv_end = xx(d["weights_gib"] + d["runtime_gib"] + d["kv_gib"])
        kw = kv_end - r_end
        out.append(rect(r_end, by, kw, bh, theme["kv"][key], theme["border"], 1, 0))
        kv_txt = f'{d["kv_gib"]:.1f} GiB'
        if key == "llama.cpp":
            kv_txt += "*"
        out.append(t(r_end + kw / 2, cy + 4, kv_txt, 10.2, 600, theme["on_kv"], "middle"))

        # headroom
        hx = kv_end
        hw = xx(total_gib) - hx
        out.append(rect(hx, by, hw, bh, theme["panel"], theme["border"], 1, 3, dash="3 2"))
        out.append(t(hx + hw / 2, cy + 4, f'{d["headroom_gib"]:.1f} GiB free', 9.6, 500, theme["muted"], "middle"))

    out += footnotes(theme, [
        "Q2-PRO verified to 4×192K / 1×260K on 32 GB; capacity 262,144. Vulkan device-local heap 20.67 GiB: nominal 14.44 GiB leaves 6.23 GiB before snapshots; KV/QSA 7,040 B/token in shared 4096-token blocks.",
        "Q2-PRO weights = arenas 11.07 GiB (MoE experts 9.66); runtime = resident minus arenas at default chunk=2048 = 1.65 GiB (resident 12.72 GiB). Legacy checkpoint: 12.38 arenas / 14.03 GiB.",
        "KV/QSA at full 256K (lazy committed): 1,760 MiB Q4 vs 6,512 MiB FP16. llama.cpp: first shard 16.03 GiB − 0.45 GiB ignored blk.40 MTP tensors = 15.58 GiB effective weights.",
        "llama.cpp: Q8 KV ≈ 2.66 GiB (derived); workspace ≈ 0.46 GiB* is the residual from observed 18–19 GiB host use. Its 10.73 GiB Engram shard stays lazy/mmap on disk.",
        "* Without --lazy-mode -ot per_layer_token_embd=CPU, llama-server OOM-kills on 26 GiB. Headroom shown against 26 GiB OS usable; Vulkan device-local heap is 20.67 GiB.",
        "Q2-PRO weights+KV = 12.79 GiB vs llama.cpp ≈ 18.24 GiB; default chunk=2048 runtime 1.65 GiB, total 14.44 GiB.",
    ], 408, 18)
    out.append("</svg>")
    return "\n".join(out) + "\n"




def chart_context_verified(theme: dict) -> str:
    h = 530
    out = card(
        theme,
        "Long-context verification on HX 370 (35 W)",
        "Filled prompt lengths · blue = pass · dashed = configured capacity 262,144",
        h,
        "Bar chart: 32K, 64K, 98K, 130K and 256K filled prompts pass; 262,144 is configured capacity; profiles include 4x192K, 1x256K, 2x128K, 4x128K on 32 GB and 4x128K under the 24 GB cap.",
    )
    x0, x1, ytop, ybot = 140.0, 912.0, 110.0, 390.0
    xmax = 270000.0
    def xx(v: float) -> float:
        return x0 + (v / xmax) * (x1 - x0)
    for v in (0, 65536, 131072, 196608, 262144):
        x = xx(v)
        out.append(line(x, ytop, x, ybot, theme["grid"], 1 if v else 1.4))
        lbl = f"{v//1024}K" if v else "0"
        out.append(t(x, ybot + 20, lbl, 10.5, 500, theme["muted"], "middle"))
    out.append(line(xx(262144), ytop - 8, xx(262144), ybot + 4, "#0969da", 2, dash="5 3"))
    out.append(t(xx(262144) - 5, ytop - 12, "configured capacity 262,144", 9.5, 600, theme["text"], "end"))
    rows = [
        ("32K", 32790, "7/7 needles + multi-hop"),
        ("64K", 65557, "7/7 needles + multi-hop"),
        ("96K", 98327, "7/7 needles + multi-hop"),
        ("128K", 130021, "7/7 needles + multi-hop"),
        ("260K", 260023, "7/7 needles + multi-hop + cross-position"),
    ]
    centres = [150.0 + i * 48.0 for i in range(len(rows))]
    bh = 26.0
    for (label, toks, detail), cy in zip(rows, centres):
        by = cy - bh / 2
        out.append(t(x0 - 14, cy + 4, label, 11.0, 700, theme["text"], "end"))
        out.append(rect(x0, by, xx(toks) - x0, bh, "#0969da", theme["border"], 1, 0))
        out.append(t(xx(toks) + 8, cy + 4, f"{toks:,} tok · {detail}", 9.6, 500, theme["muted"], "start"))
    out += footnotes(theme, [
        "Long-context needle matrix: 4 contexts × 7 positions (2–98%) pass 28/28 needles + 4/4 multi-hop; 260K passes 7/7 + 1/1 multi-hop.",
        "Memory profiles (Q2-PRO): 32 GB 4×192K (4/4, 768K tokens, 934 s), 4×128K, 2×128K, 4×70K, 1×256K (260K 7/7 needles+multi-hop).",
        "24 GB cap (17.5 GiB): 4×128K (4/4, 512K tokens, 602 s, peak 16.65 GiB), 1×256K, 2×128K, 1×128K, 2×64K; 16 GB cap-sim experimental 1×8K (chunk512). Real 24/16 GB hardware pending.",
    ], 448, 17)
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    builders = {
        "decode": chart_decode,
        "prefill": chart_prefill,
        "aggregate": chart_aggregate,
        "quality": chart_quality,
        "context": chart_context,
        "context-verified": chart_context_verified,
    }
    for name, fn in builders.items():
        for theme_name, theme in THEMES.items():
            path = OUT / f"hx370-35w-{name}-{theme_name}.svg"
            path.write_text(fn(theme), encoding="utf-8")
            print(f"wrote {path.relative_to(OUT.parent.parent)}")


if __name__ == "__main__":
    main()
