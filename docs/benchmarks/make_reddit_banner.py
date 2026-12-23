#!/usr/bin/env python3
"""Render the OFF / shifter-gfx11 announcement banner.

OFFSET/PRINT substrate: paper-warm ground, pure ink, one signal-blue flood.
Outputs 2400x1260 master and 1200x630 Reddit/GitHub/HF preview.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "docs" / "assets"
PAPER = "#F4F1EA"
INK = "#000000"
WHITE = "#FFFFFF"
BLUE = "#001AFF"
FONT_DIR = Path.home() / ".local/share/fonts/off"
FONT_FILES = {
    "display": "Silkscreen-Regular.ttf",
    "text": "InterTight-Regular.ttf",
    "text-semi": "InterTight-SemiBold.ttf",
    "mono": "IBMPlexMono-Regular.ttf",
    "mono-semi": "IBMPlexMono-SemiBold.ttf",
}
BAYER8 = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
]


def font(kind: str, size: int, font_dir: Path) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_dir / FONT_FILES[kind]), size)


def tracked(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
            fnt: ImageFont.FreeTypeFont, fill: str, tracking: float = 0.0,
            anchor: str = "la") -> float:
    """Draw text with optional tracking; supports left/right anchor."""
    if anchor == "ra":
        width = sum(draw.textlength(ch, font=fnt) + tracking for ch in text) - tracking
        x = xy[0] - width
    else:
        x = xy[0]
    y = xy[1]
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill)
        x += draw.textlength(ch, font=fnt) + tracking
    return x


def bayer_strip(draw: ImageDraw.ImageDraw, x0: int, y0: int, cols: int,
                rows: int, cell: int, color: str) -> None:
    for r in range(rows):
        for c in range(cols):
            density = (c + 0.5) / cols
            if BAYER8[r % 8][c % 8] < density * 64:
                draw.rectangle((x0 + c * cell, y0 + r * cell,
                                x0 + (c + 1) * cell - 1, y0 + (r + 1) * cell - 1),
                               fill=color)


def logo_mask(path: Path, height: int) -> Image.Image:
    src = Image.open(path).convert("L")
    alpha = Image.eval(src, lambda v: 255 - v)
    w = round(src.width * height / src.height)
    alpha = alpha.resize((w, height), Image.Resampling.LANCZOS)
    # ink-coloured image with alpha from source luminance
    out = Image.new("RGBA", (w, height), (0, 0, 0, 0))
    ink = Image.new("RGBA", (w, height), (0, 0, 0, 255))
    out.paste(ink, (0, 0), alpha)
    return out


def render(width: int = 2400, height: int = 1260,
           font_dir: Path = FONT_DIR, logo_path: Path | None = None) -> Image.Image:
    logo_path = logo_path or (ASSETS / "off-logo.png")
    im = Image.new("RGB", (width, height), PAPER)
    d = ImageDraw.Draw(im)
    s = width / 2400.0

    def S(v: float) -> int:
        return round(v * s)

    # fonts at 2400 scale
    f_display = font("display", S(128), font_dir)
    f_model = font("text-semi", S(76), font_dir)
    f_body = font("text", S(38), font_dir)
    f_body_semi = font("text-semi", S(34), font_dir)
    f_metric = font("display", S(112), font_dir)
    f_metric_small = font("display", S(76), font_dir)
    f_unit = font("text-semi", S(40), font_dir)
    f_label = font("mono-semi", S(27), font_dir)
    f_kicker = font("mono-semi", S(28), font_dir)
    f_mono = font("mono", S(25), font_dir)
    f_mono_small = font("mono", S(21), font_dir)
    f_sub = font("text", S(28), font_dir)
    f_metric_sub = font("text", S(28), font_dir)
    f_footer_bold = font("text-semi", S(32), font_dir)

    # right signal-blue flood panel
    panel_x = S(1560)
    d.rectangle((panel_x, 0, width - 1, height - 1), fill=BLUE)

    # subtle registration marks / frame ticks in ink on paper
    for cx, cy in [(S(64), S(64)), (S(1496), S(64)), (S(64), S(1196)), (S(1496), S(1196))]:
        d.line((cx - S(10), cy, cx + S(10), cy), fill=INK, width=S(2))
        d.line((cx, cy - S(10), cx, cy + S(10)), fill=INK, width=S(2))

    # header
    logo = logo_mask(logo_path, S(82))
    im.paste(logo, (S(96), S(64)), logo)
    tracked(d, (S(1480), S(80)), "OFF / ENGINEERING", f_label, INK, S(1.2), "ra")
    tracked(d, (S(1480), S(118)), "HX 370 · RADEON 890M · 35 W", f_mono, INK, 0, "ra")
    d.line((S(96), S(170), S(1480), S(170)), fill=INK, width=S(2))

    # left: hero
    tracked(d, (S(96), S(238)), "EXPERIMENTAL RELEASE / CODING AGENTS", f_kicker, BLUE, S(1.6))
    title_y = S(292)
    tracked(d, (S(96), title_y), "SHIFTER-GFX11", f_display, INK, -S(1.5))
    tracked(d, (S(96), S(454)), "Qwen4-35B-A3B", f_model, INK, 0)
    tracked(d, (S(96), S(556)), "CALIBRATED EXL3 HYBRID · SPARSE Q4 KV/QSA · MTP3 DRAFTER · 24 GB+ APUS",
            f_mono, INK, S(0.4))
    d.multiline_text((S(96), S(616)),
                     "A pure-Vulkan fork tuned for local coding agents:\n"
                     "fast prefill, long context, multi-slot serving, lower RAM.",
                     font=f_body, fill=INK, spacing=S(10))

    # left: change cells
    d.line((S(96), S(758), S(1480), S(758)), fill=INK, width=S(2))
    cells = [
        ("PREFILL", "RDNA3.5 matrix path, batched reads,", "chunked prefill (1,059 tok/s @ 32K)"),
        ("DECODE", "LUT3-G64 dense copies, top-6 z8 routers,", "MTP3 drafter + suffix lookup"),
        ("MEMORY", "Live budget guard + sparse Q4 KV/QSA,", "14.0 GiB resident; 24 GB+ profile"),
        ("SERVING", "Shared weights, sessions + prefix cache,", "multi-slot steady state (B=4 88.7 tok/s)"),
    ]
    for i, (label, l1, l2) in enumerate(cells):
        col = i % 2
        row = i // 2
        x = S(96) if col == 0 else S(824)
        y = S(786) if row == 0 else S(934)
        tracked(d, (x, y), label, f_kicker, BLUE, S(1.6))
        d.multiline_text((x, y + S(42)), l1 + "\n" + l2, font=f_sub, fill=INK, spacing=S(6))

    # left: raster signature
    strip_y = S(1080)
    bayer_strip(d, S(96), strip_y, cols=32, rows=2, cell=S(16), color=BLUE)
    tracked(d, (S(96) + 32 * S(16) + S(24), strip_y + S(18)),
            "RASTER: BAYER 8×8 / 1-BIT / SIGNAL BLUE", f_mono_small, INK, S(0.3))

    # left: footer
    d.line((S(96), S(1140), S(1480), S(1140)), fill=INK, width=S(2))
    tracked(d, (S(96), S(1164)), "GH / noguerol/shifter-gfx11", f_mono, INK, S(0.4))
    tracked(d, (S(1480), S(1164)), "HF / off-engineering/Qwen4-35B-A3B-shifter-gfx11",
            f_mono, INK, S(0.2), "ra")
    tracked(d, (S(96), S(1210)), "OFF / 2026-12-23 / SHIFTER-GFX11 / 2400×1260 / EN",
            f_mono_small, INK, S(0.4))

    # right panel helper
    px = S(1624)
    pr = S(2336)
    tracked(d, (px, S(82)), "SPECIMEN / 01", f_label, WHITE, S(1.2))
    tracked(d, (pr, S(84)), "HX 370 · 35 W", f_mono, WHITE, 0, "ra")
    d.line((px, S(132), pr, S(132)), fill=WHITE, width=S(2))

    def metric_block(y: int, value: str, unit: str, label: str, sub: str,
                     value_font: ImageFont.FreeTypeFont) -> None:
        tracked(d, (px, S(y)), value, value_font, WHITE, -S(1.0))
        vw = sum(d.textlength(ch, font=value_font) - S(1.0) for ch in value)
        d.text((px + vw + S(16), S(y) + S(38)), unit, font=f_unit, fill=WHITE)
        tracked(d, (px, S(y + 126)), label, f_label, WHITE, S(1.0))
        tracked(d, (px, S(y + 164)), sub, f_metric_sub, WHITE, 0)

    metric_block(178, "63.8", "tok/s", "SINGLE-SLOT DECODE · CODE",
                 "prose 56.3 · copy 107.8 tok/s", f_metric)
    d.line((px, S(388), pr, S(388)), fill=WHITE, width=S(2))
    metric_block(426, "1,059", "tok/s", "COLD PREFILL · 32K TOKENS",
                 "4K 938–982 · 16K 1,056–1,063 tok/s", f_metric)
    d.line((px, S(636), pr, S(636)), fill=WHITE, width=S(2))
    metric_block(674, "88.7", "tok/s", "MULTI-SLOT AGGREGATE DECODE · B=4",
                 "B=2 64.5 · B=3 82.5 tok/s · per-slot 22.2", f_metric)
    d.line((px, S(884), pr, S(884)), fill=WHITE, width=S(2))

    # quality block
    tracked(d, (px, S(920)), "QUALITY · SMALL SAMPLE", f_label, WHITE, S(1.0))
    tracked(d, (px, S(966)), "78.0%", f_metric_small, WHITE, -S(1.0))
    tracked(d, (px, S(1056)), "MMLU-300 · 234/300", f_mono, WHITE, 0)
    qx = S(2000)
    tracked(d, (qx, S(966)), "96.0%", f_metric_small, WHITE, -S(1.0))
    tracked(d, (qx, S(1056)), "GSM8K-100 · 96/100", f_mono, WHITE, 0)
    tracked(d, (pr, S(920)), "AGENTIC · 22/22", f_mono, WHITE, 0, "ra")

    # context / memory block
    d.line((px, S(1112), pr, S(1112)), fill=WHITE, width=S(2))
    tracked(d, (px, S(1142)), "256K CONTEXT · 260K TOKENS TESTED",
            f_footer_bold, WHITE, 0)
    tracked(d, (px, S(1194)), "7/7 needles + multi-hop · 14.0 GiB resident",
            f_mono, WHITE, 0)

    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", type=Path, default=FONT_DIR)
    ap.add_argument("--logo", type=Path, default=ASSETS / "off-logo.png")
    args = ap.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    master = render(2400, 1260, args.font_dir, args.logo)
    master_path = ASSETS / "off-shifter-gfx11-banner.png"
    preview_path = ASSETS / "off-shifter-gfx11-banner-1200.png"
    master.save(master_path, optimize=True)
    preview = master.resize((1200, 630), Image.Resampling.LANCZOS)
    preview.save(preview_path, optimize=True)
    svg_path = ASSETS / "off-shifter-gfx11-banner.svg"
    svg_path.write_text(render_svg(args.font_dir, args.logo), encoding="utf-8")
    print(master_path)
    print(preview_path)
    print(svg_path)




# --- editable SVG export -------------------------------------------------
def _svg_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def render_svg(font_dir: Path = FONT_DIR, logo_path: Path | None = None) -> str:
    """Return a self-contained, editable SVG version of the banner."""
    import base64
    import io
    import xml.etree.ElementTree as ET  # noqa: F401 (keeps linter quiet)

    logo_path = logo_path or (ASSETS / "off-logo.png")
    logo = logo_mask(logo_path, 82)
    buf = io.BytesIO()
    logo.save(buf, format="PNG")
    logo_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def b64font(filename: str) -> str:
        return base64.b64encode((font_dir / filename).read_bytes()).decode()

    def metrics(kind: str, size: int) -> tuple[int, int]:
        return font(kind, size, font_dir).getmetrics()

    def width(text: str, kind: str, size: int, tracking: float = 0.0) -> float:
        f = font(kind, size, font_dir)
        return sum(f.getlength(ch) + tracking for ch in text) - tracking

    texts: list[str] = []

    def T(x: float, top: float, txt: str, kind: str, size: int, fill: str,
          tracking: float = 0.0, align: str = "left", weight: str | None = None,
          family: str | None = None, ident: str | None = None) -> None:
        asc, _ = metrics(kind, size)
        baseline = top + asc
        if align == "right":
            x = x - width(txt, kind, size, tracking)
        fam = family or {
            "display": "'Silkscreen', monospace",
            "text": "'Inter Tight', sans-serif",
            "text-semi": "'Inter Tight', sans-serif",
            "mono": "'IBM Plex Mono', monospace",
            "mono-semi": "'IBM Plex Mono', monospace",
        }[kind]
        wt = weight or ("600" if kind in ("text-semi", "mono-semi") else "400")
        attrs = [f'x="{x:.2f}"', f'y="{baseline:.2f}"',
                 f'font-family="{fam}"', f'font-size="{size}"', f'font-weight="{wt}"',
                 f'fill="{fill}"']
        if tracking:
            attrs.append(f'letter-spacing="{tracking:.2f}"')
        if ident:
            attrs.append(f'id="{ident}"')
        texts.append(f'  <text {" ".join(attrs)}>{_svg_escape(txt)}</text>')

    svg: list[str] = []
    svg.append('<?xml version="1.0" encoding="UTF-8"?>')
    svg.append('<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1260" viewBox="0 0 2400 1260" role="img" aria-labelledby="banner-title banner-desc">')
    svg.append('  <title id="banner-title">OFF / shifter-gfx11 — Qwen4-35B-A3B on HX 370 (35 W)</title>')
    svg.append('  <desc id="banner-desc">Editable announcement banner: OFF / shifter-gfx11, Qwen4-35B-A3B calibrated EXL3 hybrid. Metrics: 63.8 tok/s single-slot code decode; 1,059 tok/s cold prefill 32K; 88.7 tok/s multi-slot aggregate decode B=4; MMLU-300 78.0%; GSM8K-100 96.0%; 22/22 agentic; 256K context, 260K tokens tested; 14.0 GiB resident. OFF brand: PRINT paper-warm substrate, ink, signal-blue flood, Bayer 8x8 raster.</desc>')
    svg.append('  <defs><style>')
    svg.append(f"    @font-face {{ font-family: 'Silkscreen'; font-style: normal; font-weight: 400; src: url(data:font/ttf;base64,{b64font('Silkscreen-Regular.ttf')}) format('truetype'); }}")
    svg.append(f"    @font-face {{ font-family: 'Inter Tight'; font-style: normal; font-weight: 400; src: url(data:font/ttf;base64,{b64font('InterTight-Regular.ttf')}) format('truetype'); }}")
    svg.append(f"    @font-face {{ font-family: 'Inter Tight'; font-style: normal; font-weight: 600; src: url(data:font/ttf;base64,{b64font('InterTight-SemiBold.ttf')}) format('truetype'); }}")
    svg.append(f"    @font-face {{ font-family: 'IBM Plex Mono'; font-style: normal; font-weight: 400; src: url(data:font/ttf;base64,{b64font('IBMPlexMono-Regular.ttf')}) format('truetype'); }}")
    svg.append(f"    @font-face {{ font-family: 'IBM Plex Mono'; font-style: normal; font-weight: 600; src: url(data:font/ttf;base64,{b64font('IBMPlexMono-SemiBold.ttf')}) format('truetype'); }}")
    svg.append('  </style></defs>')
    svg.append('  <!-- substrate -->')
    svg.append(f'  <rect id="paper" x="0" y="0" width="2400" height="1260" fill="{PAPER}"/>')
    svg.append(f'  <rect id="signal-blue-panel" x="1560" y="0" width="840" height="1260" fill="{BLUE}"/>')
    svg.append('  <g id="registration-marks" stroke="#000000" stroke-width="2">')
    for cx, cy in [(64, 64), (1496, 64), (64, 1196), (1496, 1196)]:
        svg.append(f'    <line x1="{cx-10}" y1="{cy}" x2="{cx+10}" y2="{cy}"/>')
        svg.append(f'    <line x1="{cx}" y1="{cy-10}" x2="{cx}" y2="{cy+10}"/>')
    svg.append('  </g>')

    # header
    svg.append('  <!-- header -->')
    svg.append(f'  <image id="off-logo" x="96" y="64" width="100" height="82" href="{logo_uri}"/>')
    T(1480, 80, "OFF / ENGINEERING", "mono-semi", 27, INK, 1.2, "right", ident="header-kicker")
    T(1480, 118, "HX 370 · RADEON 890M · 35 W", "mono", 25, INK, 0, "right", ident="header-spec")
    svg.append(f'  <line x1="96" y1="170" x2="1480" y2="170" stroke="{INK}" stroke-width="2"/>')

    # hero
    svg.append('  <!-- hero -->')
    T(96, 238, "EXPERIMENTAL RELEASE / CODING AGENTS", "mono-semi", 28, BLUE, 1.6, ident="kicker")
    T(96, 292, "SHIFTER-GFX11", "display", 128, INK, -1.5, ident="repo-title")
    T(96, 454, "Qwen4-35B-A3B", "text-semi", 76, INK, 0, ident="model-name")
    T(96, 556, "CALIBRATED EXL3 HYBRID · SPARSE Q4 KV/QSA · MTP3 DRAFTER · 24 GB+ APUS",
      "mono", 25, INK, 0.4, ident="stack-spec")
    T(96, 616, "A pure-Vulkan fork tuned for local coding agents:", "text", 38, INK, 0, ident="tagline-1")
    T(96, 616 + 38 + 10, "fast prefill, long context, multi-slot serving, lower RAM.", "text", 38, INK, 0, ident="tagline-2")
    svg.append(f'  <line x1="96" y1="758" x2="1480" y2="758" stroke="{INK}" stroke-width="2"/>')

    # change cells
    svg.append('  <!-- what changed -->')
    cells = [
        ("PREFILL", "RDNA3.5 matrix path, batched reads,", "chunked prefill (1,059 tok/s @ 32K)"),
        ("DECODE", "LUT3-G64 dense copies, top-6 z8 routers,", "MTP3 drafter + suffix lookup"),
        ("MEMORY", "Live budget guard + sparse Q4 KV/QSA,", "14.0 GiB resident; 24 GB+ profile"),
        ("SERVING", "Shared weights, sessions + prefix cache,", "multi-slot steady state (B=4 88.7 tok/s)"),
    ]
    for i, (label, l1, l2) in enumerate(cells):
        col = i % 2
        row = i // 2
        x = 96 if col == 0 else 824
        y = 786 if row == 0 else 934
        gid = ["prefill", "decode", "memory", "serving"][i]
        svg.append(f'  <g id="cell-{gid}">')
        T(x, y, label, "mono-semi", 28, BLUE, 1.6)
        T(x, y + 42, l1, "text", 28, INK, 0)
        T(x, y + 42 + 28 + 6, l2, "text", 28, INK, 0)
        svg.append('  </g>')

    # raster signature
    svg.append('  <!-- raster signature: Bayer 8x8 1-bit ramp -->')
    svg.append(f'  <g id="raster-signature" fill="{BLUE}">')
    for r in range(2):
        for c in range(32):
            density = (c + 0.5) / 32
            if BAYER8[r % 8][c % 8] < density * 64:
                svg.append(f'    <rect x="{96 + c*16}" y="{1080 + r*16}" width="16" height="16"/>')
    svg.append('  </g>')
    T(96 + 32 * 16 + 24, 1098, "RASTER: BAYER 8×8 / 1-BIT / SIGNAL BLUE", "mono", 21, INK, 0.3, ident="raster-caption")

    # footer
    svg.append('  <!-- footer -->')
    svg.append(f'  <line x1="96" y1="1140" x2="1480" y2="1140" stroke="{INK}" stroke-width="2"/>')
    T(96, 1164, "GH / noguerol/shifter-gfx11", "mono", 25, INK, 0.4, ident="footer-gh")
    T(1480, 1164, "HF / off-engineering/Qwen4-35B-A3B-shifter-gfx11", "mono", 25, INK, 0.2, "right", ident="footer-hf")
    T(96, 1210, "OFF / 2026-12-23 / SHIFTER-GFX11 / 2400×1260 / EN", "mono", 21, INK, 0.4, ident="footer-meta")

    # right panel
    svg.append('  <!-- metrics panel -->')
    svg.append('  <g id="metrics-header">')
    T(1624, 82, "SPECIMEN / 01", "mono-semi", 27, WHITE, 1.2, ident="specimen")
    T(2336, 84, "HX 370 · 35 W", "mono", 25, WHITE, 0, "right", ident="panel-hx")
    svg.append(f'    <line x1="1624" y1="132" x2="2336" y2="132" stroke="{WHITE}" stroke-width="2"/>')
    svg.append('  </g>')

    def panel_metric(y: int, value: str, unit: str, label: str, sub: str,
                     value_size: int, gid: str) -> None:
        svg.append(f'  <g id="metric-{gid}">')
        T(1624, y, value, "display", value_size, WHITE, -1.0)
        vw = sum(font("display", value_size, font_dir).getlength(ch) - 1.0 for ch in value)
        T(1624 + vw + 16, y + 38, unit, "text-semi", 40, WHITE, 0)
        T(1624, y + 126, label, "mono-semi", 27, WHITE, 1.0)
        T(1624, y + 164, sub, "text", 28, WHITE, 0)
        svg.append('  </g>')

    panel_metric(178, "63.8", "tok/s", "SINGLE-SLOT DECODE · CODE",
                 "prose 56.3 · copy 107.8 tok/s", 112, "single-slot-decode")
    svg.append(f'  <line x1="1624" y1="388" x2="2336" y2="388" stroke="{WHITE}" stroke-width="2"/>')
    panel_metric(426, "1,059", "tok/s", "COLD PREFILL · 32K TOKENS",
                 "4K 938–982 · 16K 1,056–1,063 tok/s", 112, "cold-prefill")
    svg.append(f'  <line x1="1624" y1="636" x2="2336" y2="636" stroke="{WHITE}" stroke-width="2"/>')
    panel_metric(674, "88.7", "tok/s", "MULTI-SLOT AGGREGATE DECODE · B=4",
                 "B=2 64.5 · B=3 82.5 tok/s · per-slot 22.2", 112, "aggregate-decode")
    svg.append(f'  <line x1="1624" y1="884" x2="2336" y2="884" stroke="{WHITE}" stroke-width="2"/>')

    svg.append('  <!-- quality -->')
    svg.append('  <g id="metric-quality">')
    T(1624, 920, "QUALITY · SMALL SAMPLE", "mono-semi", 27, WHITE, 1.0)
    T(2336, 920, "AGENTIC · 22/22", "mono", 25, WHITE, 0, "right")
    T(1624, 966, "78.0%", "display", 76, WHITE, -1.0)
    T(1624, 1056, "MMLU-300 · 234/300", "mono", 25, WHITE, 0)
    T(2000, 966, "96.0%", "display", 76, WHITE, -1.0)
    T(2000, 1056, "GSM8K-100 · 96/100", "mono", 25, WHITE, 0)
    svg.append('  </g>')

    svg.append('  <!-- context / memory -->')
    svg.append('  <g id="metric-context">')
    svg.append(f'    <line x1="1624" y1="1112" x2="2336" y2="1112" stroke="{WHITE}" stroke-width="2"/>')
    T(1624, 1142, "256K CONTEXT · 260K TOKENS TESTED", "text-semi", 32, WHITE, 0)
    T(1624, 1194, "7/7 needles + multi-hop · 14.0 GiB resident", "mono", 25, WHITE, 0)
    svg.append('  </g>')

    svg.extend(texts)
    svg.append('</svg>')
    return "\n".join(svg) + "\n"

if __name__ == "__main__":
    main()
