#!/usr/bin/env python3
"""Generate the ptmweight marks (SVG, PNG, ICO) in docs/assets/brand/. Dev only.

The mark shares the visual language of its sibling projects KinOpt and TFOpt (navy tile, drafting grid, copper
gear). Inside: a kinase and a transcription factor joined to one target by edges whose widths stand for the α
weights, above a weight that varies over time, α(t): the smooth curve of the L2 variation and the steps of the L1
one. No font is used.

Usage:
    python3 tools/build_brand.py
Rasters (logo-512.png, apple-touch-icon.png, social-preview.png, favicon.ico) are made with Inkscape when it is
on PATH.
"""
import math
import shutil
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "brand"
NAVY, NAVY_LINE, COPPER, COPPER_DARK = "#1f2a44", "#34415f", "#c4692f", "#8f4a22"
ORANGE, AMBER, RED, TEAL, BLUE, EDGE = "#ff9f1c", "#ffbf69", "#e71d36", "#2ec4b6", "#3a8fd6", "#8fa3c7"


def gear(cx, cy, outer, root, inner, teeth):
    """A gear ring as one path (outer toothed contour plus a circular hole, even-odd)."""
    step = 2 * math.pi / teeth
    pts = []
    for i in range(teeth):
        a = i * step - math.pi / 2
        for da, r in ((-0.30, root), (-0.19, outer), (0.19, outer), (0.30, root)):
            pts.append((cx + r * math.cos(a + da * step), cy + r * math.sin(a + da * step)))
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"
    hole = f"M{cx - inner} {cy}a{inner} {inner} 0 1 0 {2 * inner} 0a{inner} {inner} 0 1 0 {-2 * inner} 0Z"
    return d + hole


def mark(prefix="m"):
    """The full mark on a 512 x 512 canvas (inner SVG)."""
    grid = "".join(f"M{v} 0V512M0 {v}H512" for v in (64, 256, 448))
    kinase, tf, target = (150, 196, BLUE, 30), (300, 128, TEAL, 24), (318, 250)
    edges = "".join(
        f'<path d="M{x} {y}L{target[0]} {target[1]}" stroke="{EDGE}" stroke-width="{w}" stroke-linecap="round"/>'
        for (x, y, _, _), w in ((kinase, 18), (tf, 8)))
    nodes = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>' for x, y, c, r in (kinase, tf))
    # α(t) over time: the smooth path (L2 variation) and the steps of the L1 variation, rising to a plateau
    steps = "M100 398H176V366H236V318H300V296H420"
    smooth = "M96 400C150 400 170 384 200 362C232 338 250 314 290 302C330 292 370 290 424 290"
    obs = ((128, 396), (184, 378), (228, 344), (270, 316), (330, 298), (388, 292))
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="8"/>' for x, y in obs)
    return f"""<defs>
<linearGradient id="{prefix}-wave" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{ORANGE}"/><stop offset="0.55" stop-color="{AMBER}"/><stop offset="1" stop-color="{RED}"/></linearGradient>
<clipPath id="{prefix}-in"><circle cx="256" cy="256" r="164"/></clipPath>
<clipPath id="{prefix}-tile"><rect width="512" height="512" rx="104"/></clipPath>
</defs>
<g clip-path="url(#{prefix}-tile)"><rect width="512" height="512" fill="{NAVY}"/><path d="{grid}M0 0L512 512M512 0L0 512" stroke="{NAVY_LINE}" stroke-width="3" fill="none"/></g>
<path d="{gear(256, 256, 232, 200, 172, 12)}" fill="{COPPER}" fill-rule="evenodd" stroke="{COPPER_DARK}" stroke-width="6" stroke-linejoin="round"/>
<circle cx="256" cy="256" r="172" fill="{NAVY}"/>
<g clip-path="url(#{prefix}-in)">
<path d="{steps}" stroke="{BLUE}" stroke-width="10" fill="none" stroke-linejoin="round" opacity="0.7"/>
<path d="{smooth}" stroke="url(#{prefix}-wave)" stroke-width="20" fill="none" stroke-linecap="round"/>
<g fill="#ffffff" stroke="{NAVY}" stroke-width="4">{dots}</g>
{edges}
</g>
<g stroke="#ffffff" stroke-width="7">{nodes}</g>
<circle cx="{target[0]}" cy="{target[1]}" r="32" fill="{RED}" stroke="#ffffff" stroke-width="7"/>"""


def favicon():
    """A simplified mark that stays legible at 16 px: tile, copper ring, two weighted edges, the target."""
    return f"""<rect width="64" height="64" rx="14" fill="{NAVY}"/>
<path d="{gear(32, 32, 30, 25.5, 21.5, 8)}" fill="{COPPER}" fill-rule="evenodd"/>
<path d="M19 30L37 33" stroke="{EDGE}" stroke-width="5" stroke-linecap="round"/>
<path d="M36 19L37 33" stroke="{EDGE}" stroke-width="2.5" stroke-linecap="round"/>
<path d="M14 45H24V41H32V38H50" stroke="{AMBER}" stroke-width="3" fill="none" stroke-linejoin="round"/>
<circle cx="19" cy="30" r="5.5" fill="{BLUE}"/><circle cx="36" cy="19" r="4.5" fill="{TEAL}"/>
<circle cx="37" cy="33" r="6.5" fill="{RED}" stroke="#fff" stroke-width="2"/>"""


def social():
    """The GitHub social preview (1280 x 640): the mark on the navy ground, no text."""
    return (f'<rect width="1280" height="640" fill="{NAVY}"/>'
            f'<g transform="translate(400 80) scale({480 / 512})">{mark("s")}</g>')


def svg(view_w, view_h, body, label):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {view_w} {view_h}" role="img" '
            f'aria-label="{label}">{body}</svg>\n')


def rasters():
    """PNG and ICO versions, if Inkscape is available."""
    inkscape = shutil.which("inkscape")
    if not inkscape:
        print("inkscape not found: rasters not written")
        return
    jobs = [("logo-512.png", "logo.svg", 512, 512), ("apple-touch-icon.png", "logo.svg", 180, 180),
            ("social-preview.png", "social-preview.svg", 1280, 640)]
    jobs += [(f"favicon-{s}.png", "favicon.svg", s, s) for s in (16, 32, 48)]
    for name, src, w, h in jobs:
        subprocess.run([inkscape, str(OUT / src), "-w", str(w), "-h", str(h), "-o", str(OUT / name)],
                       check=True, capture_output=True)
    # ICO container with PNG entries (16, 32, 48)
    images = [(s, (OUT / f"favicon-{s}.png").read_bytes()) for s in (16, 32, 48)]
    head = bytearray(6 + 16 * len(images))
    struct.pack_into("<HHH", head, 0, 0, 1, len(images))
    offset = len(head)
    for i, (s, data) in enumerate(images):
        struct.pack_into("<BBBBHHII", head, 6 + 16 * i, s, s, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    (OUT / "favicon.ico").write_bytes(bytes(head) + b"".join(d for _, d in images))
    for s in (16, 32, 48):
        (OUT / f"favicon-{s}.png").unlink()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logo.svg").write_text(svg(512, 512, mark(), "ptmweight"))
    (OUT / "favicon.svg").write_text(svg(64, 64, favicon(), "ptmweight"))
    (OUT / "social-preview.svg").write_text(svg(1280, 640, social(), "ptmweight"))
    rasters()
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
