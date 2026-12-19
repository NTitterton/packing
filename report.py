"""Regenerate README.md results tables (both 3D Cubes-in-a-Sphere and 2D Squares-in-a-Hexagon)
and optionally redraw PNGs / GIFs from results/sq-in-hex/*.json and results/cu-in-sphere/*.json.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import numpy as np
from hexpack.core import metrics
from hexpack.plot import draw

SQ_DIR = "results/sq-in-hex"
CU_DIR = "results/cu-in-sphere"
PE_DIR = "results/pent-in-circle"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--redraw", action="store_true", help="Regenerate PNGs and 3D GIFs from results JSONs")
    args = p.parse_args()

    sq_rows = sorted((json.load(open(f)) for f in glob.glob(f"{SQ_DIR}/*.json")), key=lambda r: r["n"])
    cu_rows = sorted((json.load(open(f)) for f in glob.glob(f"{CU_DIR}/*.json")), key=lambda r: r["n"])
    pe_rows = sorted((json.load(open(f)) for f in glob.glob(f"{PE_DIR}/*.json")), key=lambda r: r["n"])
    fr_pent = json.load(open("web/friedman_pentagons.json")) if os.path.exists("web/friedman_pentagons.json") else {}

    if args.redraw:
        for r in sq_rows:
            draw(np.array(r["z"]), r["n"], f"{SQ_DIR}/{r['n']}.png", s=r["s"])
        if cu_rows and os.path.exists("cu-in-sphere/render_gifs.py"):
            subprocess.check_call([sys.executable, "cu-in-sphere/render_gifs.py", "--force"])

    sections = [open("README.head.md").read().rstrip()]

    if pe_rows:
        pe_lines = [
            "## 2D Regular Pentagons in a Circle (`results/pent-in-circle/`)",
            "",
            "Interactive 2D explorer: **[packing.nicktitterton.com/pentagons.html](https://packing.nicktitterton.com/pentagons.html)**",
            "",
            "| n | pentagon side a | circle radius (1/a) | Friedman SOTA | area density | method | picture |",
            "|---:|---:|---:|---:|---:|---|:---:|",
        ]
        for r in pe_rows:
            n = r["n"]
            png_path = f"{PE_DIR}/{n}.png"
            pic = f"![n={n} pentagons in circle]({png_path})" if os.path.exists(png_path) else "—"
            fr = fr_pent.get(str(n), {}).get("label", "—")
            meth = r.get("method", "pent2d")
            pe_lines.append(
                f"| {n} | {r['a']:.8f} | {r['radius']:.6f} | {fr} | {r['ratio']:.2%} | `{meth}` | {pic} |"
            )
        sections.append("\n".join(pe_lines))

    if cu_rows:
        cu_lines = [
            "## 3D Cubes in a Sphere (`results/cu-in-sphere/`)",
            "",
            "Interactive 3D WebGL viewer: **[packing.nicktitterton.com/cubes.html](https://packing.nicktitterton.com/cubes.html)**",
            "",
            "> **Notable exact crystals & manual intervention:**",
            "> - **`n = 8` (`R = √761/16 ≈ 1.724139`):** Two interlocking axis-aligned 4-cube C-brackets beat the $2\\times 2\\times 2$ cube ($\\sqrt{3} \\approx 1.732051$).",
            "> - **`n = 13` (`R = √14/2 ≈ 1.870829`, `47.40%`):** Exact pyritohedral ($T_h$) shell — 1 central cube + 12 outer cubes at cyclic permutations of $(0, \\pm\\tfrac{1}{2}, \\pm 1)$.",
            "> - **`n = 20` (`R = √19/2 ≈ 2.179449`, `manual_aligned_exact`):** *Manual intervention* — Spark's GPU PT found a `14 + 6` solution (`R = 2.179692`) whose bottom 6-cube cap sat in a flat rotational valley around the $y$-axis; manually rotating that cap to align with the other 14 cubes collapses it to the exact all-aligned cuboctahedral crystal (replacing the 3-cube central $\\mathbb{Z}^3$ pillar with a shifted 4-cube pillar).",
            "",
            "| n | cube side s | sphere radius (1/s) | sphere volume | volume density | method | animation |",
            "|---:|---:|---:|---:|---:|---|:---:|",
        ]
        for r in cu_rows:
            n = r["n"]
            gif_path = f"{CU_DIR}/{n}.gif"
            pic = f"![n={n} cubes in sphere]({gif_path})" if os.path.exists(gif_path) else "—"
            meth = r.get("method", "cube3d")
            cu_lines.append(
                f"| {n} | {r['s']:.8f} | {r['radius']:.6f} | {r['volume']:.4f} | {r['ratio']:.2%} | `{meth}` | {pic} |"
            )
        sections.append("\n".join(cu_lines))

    sq_lines = [
        "## 2D Squares in a Regular Hexagon (`results/sq-in-hex/`)",
        "",
        "| n | square side s | hex side (1/s) | hex area | packing ratio (n/area) | picture |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in sq_rows:
        m = metrics(r["n"], r["s"])
        sq_lines.append(
            f"| {r['n']} | {m['s']:.8f} | {m['hex_side']:.6f} | {m['hex_area']:.6f} | {m['ratio']:.4%} | ![{r['n']}]({SQ_DIR}/{r['n']}.png) |"
        )
    sections.append("\n".join(sq_lines))

    open("README.md", "w").write("\n\n".join(sections) + "\n")
    print(f"Updated README.md ({len(pe_rows)} pentagon packings, {len(cu_rows)} 3D cube packings, {len(sq_rows)} 2D square packings)")
