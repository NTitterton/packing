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


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--redraw", action="store_true", help="Regenerate PNGs and 3D GIFs from results JSONs")
    args = p.parse_args()

    sq_rows = sorted((json.load(open(f)) for f in glob.glob(f"{SQ_DIR}/*.json")), key=lambda r: r["n"])
    cu_rows = sorted((json.load(open(f)) for f in glob.glob(f"{CU_DIR}/*.json")), key=lambda r: r["n"])

    if args.redraw:
        for r in sq_rows:
            draw(np.array(r["z"]), r["n"], f"{SQ_DIR}/{r['n']}.png", s=r["s"])
        if cu_rows and os.path.exists("cu-in-sphere/render_gifs.py"):
            subprocess.check_call([sys.executable, "cu-in-sphere/render_gifs.py", "--force"])

    sections = [open("README.head.md").read().rstrip()]

    if cu_rows:
        cu_lines = [
            "## 3D Cubes in a Sphere (`results/cu-in-sphere/`)",
            "",
            "Interactive 3D viewer: **[packing.nicktitterton.com/cubes.html](https://packing.nicktitterton.com/cubes.html)**",
            "",
            "| n | cube side s | sphere radius (1/s) | sphere volume | volume density | animation |",
            "|---:|---:|---:|---:|---:|:---:|",
        ]
        for r in cu_rows:
            n = r["n"]
            gif_path = f"{CU_DIR}/{n}.gif"
            pic = f"![n={n} cubes in sphere]({gif_path})" if os.path.exists(gif_path) else "—"
            cu_lines.append(
                f"| {n} | {r['s']:.8f} | {r['radius']:.6f} | {r['volume']:.4f} | {r['ratio']:.2%} | {pic} |"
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
    print(f"Updated README.md ({len(cu_rows)} 3D cube packings, {len(sq_rows)} 2D square packings)")
