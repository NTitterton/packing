"""Regenerate README.md results table (and optionally redraw all PNGs) from results/*.json."""
import argparse, glob, json
import numpy as np
from hexpack.core import metrics
from hexpack.plot import draw

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--redraw", action="store_true", help="Regenerate all results/*.png from results/*.json")
    args = p.parse_args()

    rows = sorted((json.load(open(f)) for f in glob.glob("results/*.json")), key=lambda r: r["n"])
    if args.redraw:
        for r in rows:
            draw(np.array(r["z"]), r["n"], f"results/{r['n']}.png", s=r["s"])

    lines = [
        "| n | square side s | hex side (1/s) | hex area | packing ratio (n/area) | picture |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in rows:
        m = metrics(r["n"], r["s"])
        lines.append(
            f"| {r['n']} | {m['s']:.8f} | {m['hex_side']:.6f} | {m['hex_area']:.6f} | {m['ratio']:.4%} | ![{r['n']}](results/{r['n']}.png) |"
        )
    head = open("README.head.md").read()
    open("README.md", "w").write(head + "\n## Best results found\n\n" + "\n".join(lines) + "\n")
