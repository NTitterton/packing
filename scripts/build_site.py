"""Build the static site in dist/ from web/ and results/*.json."""
import glob, json, os, shutil
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hexpack.core import metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist")
WEB = os.path.join(ROOT, "web")
RESULTS = os.path.join(ROOT, "results", "sq-in-hex")
CUBE_RESULTS = os.path.join(ROOT, "results", "cu-in-sphere")


def build():
    os.makedirs(DIST, exist_ok=True)
    os.makedirs(os.path.join(DIST, "data"), exist_ok=True)
    os.makedirs(os.path.join(DIST, "results"), exist_ok=True)
    os.makedirs(os.path.join(DIST, "video"), exist_ok=True)

    # Copy static web assets
    for name in ("index.html", "n45.html", "cubes.html", "styles.css", "app.js", "playground.js", "playground-ui.js", "n45.js", "cubes.js"):
        shutil.copy2(os.path.join(WEB, name), os.path.join(DIST, name))

    # Copy extra precomputed data assets (e.g. n45_landscape.json)
    n45_data = os.path.join(WEB, "data", "n45_landscape.json")
    if os.path.exists(n45_data):
        shutil.copy2(n45_data, os.path.join(DIST, "data", "n45_landscape.json"))

    # Copy self-hosted vendor libraries (KaTeX CSS, JS, fonts)
    vendor_src = os.path.join(WEB, "vendor")
    vendor_dst = os.path.join(DIST, "vendor")
    if os.path.exists(vendor_src):
        if os.path.exists(vendor_dst):
            shutil.rmtree(vendor_dst)
        shutil.copytree(vendor_src, vendor_dst)

    # Copy video + poster if present
    for vname in ("hexpack_n27.mp4", "poster.png"):
        src = os.path.join(WEB, "video", vname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(DIST, "video", vname))

    friedman_path = os.path.join(WEB, "friedman_sota.json")
    friedman = json.load(open(friedman_path)) if os.path.exists(friedman_path) else {}

    files = sorted(glob.glob(os.path.join(RESULTS, "*.json")), key=lambda p: int(os.path.basename(p).split(".")[0]))
    packings = []
    for f in files:
        d = json.load(open(f))
        n = int(d["n"])
        s = float(d["s"])
        z = [round(float(v), 7) for v in d["z"]]
        z[-1] = round(s, 9)
        m = metrics(n, s)
        fr = friedman.get(str(n))
        packings.append(
            dict(
                n=n,
                s=round(s, 9),
                hex_side=round(m["hex_side"], 7),
                hex_area=round(m["hex_area"], 6),
                ratio=round(m["ratio"], 6),
                method=d.get("method", "random_lbfgs"),
                friedman=fr["val"] if fr else None,
                friedman_label=fr["label"] if fr else None,
                z=z,
            )
        )
        # Copy PNG and JSON into dist/results/
        png_src = os.path.join(RESULTS, f"{n}.png")
        if os.path.exists(png_src):
            shutil.copy2(png_src, os.path.join(DIST, "results", f"{n}.png"))
        shutil.copy2(f, os.path.join(DIST, "results", f"{n}.json"))

    out_json = os.path.join(DIST, "data", "packings.json")
    json.dump(dict(count=len(packings), packings=packings), open(out_json, "w"), separators=(",", ":"))
    print(f"Built dist/ with {len(packings)} packings ({os.path.getsize(out_json)/1024:.1f} KB JSON)")

    # Build 3D Cubes-in-a-Sphere JSON bundle and copy GIFs if present
    cube_files = sorted(glob.glob(os.path.join(CUBE_RESULTS, "*.json")), key=lambda p: int(os.path.basename(p).split(".")[0]))
    cube_dist_dir = os.path.join(DIST, "results", "cu-in-sphere")
    os.makedirs(cube_dist_dir, exist_ok=True)
    cubes = []
    for f in cube_files:
        d = json.load(open(f))
        n = int(d["n"])
        s = float(d["s"])
        z = [round(float(v), 7) for v in d["z"]]
        z[-1] = round(s, 9)
        gif_src = os.path.join(CUBE_RESULTS, f"{n}.gif")
        if os.path.exists(gif_src):
            shutil.copy2(gif_src, os.path.join(cube_dist_dir, f"{n}.gif"))
        shutil.copy2(f, os.path.join(cube_dist_dir, f"{n}.json"))
        cubes.append(
            dict(
                n=n,
                s=round(s, 9),
                radius=round(float(d["radius"]), 7),
                diameter=round(float(d["diameter"]), 7),
                volume=round(float(d["volume"]), 6),
                ratio=round(float(d["ratio"]), 6),
                violation=float(d.get("violation", 0.0)),
                method=d.get("method", "cube3d"),
                note=d.get("note"),
                z=z,
            )
        )
    out_cubes = os.path.join(DIST, "data", "cubes.json")
    json.dump(dict(count=len(cubes), packings=cubes), open(out_cubes, "w"), separators=(",", ":"))
    print(f"Built dist/data/cubes.json with {len(cubes)} 3D packings ({os.path.getsize(out_cubes)/1024:.1f} KB JSON)")


if __name__ == "__main__":
    build()
