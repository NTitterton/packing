"""Run Augmented Lagrangian polish on results/*.json (keeps improvements)."""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np


def _work(args):
    path, iters = args
    from hexpack.core import alm_polish, certify
    d = json.load(open(path))
    n = d["n"]
    old_s = float(d["s"])
    z0 = np.array(d["z"], dtype=float)
    z1 = alm_polish(z0, n, iters=iters, rho0=1e4, maxiter=2000)
    s1, v1 = certify(z1, n)
    if s1 > old_s + 1e-12:
        d["s"] = s1
        d["z"] = z1.tolist()
        m = d.get("method", "opt")
        d["method"] = m if m.endswith("+alm") else m + "+alm"
        json.dump(d, open(path, "w"))
    return n, old_s, s1, v1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=24)
    p.add_argument("--procs", type=int, default=min(10, os.cpu_count() or 4))
    args = p.parse_args()
    files = sorted(glob.glob("results/*.json"), key=lambda x: int(os.path.basename(x).split(".")[0]))
    with Pool(args.procs) as pool:
        res = pool.map(_work, [(f, args.iters) for f in files])
    for n, old_s, s1, v1 in res:
        diff = 1.0 / s1 - 1.0 / old_s
        mark = f" IMPROVED (1/s: {1/old_s:.6f} -> {1/s1:.6f}, {diff:+.6f})" if s1 > old_s + 1e-10 else ""
        print(f"n={n:2d} s={s1:.10f} 1/s={1/s1:.8f} v={v1:.1e}{mark}")
