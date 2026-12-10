"""Usage: python run.py N [--seeds 64] [--procs 8]  -> results/N.json, results/N.png (keeps best)."""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np

def work(a):
    n, seed = a
    from hexpack.core import solve
    s, z = solve(n, seed)
    return s, seed, z.tolist()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int); p.add_argument("--seeds", type=int, default=64)
    p.add_argument("--start", type=int, default=0); p.add_argument("--procs", type=int, default=os.cpu_count())
    a = p.parse_args()
    t0 = time.time()
    with Pool(a.procs) as pool:
        res = pool.map(work, [(a.n, s) for s in range(a.start, a.start + a.seeds)], chunksize=1)
    res.sort(key=lambda r: -r[0])
    best = res[0]
    f = f"results/{a.n}.json"
    old = json.load(open(f))["s"] if os.path.exists(f) else 0
    print(f"n={a.n} best s={best[0]:.10f} (seed {best[1]}) top5={[round(r[0],6) for r in res[:5]]} old={old:.10f} {time.time()-t0:.0f}s")
    if best[0] > old:
        json.dump(dict(n=a.n, s=best[0], seed=best[1], z=best[2]), open(f, "w"))
        from hexpack.plot import draw
        draw(np.array(best[2]), a.n, f"results/{a.n}.png", f"n={a.n}  s={best[0]:.6f}")
