"""Basin-hopping search from current best, neighbor-n, lattice, and symmetric seeds.

Usage:
  python hop.py 20 --walkers 24 --steps 40
  python hop.py 6-20 --walkers 12 --steps 35 --rounds 2
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np


def _load(n):
    path = f"results/{n}.json"
    if os.path.exists(path):
        d = json.load(open(path))
        return float(d["s"]), np.array(d["z"], dtype=float)
    return 0.0, None


def _build_tasks(n, walkers, steps, base_seed):
    from hexpack.hop import perturb, seed_from_minus_one, seed_from_plus_one, lattice_seed, symmetric_seed
    from hexpack.core import random_init

    _, z_cur = _load(n)
    _, z_prev = _load(n - 1) if n > 1 else (0.0, None)
    _, z_next = _load(n + 1)

    rng = np.random.default_rng(base_seed)
    tasks = []
    for w in range(walkers):
        seed = base_seed + w
        # Allocate a diverse mix of starting seeds across walkers
        r = w % 12
        if z_cur is not None and r in (0, 1, 2, 3, 4):
            if w == 0:
                z0, soft = z_cur.copy(), False
            else:
                z0, soft = perturb(z_cur, n, rng)
            tag = "best"
        elif z_prev is not None and r in (5, 6):
            z0, soft = seed_from_minus_one(z_prev, rng), True
            tag = "n-1"
        elif z_next is not None and r in (7, 8):
            drop_idx = int(rng.integers(0, n + 1))
            z0, soft = seed_from_plus_one(z_next, drop_idx), False
            tag = "n+1"
        elif r in (9, 10):
            z0, soft = lattice_seed(n, rng), True
            tag = "lattice"
        elif r == 11:
            z0, soft = symmetric_seed(n, rng), True
            tag = "sym"
        else:
            if z_cur is not None:
                z0, soft = perturb(z_cur, n, rng)
                tag = "best"
            else:
                z0, soft = random_init(n, rng), True
                tag = "rand"
        tasks.append((n, z0.tolist(), seed, steps, soft, tag))
    return tasks


def _worker(args):
    n, z0, seed, steps, soft, tag = args
    from hexpack.hop import hop_chain
    s, z, info = hop_chain(n, np.array(z0, dtype=float), seed, steps=steps, soft_init=soft)
    info["tag"] = tag
    return s, z.tolist(), info


def parse_ns(spec):
    ns = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            ns.extend(range(int(a), int(b) + 1))
        else:
            ns.append(int(part))
    return ns


def run_for_n(n, walkers, steps, procs, base_seed):
    from hexpack.core import metrics
    from hexpack.plot import draw

    t0 = time.time()
    old_s, _ = _load(n)
    tasks = _build_tasks(n, walkers, steps, base_seed)
    with Pool(min(procs, len(tasks))) as pool:
        res = pool.map(_worker, tasks, chunksize=1)
    res.sort(key=lambda r: -r[0])
    best_s, best_z, best_info = res[0]
    m = metrics(n, max(best_s, old_s))
    improved = best_s > old_s + 1e-11
    flag = f"IMPROVED (+{best_s - old_s:.6f})" if improved else "kept"
    top5 = [round(r[0], 6) for r in res[:5]]
    print(
        f"n={n:2d} s={best_s:.8f} (old={old_s:.8f}) 1/s={m['hex_side']:.6f} "
        f"ratio={m['ratio']:.2%} [{flag} via {best_info['tag']}] top5={top5} {time.time()-t0:.1f}s",
        flush=True,
    )
    if improved:
        os.makedirs("results", exist_ok=True)
        json.dump(
            dict(n=n, s=best_s, seed=best_info["seed"], method=f"hop:{best_info['tag']}", z=best_z),
            open(f"results/{n}.json", "w"),
        )
        draw(np.array(best_z, dtype=float), n, f"results/{n}.png", s=best_s)
    return improved


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ns", help="Single n, comma list, or range e.g. 6-20")
    p.add_argument("--walkers", type=int, default=12)
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--seed", type=int, default=20000)
    p.add_argument("--procs", type=int, default=os.cpu_count())
    args = p.parse_args()

    ns = parse_ns(args.ns)
    for r in range(args.rounds):
        if args.rounds > 1:
            print(f"=== Round {r + 1}/{args.rounds} ===", flush=True)
        # Alternate upward and downward passes across rounds so n-1 and n+1 transfers propagate!
        order = ns if r % 2 == 0 else list(reversed(ns))
        for n in order:
            run_for_n(n, args.walkers, args.steps, args.procs, args.seed + r * 10000 + n * 100)
