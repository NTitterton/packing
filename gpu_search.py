"""Massive-parallel GPU population basin-hopping + exact float64 CPU polish.

Usage:
  python gpu_search.py 21-30 --batch 2048 --hop-batch 1024 --gens 10
  python gpu_search.py 8-30 --batch 2048 --hop-batch 1024 --gens 8 --rounds 2
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.15")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse, gc, json, time
import numpy as np


def _load(n):
    path = f"results/{n}.json"
    if os.path.exists(path):
        d = json.load(open(path))
        return float(d["s"]), np.array(d["z"], dtype=np.float64)
    return 0.0, None


def _select_diverse(s_arr, z_arr, k=64, max_per_bucket=3, bucket_width=1e-4):
    order = np.argsort(-s_arr)
    buckets = {}
    kept_s, kept_z = [], []
    for idx in order:
        sv = float(s_arr[idx])
        if not np.isfinite(sv) or sv <= 0.0:
            continue
        b = int(round(sv / bucket_width))
        cnt = buckets.get(b, 0)
        if cnt < max_per_bucket:
            buckets[b] = cnt + 1
            kept_s.append(sv)
            kept_z.append(z_arr[idx])
            if len(kept_s) >= k:
                break
    if not kept_s:
        return np.zeros(0), np.zeros((0, z_arr.shape[1]))
    return np.array(kept_s), np.stack(kept_z, axis=0)


def _initial_batch(n, batch_size, rng):
    from hexpack.core import random_init
    from hexpack.hop import (
        perturb, seed_from_minus_one, seed_from_plus_one,
        lattice_seed, multidomain_seed, vortex_seed, symmetric_seed,
    )

    _, z_cur = _load(n)
    _, z_prev = _load(n - 1) if n > 1 else (0.0, None)
    _, z_next = _load(n + 1)

    seeds = []
    if z_cur is not None:
        seeds.append(z_cur.copy())
        n_pert = batch_size // 5
        for _ in range(n_pert):
            zp, _ = perturb(z_cur, n, rng)
            seeds.append(zp)
    if z_prev is not None:
        for _ in range(batch_size // 8):
            seeds.append(seed_from_minus_one(z_prev, rng))
    if z_next is not None:
        for i in range(min(n + 1, batch_size // 10)):
            seeds.append(seed_from_plus_one(z_next, i % (n + 1)))
        for _ in range(max(0, batch_size // 10 - (n + 1))):
            seeds.append(seed_from_plus_one(z_next, int(rng.integers(0, n + 1))))

    rem = max(0, batch_size - len(seeds))
    n_vor = rem // 5
    n_lat = rem // 5
    n_md = rem // 5
    n_sym = rem // 5
    n_rnd = rem - n_vor - n_lat - n_md - n_sym
    for _ in range(n_vor):
        seeds.append(vortex_seed(n, rng))
    for _ in range(n_lat):
        seeds.append(lattice_seed(n, rng))
    for _ in range(n_md):
        seeds.append(multidomain_seed(n, rng))
    for _ in range(n_sym):
        seeds.append(symmetric_seed(n, rng))
    for _ in range(n_rnd):
        seeds.append(random_init(n, rng))
    return np.stack(seeds[:batch_size], axis=0)


def _hop_batch(n, elite_s, elite_z, batch_size, rng, allow_crossover=True):
    from hexpack.core import random_init
    from hexpack.hop import (
        perturb, crossover, seed_from_minus_one, seed_from_plus_one,
        lattice_seed, multidomain_seed, vortex_seed, symmetric_seed,
    )

    _, z_prev = _load(n - 1) if n > 1 else (0.0, None)
    _, z_next = _load(n + 1)

    k = len(elite_s)
    # Bias sampling toward top elites while still exploring deeper elites
    ranks = np.arange(k, dtype=np.float64)
    probs = np.exp(-ranks / max(k / 3.0, 2.0))
    probs /= probs.sum()

    n_fresh = max(batch_size // 10, 16)
    n_xover = (batch_size // 6) if (allow_crossover and k >= 2) else 0
    n_child = batch_size - n_fresh - n_xover
    seeds = []
    for _ in range(n_child):
        parent_idx = int(rng.choice(k, p=probs))
        zp, _ = perturb(elite_z[parent_idx], n, rng)
        seeds.append(zp)

    for _ in range(n_xover):
        ia, ib = rng.choice(k, size=2, replace=False, p=probs)
        seeds.append(crossover(elite_z[ia], elite_z[ib], n, rng))

    for i in range(n_fresh):
        r = i % 7
        if r == 0 and z_prev is not None:
            seeds.append(seed_from_minus_one(z_prev, rng))
        elif r == 1 and z_next is not None:
            seeds.append(seed_from_plus_one(z_next, int(rng.integers(0, n + 1))))
        elif r == 2:
            seeds.append(vortex_seed(n, rng))
        elif r == 3:
            seeds.append(lattice_seed(n, rng))
        elif r == 4:
            seeds.append(multidomain_seed(n, rng))
        elif r == 5:
            seeds.append(symmetric_seed(n, rng))
        else:
            seeds.append(random_init(n, rng))

    return np.stack(seeds[:batch_size], axis=0)


def parse_ns(spec):
    ns = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            ns.extend(range(int(a), int(b) + 1))
        else:
            ns.append(int(part))
    return ns


def search_n(
    n,
    batch_size,
    hop_batch_size,
    gens,
    polish_k,
    procs,
    seed,
    sym_batch=1024,
    compact_sym=False,
    ultra_sym=False,
    cpu_top=4,
    use_homotopy=False,
    use_f64=False,
):
    from hexpack.gpu import (
        batch_optimize, homotopy_optimize, gpu_alm_batch, alm_polish_cpu_batch,
        _kernel_cache, _homotopy_cache, _gpu_alm_cache, _cpu_polish_cache, _cpu_alm_cache,
    )
    from hexpack.sym import sym_search_n, _sym_kernel_cache
    from hexpack.core import metrics, random_init
    from hexpack.plot import draw

    t0 = time.time()
    rng = np.random.default_rng(seed)
    old_s, old_z = _load(n)

    s_pool, z_pool = [], []
    if old_z is not None:
        s_pool.append(np.array([old_s]))
        z_pool.append(old_z[None, :])

    # Phase 0: exact symmetry-constrained GPU search (C6, C3, C2, D1v, D1h, D2)
    if sym_batch > 0:
        t_sym0 = time.time()
        s_sym, z_sym, tags = sym_search_n(
            n, batch_per_spec=sym_batch, top_k_per_spec=12, seed=seed + 777,
            compact=compact_sym, ultra=ultra_sym,
        )
        if len(s_sym):
            best_idx = int(np.argmax(s_sym))
            print(
                f"  [n={n}] sym done in {time.time()-t_sym0:.1f}s ({len(s_sym)} elites), "
                f"best_sym={s_sym[best_idx]:.6f} (1/s={1/s_sym[best_idx]:.6f} via {tags[best_idx]})",
                flush=True,
            )
            s_pool.append(s_sym)
            z_pool.append(z_sym)

    # Optional circle-to-square homotopy wave
    if use_homotopy:
        t_h0 = time.time()
        z_hom0 = np.stack([random_init(n, rng) for _ in range(batch_size)], axis=0)
        s_hom, _, z_hom = homotopy_optimize(z_hom0, n, refine_top_k=128, refine_mus=(1e5, 1e6))
        if len(s_hom):
            bh = float(np.max(s_hom))
            print(f"  [n={n}] circle->sq homotopy done in {time.time()-t_h0:.1f}s, best_hom={bh:.6f} (1/s={1/bh:.6f})", flush=True)
            s_pool.append(s_hom)
            z_pool.append(z_hom)

    # Wave 0: global unconstrained exploration (random + lattice + multidomain + n+-1 + perturbed best)
    z0 = _initial_batch(n, batch_size, rng)
    s_w0, _, z_w0 = batch_optimize(
        z0,
        n,
        adam_schedule=((10.0, 2e-2), (60.0, 8e-3)),
        lbfgs_mus=(150.0, 1.5e3, 1.5e4),
        adam_steps=200,
        lbfgs_steps=200,
        memory_size=12,
        refine_top_k=128,
        refine_mus=(1e5, 1e6),
        use_f64=use_f64,
    )
    s_pool.append(s_w0)
    z_pool.append(z_w0)

    elite_s, elite_z = _select_diverse(np.concatenate(s_pool), np.vstack(z_pool), k=80, max_per_bucket=2)
    t_wave0 = time.time() - t0
    best_gpu = float(elite_s[0]) if len(elite_s) else 0.0
    print(f"  [n={n}] wave0 done in {t_wave0:.1f}s, top5_gpu={[round(float(x),6) for x in elite_s[:5]]}", flush=True)

    # Generations 1..gens: GPU population basin-hopping (split gentle vs bold+crossover halves)
    for g in range(gens):
        half = hop_batch_size // 2
        zb_gentle = _hop_batch(n, elite_s, elite_z, half, rng, allow_crossover=False)
        sg1, _, zg1 = batch_optimize(
            zb_gentle,
            n,
            adam_schedule=(),
            lbfgs_mus=(80.0, 800.0, 1e4),
            adam_steps=200,
            lbfgs_steps=200,
            memory_size=12,
            refine_top_k=96,
            refine_mus=(1e5, 1e6),
            use_f64=use_f64,
        )
        zb_bold = _hop_batch(n, elite_s, elite_z, hop_batch_size - half, rng, allow_crossover=True)
        sg2, _, zg2 = batch_optimize(
            zb_bold,
            n,
            adam_schedule=((20.0, 1.2e-2),),
            lbfgs_mus=(150.0, 1.5e3, 1.5e4),
            adam_steps=200,
            lbfgs_steps=200,
            memory_size=12,
            refine_top_k=96,
            refine_mus=(1e5, 1e6),
            use_f64=use_f64,
        )
        elite_s, elite_z = _select_diverse(
            np.concatenate([elite_s, sg1, sg2]),
            np.vstack([elite_z, zg1, zg2]),
            k=80,
            max_per_bucket=2,
        )
        if len(elite_s) and float(elite_s[0]) > best_gpu + 1e-6:
            best_gpu = float(elite_s[0])

    t_gpu = time.time() - t0
    print(f"  [n={n}] gpu gens done in {t_gpu:.1f}s, top5_gpu={[round(float(x),6) for x in elite_s[:5]]}", flush=True)

    # Stage 1 polish: GPU-batched float64 Augmented Lagrangian on top elites
    cand_z = elite_z[: min(max(polish_k, 16), len(elite_z))]
    gpu_pol = gpu_alm_batch(cand_z, n, outer_iters=10, inner_steps=140, rho0=1e4)
    # Stage 2 polish: exact SciPy CPU ALM on top winners for 10-12 digit certification
    top_k_cpu = min(cpu_top, len(gpu_pol))
    if top_k_cpu > 0:
        polished = alm_polish_cpu_batch(
            [r[2] for r in gpu_pol[:top_k_cpu]], n, iters=14, rho0=5e4, maxiter=1200, max_workers=top_k_cpu
        )
        if gpu_pol[0][0] > polished[0][0]:
            polished.insert(0, gpu_pol[0])
    else:
        polished = gpu_pol
    best_s, best_v, best_z = polished[0]

    improved = best_s > old_s + 1e-11
    m = metrics(n, max(best_s, old_s))
    flag = f"IMPROVED (+{best_s - old_s:.6f})" if improved else "kept"
    top5 = [round(r[0], 6) for r in gpu_pol[:5]]
    print(
        f"n={n:2d} s={best_s:.8f} (old={old_s:.8f}) 1/s={m['hex_side']:.6f} "
        f"ratio={m['ratio']:.2%} viol={best_v:.1e} [{flag}] top5={top5} "
        f"(wave0={t_wave0:.1f}s gpu={t_gpu:.1f}s tot={time.time()-t0:.1f}s)",
        flush=True,
    )

    if improved:
        os.makedirs("results", exist_ok=True)
        json.dump(
            dict(n=n, s=best_s, seed=seed, method="gpu_sym_alm", z=best_z),
            open(f"results/{n}.json", "w"),
        )
        draw(np.array(best_z, dtype=np.float64), n, f"results/{n}.png", s=best_s)

    # Free per-n XLA caches to keep memory footprint low across sweeps
    _sym_kernel_cache.clear()
    _homotopy_cache.clear()
    _gpu_alm_cache.clear()
    _kernel_cache.clear()
    _cpu_polish_cache.clear()
    _cpu_alm_cache.clear()
    gc.collect()
    return improved


if __name__ == "__main__":
    import jax
    print("JAX devices:", jax.devices(), flush=True)

    p = argparse.ArgumentParser()
    p.add_argument("ns", help="Single n, comma list, or range e.g. 21-30")
    p.add_argument("--batch", type=int, default=2048, help="Wave-0 GPU batch size")
    p.add_argument("--hop-batch", type=int, default=1024, help="Per-generation GPU hop batch size")
    p.add_argument("--gens", type=int, default=10, help="Number of GPU basin-hopping generations")
    p.add_argument("--polish", type=int, default=20, help="Top diverse elites to polish in float64 on CPU")
    p.add_argument("--rounds", type=int, default=1, help="Number of upward/downward sweeps")
    p.add_argument("--sym-batch", type=int, default=1024, help="Batch size per symmetry group (0 to skip)")
    p.add_argument("--compact-sym", action="store_true", help="Use lean 6-7 highest-yield symmetry groups")
    p.add_argument("--ultra-sym", action="store_true", help="Use 4-5 highest-yield symmetry groups for large n")
    p.add_argument("--cpu-top", type=int, default=4, help="Top GPU-ALM winners to polish further on CPU")
    p.add_argument("--homotopy", action="store_true", help="Include circle-to-square homotopy wave")
    p.add_argument("--procs", type=int, default=min(16, os.cpu_count() or 8))
    p.add_argument("--seed", type=int, default=50000)
    p.add_argument("--f64", action="store_true", help="Run GPU stages in float64 instead of float32")
    args = p.parse_args()

    ns = parse_ns(args.ns)
    for r in range(args.rounds):
        if args.rounds > 1:
            print(f"=== GPU Round {r + 1}/{args.rounds} ===", flush=True)
        order = ns if r % 2 == 0 else list(reversed(ns))
        for n in order:
            search_n(
                n,
                batch_size=args.batch,
                hop_batch_size=args.hop_batch,
                gens=args.gens,
                polish_k=args.polish,
                procs=args.procs,
                seed=args.seed + r * 100000 + n * 1000,
                sym_batch=args.sym_batch,
                compact_sym=args.compact_sym,
                ultra_sym=args.ultra_sym,
                cpu_top=args.cpu_top,
                use_homotopy=args.homotopy,
                use_f64=args.f64,
            )
