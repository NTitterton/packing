"""Long multi-stage SOTA hunter combining Slow Tetratic Crystallization, Constructive Blueprints,
Symmetry Screening, Dual Fixed-s GPU Parallel Tempering (Warm+Cold & Pure Cold), and Surgical Polish.

Designed for extended GPU runs across multiple target n values (e.g. 33, 31, 40, 50),
automatically clearing XLA caches between targets to keep unified memory lean.

Usage:
  python sweep_sota_4.py 33,31,40,50 --chains 2048 --warm-rounds 60 --cold-rounds 40
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.24")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import gc
import json
import time
import numpy as np

APO = float(np.sqrt(3) / 2)
HEX_AREA_UNIT = float(1.5 * np.sqrt(3))
_ANG = np.radians(30 + 60 * np.arange(6))
_NORMALS_NP = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)
_WALL_ANGLES = np.radians([0.0, 30.0, 60.0])


def _load(n):
    path = f"results/{n}.json"
    if os.path.exists(path):
        d = json.load(open(path))
        return float(d["s"]), np.array(d["z"], dtype=np.float64)
    return 0.0, None


def _load_sota(n):
    for p in ("web/friedman_sota.json", "friedman_sota.json"):
        if os.path.exists(p):
            d = json.load(open(p))
            if str(n) in d:
                return float(d[str(n)]["val"])
    return None


def _clamp_pts(pts, margin=0.96):
    pts = np.array(pts, dtype=float, copy=True)
    lim = APO * margin
    for _ in range(3):
        proj = pts @ _NORMALS_NP.T
        over = np.maximum(proj - lim, 0.0)
        if np.max(over) <= 0.0:
            break
        k = np.argmax(proj, axis=1)
        pts -= over[np.arange(len(pts)), k, None] * _NORMALS_NP[k]
    return pts


def run_pt_block(
    n,
    q_init,
    s_target,
    sota_invs,
    cur_saved_s,
    rounds,
    seed,
    tag,
    polish_every=12,
):
    """Run one Fixed-s Parallel Tempering block and return (updated_cur_saved_s, best_local_s, best_local_z)."""
    import jax
    import jax.numpy as jnp
    from hexpack.core import metrics
    from hexpack.gpu import _gpu_device, alm_polish_cpu_batch, gpu_alm_batch
    from hexpack.plot import draw
    from anneal_sota import _clamp_in_hex_batch, make_fixed_s_kernels, propose_energy_moves
    from crystallize_sota import blueprint_2domain_seam, blueprint_offcenter_y_seam, blueprint_tilted_lattice_walls

    dev = _gpu_device()
    rng = np.random.default_rng(seed)
    C = q_init.shape[0]
    t0 = time.time()

    melt_k, quench_k = make_fixed_s_kernels(n, melt_steps=130, quench_steps=200, memory_size=12, dtype=jnp.float32)

    temps_E = np.geomspace(1e-8, 3.5e-4, C).astype(np.float64)
    temps_norm = np.linspace(0.0, 1.0, C)
    noise_ladder = np.geomspace(0.0006, 0.030, C).astype(np.float32)

    q0 = q_init.copy()
    q0[:, :n], q0[:, n:2 * n] = _clamp_in_hex_batch(q0[:, :n], q0[:, n:2 * n])

    s_j = jax.device_put(jnp.float32(s_target), dev)
    ns_j = jax.device_put(jnp.asarray(noise_ladder, dtype=jnp.float32), dev)
    lr_j = jax.device_put(jnp.float32(0.014), dev)
    key = jax.random.PRNGKey(seed)

    q_j, e_j, mv_j, sq_j = quench_k(jax.device_put(jnp.asarray(q0, dtype=jnp.float32), dev), s_j)
    jax.block_until_ready(e_j)

    q_cur = np.asarray(q_j, dtype=np.float64)
    e_cur = np.asarray(e_j, dtype=np.float64)
    mv_cur = np.asarray(mv_j, dtype=np.float64)
    sq_cur = np.asarray(sq_j, dtype=np.float64)
    print(f"    [{tag} init] C={C} locked 1/s={1/s_target:.5f} | min_E={np.min(e_cur):.3e} min_viol={np.min(mv_cur):.3e}", flush=True)

    arch_e, arch_q = [], []
    best_gpu_s = 0.0
    best_local_s, best_local_z = 0.0, None

    def unlock(top_qs, lbl):
        nonlocal cur_saved_s, best_gpu_s, best_local_s, best_local_z, s_target, s_j
        zs = np.hstack([top_qs, np.full((len(top_qs), 1), s_target, dtype=np.float64)])
        pol = gpu_alm_batch(zs, n, outer_iters=14, inner_steps=180, rho0=2e4)
        bs, bv, bz = pol[0]
        m = metrics(n, bs)
        gap = (m["hex_side"] - sota_invs) / sota_invs * 100.0 if sota_invs else 0.0
        print(
            f"    [{tag} unlock {lbl}] top4 1/s={[round(1/r[0], 6) for r in pol[:4]]} "
            f"| best={m['hex_side']:.6f} ({gap:+.4f}% vs SOTA)",
            flush=True,
        )
        run_cpu = (bs > best_gpu_s + 2e-6) or (bs > cur_saved_s + 1e-11) or (lbl == "final")
        if bs > best_gpu_s:
            best_gpu_s = float(bs)
        if run_cpu:
            k_cpu = 10 if lbl == "final" else 4
            uniq, seen_b = [], set()
            for r in pol:
                bk = int(round(r[0] / 2e-6))
                if bk not in seen_b:
                    seen_b.add(bk)
                    uniq.append(r)
                if len(uniq) >= k_cpu:
                    break
            cpu_pol = alm_polish_cpu_batch(
                [r[2] for r in uniq], n, iters=22, rho0=5e4, maxiter=2200, max_workers=min(k_cpu, 8)
            )
            fin = sorted(cpu_pol + pol[:2], key=lambda r: -r[0])[0]
            bs, bv, bz = fin
            if bs > best_local_s:
                best_local_s, best_local_z = float(bs), np.array(bz, dtype=np.float64)
            if bs > cur_saved_s + 1e-11:
                cur_saved_s = float(bs)
                os.makedirs("results", exist_ok=True)
                json.dump(
                    dict(n=n, s=float(bs), seed=int(seed), method=f"sota4_{tag}", z=[float(v) for v in bz]),
                    open(f"results/{n}.json", "w"),
                )
                draw(np.array(bz, dtype=np.float64), n, f"results/{n}.png", s=float(bs))
                m2 = metrics(n, bs)
                g2 = (m2["hex_side"] - sota_invs) / sota_invs * 100.0 if sota_invs else 0.0
                banner = " *** NEW WORLD RECORD SOTA!! ***" if (sota_invs and m2["hex_side"] < sota_invs) else f" (IMPROVED {g2:+.4f}%)"
                print(
                    f"    >>> SAVED n={n} s={bs:.8f} 1/s={m2['hex_side']:.6f} ratio={m2['ratio']:.2%} viol={bv:.1e}{banner}",
                    flush=True,
                )
                if m2["hex_side"] < 1.0 / s_target:
                    new_t = m2["hex_side"] - 0.0012
                    s_target = 1.0 / new_t
                    s_j = jax.device_put(jnp.float32(s_target), dev)
                    print(f"    >>> RATCHETED locked target to 1/s={new_t:.6f}!", flush=True)

    best_e_seen = float(np.min(e_cur))
    for r in range(1, rounds + 1):
        tr0 = time.time()
        if r % 3 == 0:
            key, km = jax.random.split(key)
            q_m = melt_k(jax.device_put(jnp.asarray(q_cur, dtype=jnp.float32), dev), s_j, ns_j, lr_j, km)
            q_p, e_p, mv_p, sq_p = quench_k(q_m, s_j)
            mtag = "melt  "
        else:
            q_prop = propose_energy_moves(q_cur, sq_cur, n, s_target, temps_norm, rng)
            key, km = jax.random.split(key)
            hot_n = np.where(temps_norm > 0.45, noise_ladder * 0.45, 0.0).astype(np.float32)
            q_m = melt_k(
                jax.device_put(jnp.asarray(q_prop, dtype=jnp.float32), dev),
                s_j,
                jax.device_put(jnp.asarray(hot_n, dtype=jnp.float32), dev),
                jax.device_put(jnp.float32(0.008), dev),
                km,
            )
            q_p, e_p, mv_p, sq_p = quench_k(q_m, s_j)
            mtag = "energy"

        jax.block_until_ready(e_p)
        qp_np = np.asarray(q_p, dtype=np.float64)
        ep_np = np.asarray(e_p, dtype=np.float64)
        mvp_np = np.asarray(mv_p, dtype=np.float64)
        sqp_np = np.asarray(sq_p, dtype=np.float64)

        valid = np.isfinite(ep_np) & (ep_np >= 0.0)
        delta = ep_np - e_cur
        acc_p = np.where(delta <= 0.0, 1.0, np.exp(-np.clip(delta / temps_E, 0.0, 50.0)))
        acc = valid & (rng.random(C) < acc_p)
        q_cur[acc] = qp_np[acc]
        e_cur[acc] = ep_np[acc]
        mv_cur[acc] = mvp_np[acc]
        sq_cur[acc] = sqp_np[acc]

        for idx in np.argsort(e_cur)[:8]:
            arch_e.append(float(e_cur[idx]))
            arch_q.append(q_cur[idx].copy())

        swaps = 0
        for i in range(r % 2, C - 1, 2):
            j = i + 1
            lp = ((1.0 / temps_E[i]) - (1.0 / temps_E[j])) * (e_cur[i] - e_cur[j])
            if lp >= 0.0 or rng.random() < np.exp(max(lp, -50.0)):
                q_cur[i], q_cur[j] = q_cur[j].copy(), q_cur[i].copy()
                e_cur[i], e_cur[j] = e_cur[j], e_cur[i]
                mv_cur[i], mv_cur[j] = mv_cur[j], mv_cur[i]
                sq_cur[i], sq_cur[j] = sq_cur[j].copy(), sq_cur[i].copy()
                swaps += 1

        if r % 8 == 0:
            n_rst = max(C // 25, 16)
            for idx in np.argsort(-e_cur)[:n_rst]:
                fn = blueprint_offcenter_y_seam if rng.random() < 0.35 else (
                    blueprint_2domain_seam if rng.random() < 0.5 else blueprint_tilted_lattice_walls
                )
                q_cur[idx] = fn(n, rng)[:3 * n]
                e_cur[idx] = 1.0

        cmin_e = float(np.min(e_cur))
        cmin_mv = float(np.min(mv_cur))
        got_drop = cmin_e < best_e_seen * 0.90
        if cmin_e < best_e_seen:
            best_e_seen = cmin_e

        if r % 6 == 0 or got_drop or r == rounds:
            print(
                f"    [{tag} rd {r:2d}/{rounds} {mtag}] {time.time()-tr0:.1f}s (tot {time.time()-t0:.0f}s) | "
                f"min_E={cmin_e:.3e} min_viol={cmin_mv:.3e} | acc={acc.mean()*100:4.1f}% swaps={swaps}",
                flush=True,
            )

        if (r % polish_every == 0) or (got_drop and cmin_mv < 6e-4):
            picked, seen = [], set()
            for idx in np.argsort(e_cur):
                eb = int(round(e_cur[idx] / 2e-8))
                if eb not in seen:
                    seen.add(eb)
                    picked.append(q_cur[idx])
                if len(picked) >= 32:
                    break
            unlock(np.stack(picked, axis=0), f"rd{r}")

    # Final unlock across full archive
    all_e = np.concatenate([e_cur, np.array(arch_e)])
    all_q = np.vstack([q_cur, np.stack(arch_q, axis=0)])
    picked, seen = [], set()
    for idx in np.argsort(all_e):
        eb = int(round(all_e[idx] / 2e-8))
        if eb not in seen:
            seen.add(eb)
            picked.append(all_q[idx])
        if len(picked) >= 64:
            break
    unlock(np.stack(picked, axis=0), "final")
    return cur_saved_s, best_local_s, best_local_z


def surgical_polish_n(n, sota_invs, cur_saved_s, seed, batch_size=1024):
    """Generic surgical bottleneck transplant + local pocket polish on results/{n}.json."""
    from hexpack.core import metrics
    from hexpack.gpu import alm_polish_cpu_batch, batch_optimize, gpu_alm_batch
    from hexpack.hop import find_gaps, square_stress
    from hexpack.plot import draw

    t0 = time.time()
    old_s, z_base = _load(n)
    if z_base is None:
        return cur_saved_s
    z_base[3 * n] = old_s
    rng = np.random.default_rng(seed)

    st = square_stress(z_base, n, inflate=1.003)
    hot = np.argsort(-st)
    gaps = find_gaps(z_base, n, rng, num_samples=5000, top_k=14)

    cands = [z_base.copy()]
    # 1. Systematic bottleneck square -> empty pocket transplants
    for bi in range(min(22, n)):
        sq = int(hot[bi])
        for gi in range(min(12, len(gaps))):
            g = gaps[gi]
            z2 = z_base.copy()
            z2[sq] = g[0] + rng.normal(0.0, 0.03 * old_s)
            z2[n + sq] = g[1] + rng.normal(0.0, 0.03 * old_s)
            z2[2 * n + sq] = float(_WALL_ANGLES[(bi + gi) % 3]) + rng.normal(0.0, 0.05)
            d2 = (z2[:n] - z_base[sq]) ** 2 + (z2[n:2 * n] - z_base[n + sq]) ** 2
            nb = np.argsort(d2)[1:min(6, n)]
            z2[nb] += rng.normal(0.0, 0.06 * old_s, size=len(nb))
            z2[n + nb] += rng.normal(0.0, 0.06 * old_s, size=len(nb))
            pts = _clamp_pts(np.stack([z2[:n], z2[n:2 * n]], axis=1))
            z2[:n], z2[n:2 * n] = pts[:, 0], pts[:, 1]
            z2[2 * n:3 * n] = np.mod(z2[2 * n:3 * n], np.pi / 2.0)
            z2[3 * n] = old_s * rng.uniform(0.95, 0.99)
            cands.append(z2)

    # 2. Bottleneck local pocket kicks, double transplants, wall-angle snaps
    while len(cands) < batch_size:
        z2 = z_base.copy()
        r = rng.random()
        if r < 0.35:
            anchor = int(hot[int(rng.integers(0, min(14, n)))])
            k_sub = int(rng.integers(3, min(10, n)))
            d2 = (z2[:n] - z2[anchor]) ** 2 + (z2[n:2 * n] - z2[n + anchor]) ** 2
            sub = np.argsort(d2)[:k_sub]
            z2[sub] += rng.normal(0.0, rng.uniform(0.04, 0.25) * old_s, size=k_sub)
            z2[n + sub] += rng.normal(0.0, rng.uniform(0.04, 0.25) * old_s, size=k_sub)
            z2[2 * n + sub] += rng.normal(0.0, rng.uniform(0.05, 0.40), size=k_sub)
            sh = rng.uniform(0.94, 0.99)
        elif r < 0.65:
            b2 = rng.choice(hot[:min(14, n)], size=2, replace=False)
            g2 = gaps[rng.choice(len(gaps), size=2, replace=False)]
            for idx_p, sq in enumerate(b2):
                z2[sq] = g2[idx_p, 0] + rng.normal(0.0, 0.05 * old_s)
                z2[n + sq] = g2[idx_p, 1] + rng.normal(0.0, 0.05 * old_s)
                z2[2 * n + sq] = float(rng.choice(_WALL_ANGLES)) + rng.normal(0.0, 0.08)
            sh = rng.uniform(0.92, 0.98)
        else:
            tm = np.mod(z2[2 * n:3 * n], np.pi / 2.0)
            for ta in _WALL_ANGLES:
                z2[2 * n:3 * n][np.abs(tm - ta) < np.radians(4.5)] = ta
            sp = rng.uniform(0.008, 0.05) * old_s
            z2[:n] += rng.normal(0.0, sp, size=n)
            z2[n:2 * n] += rng.normal(0.0, sp, size=n)
            z2[2 * n:3 * n] += rng.normal(0.0, rng.uniform(0.008, 0.06), size=n)
            sh = rng.uniform(0.985, 1.001)
        pts = _clamp_pts(np.stack([z2[:n], z2[n:2 * n]], axis=1))
        z2[:n], z2[n:2 * n] = pts[:, 0], pts[:, 1]
        z2[2 * n:3 * n] = np.mod(z2[2 * n:3 * n], np.pi / 2.0)
        z2[3 * n] = old_s * sh
        cands.append(z2)

    z0 = np.stack(cands[:batch_size], axis=0)
    s1, _, z1 = batch_optimize(
        z0, n, adam_schedule=(), lbfgs_mus=(80.0, 800.0, 8e3, 8e4),
        adam_steps=100, lbfgs_steps=220, memory_size=14,
        refine_top_k=128, refine_mus=(5e5, 5e6), use_f64=False,
    )
    picked, seen = [], set()
    for idx in np.argsort(-s1):
        sv = float(s1[idx])
        if not np.isfinite(sv) or sv <= 0.0:
            continue
        bk = int(round(sv / 2e-6))
        if bk not in seen:
            seen.add(bk)
            picked.append(z1[idx])
        if len(picked) >= 48:
            break

    gpu_pol = gpu_alm_batch(np.stack(picked, axis=0), n, outer_iters=16, inner_steps=200, rho0=2e4)
    uniq, seen2 = [], set()
    for r in gpu_pol:
        bk = int(round(r[0] / 1e-6))
        if bk not in seen2:
            seen2.add(bk)
            uniq.append(r)
        if len(uniq) >= 10:
            break
    cpu_pol = alm_polish_cpu_batch([r[2] for r in uniq], n, iters=24, rho0=5e4, maxiter=2400, max_workers=min(len(uniq), 8))
    best_s, best_v, best_z = sorted(cpu_pol + uniq[:2], key=lambda r: -r[0])[0]
    m = metrics(n, max(best_s, cur_saved_s))
    gap = (m["hex_side"] - sota_invs) / sota_invs * 100.0 if sota_invs else 0.0
    if best_s > cur_saved_s + 1e-11:
        cur_saved_s = float(best_s)
        json.dump(
            dict(n=n, s=float(best_s), seed=int(seed), method="sota4_surgical", z=[float(v) for v in best_z]),
            open(f"results/{n}.json", "w"),
        )
        draw(np.array(best_z, dtype=np.float64), n, f"results/{n}.png", s=float(best_s))
        banner = " *** NEW WORLD RECORD SOTA!! ***" if (sota_invs and m["hex_side"] < sota_invs) else f" (IMPROVED {gap:+.4f}%)"
        print(f"  [Phase 3 Surgical] {time.time()-t0:.1f}s >>> SAVED n={n} 1/s={m['hex_side']:.6f} ratio={m['ratio']:.2%} viol={best_v:.1e}{banner}", flush=True)
    else:
        print(f"  [Phase 3 Surgical] {time.time()-t0:.1f}s | kept 1/s={1/cur_saved_s:.6f} ({gap:+.4f}% vs SOTA)", flush=True)
    return cur_saved_s


def hunt_target_n(n, chains, warm_rounds, cold_rounds, cryst_batch, blue_batch, sym_batch, seed, ultra_sym=False):
    import jax
    import jax.numpy as jnp
    from hexpack.core import metrics
    from hexpack.gpu import (
        _cpu_alm_cache, _cpu_polish_cache, _gpu_alm_cache, _gpu_device, _homotopy_cache, _kernel_cache,
        batch_optimize, gpu_alm_batch,
    )
    from hexpack.sym import _sym_kernel_cache, sym_search_n
    from crystallize_sota import build_constructive_batch, make_tetratic_growth_kernels
    from hunt_sota import _ensure_imports, deep_sym_search, seed_drop_k, seed_insert_k, select_diverse_topologies

    _ensure_imports()
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = _gpu_device()

    old_s, old_z = _load(n)
    cur_saved_s = old_s
    sota = _load_sota(n)
    # Lock Fixed-s PT strictly below SOTA (or 0.8% tighter than current best for n > 50!)
    if sota:
        target_invs = sota - 0.0010
    elif old_s > 0.0:
        target_invs = (1.0 / old_s) * 0.992
    else:
        target_invs = np.sqrt(n / (HEX_AREA_UNIT * 0.90))
    s_target = 1.0 / target_invs

    print(
        f"\n======================================================================\n"
        f"SOTA HUNT n={n} | cur 1/s={1/old_s if old_s else 0:.6f} | Friedman SOTA={sota} "
        f"| locked target 1/s={target_invs:.5f}\n"
        f"======================================================================",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # PHASE 1: Cold Global Discovery (Slow Tetratic Crystal + Blueprints + Sym)
    # -----------------------------------------------------------------------
    tp1 = time.time()
    # 1a. Slow Tetratic Crystallization (scaled dynamically to s_target!)
    grow_k, quench_k = make_tetratic_growth_kernels(n, melt_steps=95, quench_steps=85, dtype=jnp.float32)
    q_liq = np.empty((cryst_batch, 3 * n), dtype=np.float64)
    for b in range(cryst_batch):
        pts = []
        while len(pts) < n:
            cnd = rng.uniform(-0.92, 0.92, size=(128, 2))
            ok = np.all(cnd @ _NORMALS_NP.T <= APO * 0.90, axis=1)
            pts.extend(cnd[ok].tolist())
        arr = np.array(pts[:n])
        q_liq[b, :n], q_liq[b, n:2 * n] = arr[:, 0], arr[:, 1]
        q_liq[b, 2 * n:3 * n] = rng.uniform(0.0, np.pi / 2.0, size=n)

    ap_base = np.zeros(cryst_batch, dtype=np.float32)
    aw_base = np.zeros(cryst_batch, dtype=np.float32)
    ap_base[cryst_batch // 4: (3 * cryst_batch) // 5] = 4e-5
    ap_base[(3 * cryst_batch) // 5: (4 * cryst_batch) // 5] = 3e-5
    aw_base[(3 * cryst_batch) // 5: (4 * cryst_batch) // 5] = 1.2e-5
    ap_base[(4 * cryst_batch) // 5:] = 1.2e-4
    aw_base[(4 * cryst_batch) // 5:] = 2.5e-5

    # Normalized schedule relative to s_target!
    schedule = [
        (0.66, 0.026, 1.0, 0.018),
        (0.74, 0.021, 1.0, 0.016),
        (0.81, 0.017, 1.0, 0.014),
        (0.86, 0.013, 0.9, 0.012),
        (0.90, 0.010, 0.7, 0.010),
        (0.93, 0.008, 0.5, 0.009),
        (0.955, 0.006, 0.25, 0.008),
        (0.970, 0.0045, 0.0, 0.007),
        (0.980, 0.0035, 0.0, 0.006),
        (0.988, 0.0025, 0.0, 0.005),
        (0.994, 0.0018, 0.0, 0.004),
        (0.998, 0.0011, 0.0, 0.003),
        (1.000, 0.0006, 0.0, 0.002),
    ]
    q_j = jax.device_put(jnp.asarray(q_liq, dtype=jnp.float32), dev)
    key = jax.random.PRNGKey(seed + 11)
    for frac, nv, am, lrv in schedule:
        sv = s_target * frac
        key, km = jax.random.split(key)
        ns_arr = nv * np.geomspace(0.5, 1.8, cryst_batch).astype(np.float32)
        q_j = grow_k(
            q_j,
            jax.device_put(jnp.float32(sv), dev),
            jax.device_put(jnp.asarray(ns_arr, dtype=jnp.float32), dev),
            jax.device_put(jnp.asarray(ap_base * am, dtype=jnp.float32), dev),
            jax.device_put(jnp.asarray(aw_base * am, dtype=jnp.float32), dev),
            jax.device_put(jnp.float32(lrv), dev),
            km,
        )
        q_j, e_j = quench_k(q_j, jax.device_put(jnp.float32(sv), dev))
    jax.block_until_ready(e_j)
    q_cnp = np.asarray(q_j, dtype=np.float64)
    e_cnp = np.asarray(e_j, dtype=np.float64)
    ord_c = np.argsort(e_cnp)[:64]
    pol_cryst = gpu_alm_batch(
        np.hstack([q_cnp[ord_c], np.full((len(ord_c), 1), s_target, dtype=np.float64)]),
        n, outer_iters=14, inner_steps=180, rho0=1e4,
    )
    print(f"  [Phase 1a Slow Tetratic Crystal] {time.time()-tp1:.1f}s | top4 1/s={[round(1/r[0], 6) for r in pol_cryst[:4]]}", flush=True)

    # 1b. Constructive multi-domain blueprints
    tp1b = time.time()
    z_blue0 = build_constructive_batch(n, blue_batch, rng)
    s_blue, _, z_blue = batch_optimize(
        z_blue0, n, adam_schedule=((15.0, 1.2e-2),), lbfgs_mus=(120.0, 1.2e3, 1.2e4),
        adam_steps=120, lbfgs_steps=200, memory_size=14, refine_top_k=144, refine_mus=(1e5, 1e6), use_f64=False,
    )
    _, ez_b = select_diverse_topologies(s_blue, z_blue, n, k=64, max_per_key=2, max_per_s_bucket=5)
    pol_blue = gpu_alm_batch(ez_b[: min(48, len(ez_b))], n, outer_iters=14, inner_steps=180, rho0=1e4)
    print(f"  [Phase 1b Constructive Blueprints] {time.time()-tp1b:.1f}s | top4 1/s={[round(1/r[0], 6) for r in pol_blue[:4]]}", flush=True)

    # 1c. Symmetry subspace screen
    tp1c = time.time()
    if ultra_sym:
        s_sym, z_sym, tags = sym_search_n(n, batch_per_spec=sym_batch, top_k_per_spec=12, seed=seed + 77, ultra=True)
    else:
        s_sym, z_sym, tags = deep_sym_search(n, batch_per_spec=sym_batch, sym_gens=1, rng=rng)
    pol_sym = []
    if len(s_sym):
        ord_s = np.argsort(-s_sym)[:32]
        pol_sym = gpu_alm_batch(z_sym[ord_s], n, outer_iters=14, inner_steps=180, rho0=1e4)
        print(f"  [Phase 1c Symmetry Subspaces] {time.time()-tp1c:.1f}s | top4 1/s={[round(1/r[0], 6) for r in pol_sym[:4]]}", flush=True)

    # Merge cold pool (strictly NO old_z!)
    cold_all = sorted(pol_cryst + pol_blue + pol_sym, key=lambda r: -r[0])
    cold_s_arr = np.array([r[0] for r in cold_all])
    cold_z_arr = np.stack([np.array(r[2], dtype=np.float64) for r in cold_all], axis=0)
    el_s, el_z = select_diverse_topologies(cold_s_arr, cold_z_arr, n, k=64, max_per_key=2, max_per_s_bucket=4)
    print(f"  [Phase 1 Cold Pool] {len(el_s)} distinct cold topologies | top5 1/s={[round(1/float(x), 6) for x in el_s[:5]]}", flush=True)

    # -----------------------------------------------------------------------
    # PHASE 2A: Warm + Cold Hybrid Fixed-s Parallel Tempering
    # -----------------------------------------------------------------------
    neighbors_big = [(k, _load(n + k)[1]) for k in (1, 2, 3) if _load(n + k)[1] is not None]
    neighbors_small = [(k, _load(n - k)[1]) for k in (1, 2) if n - k >= 1 and _load(n - k)[1] is not None]

    q_hybrid = np.empty((chains, 3 * n), dtype=np.float64)
    n_warm = int(chains * 0.45) if old_z is not None else 0
    k_el = len(el_z)
    probs = np.exp(-np.arange(k_el) / max(k_el / 3.0, 4.0))
    probs /= probs.sum()
    for b in range(chains):
        if b < n_warm:
            z = old_z.copy()
            heat = (b / max(n_warm - 1, 1)) ** 1.35
            if b > 0:
                z[:n] += rng.normal(0.0, (0.01 + 0.28 * heat) * s_target, size=n)
                z[n:2 * n] += rng.normal(0.0, (0.01 + 0.28 * heat) * s_target, size=n)
                z[2 * n:3 * n] += rng.normal(0.0, 0.02 + 0.48 * heat, size=n)
            q_hybrid[b] = z[:3 * n]
        elif b < n_warm + k_el:
            q_hybrid[b] = el_z[b - n_warm, :3 * n].copy()
        elif b % 7 == 0 and neighbors_big:
            kd, zb = neighbors_big[int(rng.integers(0, len(neighbors_big)))]
            q_hybrid[b] = seed_drop_k(zb, kd, rng)[:3 * n]
        elif b % 7 == 1 and neighbors_small:
            ka, zs = neighbors_small[int(rng.integers(0, len(neighbors_small)))]
            q_hybrid[b] = seed_insert_k(zs, ka, rng)[:3 * n]
        else:
            p_idx = int(rng.choice(k_el, p=probs))
            q = el_z[p_idx, :3 * n].copy()
            h = rng.uniform(0.01, 0.20)
            q[:n] += rng.normal(0.0, h * s_target, size=n)
            q[n:2 * n] += rng.normal(0.0, h * s_target, size=n)
            q[2 * n:3 * n] += rng.normal(0.0, h * 1.4, size=n)
            q_hybrid[b] = q

    cur_saved_s, _, _ = run_pt_block(
        n, q_hybrid, s_target, sota, cur_saved_s, rounds=warm_rounds, seed=seed + 100, tag="hybrid_pt", polish_every=12
    )

    # -----------------------------------------------------------------------
    # PHASE 2B: Pure Cold Crystal Fixed-s Parallel Tempering (zero old_z!)
    # -----------------------------------------------------------------------
    q_cold = np.empty((chains, 3 * n), dtype=np.float64)
    for b in range(chains):
        if b < k_el:
            q_cold[b] = el_z[b, :3 * n].copy()
        else:
            p_idx = int(rng.choice(k_el, p=probs))
            q = el_z[p_idx, :3 * n].copy()
            h = rng.uniform(0.01, 0.22)
            q[:n] += rng.normal(0.0, h * s_target, size=n)
            q[n:2 * n] += rng.normal(0.0, h * s_target, size=n)
            q[2 * n:3 * n] += rng.normal(0.0, h * 1.5, size=n)
            q_cold[b] = q

    # Update s_target in case Phase 2A already smashed SOTA!
    s_target_b = 1.0 / min(target_invs, (1.0 / cur_saved_s) - 0.0010)
    cur_saved_s, _, _ = run_pt_block(
        n, q_cold, s_target_b, sota, cur_saved_s, rounds=cold_rounds, seed=seed + 200, tag="cold_pt", polish_every=12
    )

    # -----------------------------------------------------------------------
    # PHASE 3: Final Surgical Bottleneck Polish
    # -----------------------------------------------------------------------
    cur_saved_s = surgical_polish_n(n, sota, cur_saved_s, seed=seed + 300, batch_size=min(1024, chains))

    m = metrics(n, cur_saved_s)
    gap = (m["hex_side"] - sota) / sota * 100.0 if sota else 0.0
    status = "*** NEW SOTA!! ***" if (sota and m["hex_side"] < sota) else f"gap {gap:+.4f}% vs SOTA"
    print(
        f"=== FINISHED n={n} in {(time.time()-t0)/60:.1f} min | old={1/old_s:.6f} -> new={m['hex_side']:.6f} "
        f"(ratio={m['ratio']:.2%}) | {status} ===",
        flush=True,
    )

    # Free per-n XLA caches to keep unified RAM lean
    _sym_kernel_cache.clear()
    _homotopy_cache.clear()
    _gpu_alm_cache.clear()
    _kernel_cache.clear()
    _cpu_polish_cache.clear()
    _cpu_alm_cache.clear()
    gc.collect()


if __name__ == "__main__":
    import jax
    print("JAX devices:", jax.devices(), flush=True)

    p = argparse.ArgumentParser()
    p.add_argument("ns", default="33,31,40,50", nargs="?", help="Comma-separated target n values")
    p.add_argument("--chains", type=int, default=2048)
    p.add_argument("--warm-rounds", type=int, default=60)
    p.add_argument("--cold-rounds", type=int, default=40)
    p.add_argument("--cryst-batch", type=int, default=1536)
    p.add_argument("--blue-batch", type=int, default=2048)
    p.add_argument("--sym-batch", type=int, default=1024)
    p.add_argument("--ultra-sym", action="store_true", help="Lean 4-5 symmetry groups for n > 50")
    p.add_argument("--seed", type=int, default=770000)
    args = p.parse_args()

    ns = [int(x.strip()) for x in args.ns.split(",") if x.strip()]
    t_all = time.time()
    for idx, n in enumerate(ns):
        hunt_target_n(
            n=n,
            chains=args.chains,
            warm_rounds=args.warm_rounds,
            cold_rounds=args.cold_rounds,
            cryst_batch=args.cryst_batch,
            blue_batch=args.blue_batch,
            sym_batch=args.sym_batch,
            seed=args.seed + idx * 10000 + n * 100,
            ultra_sym=args.ultra_sym,
        )
    print(f"\n=== ALL {len(ns)} TARGETS COMPLETE in {(time.time()-t_all)/60:.1f} min ===", flush=True)
