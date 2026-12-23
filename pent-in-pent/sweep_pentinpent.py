"""Multi-stage GPU SOTA hunter for 2D Regular Pentagons in a Regular Pentagon (n = 1..50).

Stages per n:
  1. Multi-Start GPU Inflation + Wall-Aligned Ice-Ray / Nested Shell / D5,C5,D1 Blueprints
  2. Dual Fixed-a GPU Parallel Tempering (Warm+Cold Hybrid + Pure Cold) with 36-deg inversion flips
  3. Exact float64 GPU + SciPy CPU ALM + Bisection Certification + Independent HiGHS LP Verification

Results saved to ../results/pent-in-pent/{n}.{json,png} (or --out-dir).

Usage:
  python sweep_pentinpent.py 1-50 --batch 640 --chains 384 --warm-rounds 55 --cold-rounds 40
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.24")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import argparse
import gc
import json
import time
import numpy as np
import jax
import jax.numpy as jnp

from pentinpent.core import (
    PI_5,
    THETA_UPRIGHT,
    TWO_PI_5,
    certify,
    lp_verify,
    metrics,
    violation,
)
from pentinpent.gpu import (
    _clamp_in_pent_np,
    _gpu_device,
    alm_polish_cpu_batch,
    batch_optimize,
    build_pentinpent_blueprints,
    clear_gpu_caches,
    gpu_alm_batch,
    make_pt_kernels,
    propose_pentinpent_moves,
)
from pentinpent.plot import draw

OUT_DIR = "../results/pent-in-pent"
SOTA_PATH = "../web/friedman_pentinpent.json"


def _load_sota(n):
    for p in (SOTA_PATH, "web/friedman_pentinpent.json", "friedman_pentinpent.json"):
        if os.path.exists(p):
            d = json.load(open(p))
            if str(n) in d:
                return float(d[str(n)]["val"])
    return None


def _load(n, out_dir):
    path = os.path.join(out_dir, f"{n}.json")
    if os.path.exists(path):
        d = json.load(open(path))
        return float(d["a"]), np.array(d["z"], dtype=np.float64)
    return 0.0, None


def _save(n, a, z, method, seed, out_dir, sota=None):
    os.makedirs(out_dir, exist_ok=True)
    z = np.array(z, dtype=np.float64, copy=True)
    z[2 * n : 3 * n] = np.mod(z[2 * n : 3 * n], TWO_PI_5)
    z[3 * n] = float(a)
    v = violation(z, n)
    assert v <= 1e-11, f"Refusing to save infeasible n={n}: viol={v}"
    mw, lov = lp_verify(z, n)
    assert mw <= 1e-10 and lov <= 1e-9, f"LP verify failed n={n}: max_wall={mw}, lov={lov}"
    m = metrics(n, a)
    d = dict(
        n=int(n),
        a=float(a),
        side=float(m["side"]),
        outer_area=float(m["outer_area"]),
        ratio=float(m["ratio"]),
        violation=float(v),
        lp_max_wall=float(mw),
        lp_max_ov=float(lov),
        method=method,
        seed=int(seed),
        z=[float(x) for x in z],
    )
    json.dump(d, open(os.path.join(out_dir, f"{n}.json"), "w"))
    draw(z, n, os.path.join(out_dir, f"{n}.png"), a=float(a))
    gap_str = ""
    if sota:
        gap = (m["side"] - sota) / sota * 100.0
        gap_str = " *** NEW WORLD RECORD SOTA!! ***" if m["side"] < sota else f" (gap {gap:+.4f}% vs SOTA)"
    print(
        f"    >>> SAVED n={n} s={m['side']:.6f} ratio={m['ratio']:.2%} viol={v:.1e} LP={lov:+.1e}{gap_str}",
        flush=True,
    )
    return m, v


def _pick_diverse(a_arr, z_arr, k=48):
    picked, seen = [], set()
    for idx in np.argsort(-a_arr):
        av = float(a_arr[idx])
        if not np.isfinite(av) or av <= 0.0:
            continue
        bk = int(round(av / 2e-5))
        if bk not in seen:
            seen.add(bk)
            picked.append(z_arr[idx])
        if len(picked) >= k:
            break
    if not picked:
        picked = [z_arr[i] for i in np.argsort(-a_arr)[: min(k, len(a_arr))]]
    return np.stack(picked, axis=0)


def run_pt_block(n, q_init, a_target, sota, cur_a, rounds, seed, tag, out_dir):
    dev = _gpu_device()
    rng = np.random.default_rng(seed)
    C = q_init.shape[0]
    t0 = time.time()

    melt_k, quench_k = make_pt_kernels(n, melt_steps=110, quench_steps=180, memory_size=14, dtype=jnp.float32)
    temps_E = np.geomspace(1e-8, 5.0e-4, C).astype(np.float64)
    temps_norm = np.linspace(0.0, 1.0, C)
    noise_ladder = np.geomspace(0.0008, 0.032, C).astype(np.float32)

    q0 = q_init.copy()
    for b in range(C):
        q0[b, :n], q0[b, n : 2 * n] = _clamp_in_pent_np(q0[b, :n], q0[b, n : 2 * n], frac=0.95)
        q0[b, 2 * n : 3 * n] = np.mod(q0[b, 2 * n : 3 * n], TWO_PI_5)

    a_j = jax.device_put(jnp.float32(a_target), dev)
    ns_j = jax.device_put(jnp.asarray(noise_ladder, dtype=jnp.float32), dev)
    lr_j = jax.device_put(jnp.float32(0.014), dev)
    key = jax.random.PRNGKey(seed)

    q_j, e_j, mv_j, pe_j = quench_k(jax.device_put(jnp.asarray(q0, dtype=jnp.float32), dev), a_j)
    jax.block_until_ready(e_j)
    q_cur = np.asarray(q_j, dtype=np.float64)
    e_cur = np.asarray(e_j, dtype=np.float64)
    mv_cur = np.asarray(mv_j, dtype=np.float64)
    pe_cur = np.asarray(pe_j, dtype=np.float64)
    print(
        f"    [{tag} init] C={C} locked s={1/a_target:.5f} | min_E={np.min(e_cur):.3e} min_viol={np.min(mv_cur):.3e}",
        flush=True,
    )

    arch_e, arch_q = [], []
    best_gpu_a = 0.0

    def unlock(top_qs, lbl):
        nonlocal cur_a, best_gpu_a, a_target, a_j
        zs = np.hstack([top_qs, np.full((len(top_qs), 1), a_target, dtype=np.float64)])
        pol = gpu_alm_batch(zs, n, outer_iters=14, inner_steps=180, rho0=2e4)
        ba = pol[0][0]
        gap = (1.0 / ba - sota) / sota * 100.0 if (sota and ba > 0) else 0.0
        print(
            f"    [{tag} unlock {lbl}] top4 s={[round(1/r[0], 6) for r in pol[:4] if r[0]>0]} | best={1/ba:.6f} ({gap:+.4f}% vs SOTA)",
            flush=True,
        )
        if ba > best_gpu_a + 1e-6 or lbl == "final":
            best_gpu_a = max(best_gpu_a, ba)
            uniq, seen = [], set()
            for r in pol:
                bk = int(round(r[0] / 3e-6))
                if bk not in seen and r[0] > 0:
                    seen.add(bk)
                    uniq.append(r[2])
                if len(uniq) >= 8:
                    break
            if uniq:
                cpu_pol = alm_polish_cpu_batch(uniq, n, iters=22, rho0=4e4, maxiter=2200, max_workers=8)
                b2 = sorted(cpu_pol + pol[:2], key=lambda r: -r[0])[0]
                if b2[0] > cur_a + 1e-11:
                    cur_a = float(b2[0])
                    _save(n, cur_a, b2[2], f"pip_{tag}", seed, out_dir, sota=sota)
                    if cur_a > a_target * 0.998:
                        a_target = cur_a * 1.006
                        a_j = jax.device_put(jnp.float32(a_target), dev)

    best_min_e = float(np.min(e_cur))
    for rd in range(1, rounds + 1):
        tr = time.time()
        if rd % 3 != 0:
            q_prop = propose_pentinpent_moves(q_cur, pe_cur, n, a_target, temps_norm, rng)
            mtag = "move"
        else:
            key, km = jax.random.split(key)
            keys = jax.random.split(km, C)
            q_m = melt_k(jax.device_put(jnp.asarray(q_cur, dtype=jnp.float32), dev), a_j, ns_j, lr_j, keys)
            q_prop = np.asarray(q_m, dtype=np.float64)
            mtag = "melt"

        qp_j, ep_j, mvp_j, pep_j = quench_k(jax.device_put(jnp.asarray(q_prop, dtype=jnp.float32), dev), a_j)
        jax.block_until_ready(ep_j)
        q_p = np.asarray(qp_j, dtype=np.float64)
        e_p = np.asarray(ep_j, dtype=np.float64)
        mv_p = np.asarray(mvp_j, dtype=np.float64)
        pe_p = np.asarray(pep_j, dtype=np.float64)

        de = e_p - e_cur
        acc = (de <= 0.0) | (rng.random(C) < np.exp(-np.clip(de / temps_E, -50.0, 50.0)))
        q_cur[acc] = q_p[acc]
        e_cur[acc] = e_p[acc]
        mv_cur[acc] = mv_p[acc]
        pe_cur[acc] = pe_p[acc]

        swaps = 0
        for i in range(rd % 2, C - 1, 2):
            log_a = (e_cur[i] - e_cur[i + 1]) * (1.0 / temps_E[i] - 1.0 / temps_E[i + 1])
            if log_a >= 0.0 or rng.random() < np.exp(max(log_a, -50.0)):
                q_cur[[i, i + 1]] = q_cur[[i + 1, i]]
                e_cur[[i, i + 1]] = e_cur[[i + 1, i]]
                mv_cur[[i, i + 1]] = mv_cur[[i + 1, i]]
                pe_cur[[i, i + 1]] = pe_cur[[i + 1, i]]
                swaps += 1

        ord_e = np.argsort(e_cur)
        for idx in ord_e[:6]:
            arch_e.append(float(e_cur[idx]))
            arch_q.append(q_cur[idx].copy())
        if len(arch_e) > 300:
            keep = np.argsort(arch_e)[:150]
            arch_e = [arch_e[i] for i in keep]
            arch_q = [arch_q[i] for i in keep]

        cur_min_e = float(e_cur[ord_e[0]])
        improved_e = cur_min_e < best_min_e * 0.96
        if improved_e:
            best_min_e = cur_min_e
        if rd == 1 or rd % 10 == 0 or rd == rounds or improved_e:
            print(
                f"    [{tag} rd {rd:2d}/{rounds} {mtag}] {time.time()-tr:.1f}s (tot {time.time()-t0:.0f}s) "
                f"| min_E={cur_min_e:.3e} min_viol={float(np.min(mv_cur)):.3e} | acc={100*np.mean(acc):.1f}% swaps={swaps}",
                flush=True,
            )

        if rd % 15 == 0 and rd < rounds:
            picked, seen = [], set()
            for idx in np.argsort(arch_e):
                bk = int(round(arch_e[idx] / 1e-6))
                if bk not in seen:
                    seen.add(bk)
                    picked.append(arch_q[idx])
                if len(picked) >= 28:
                    break
            if picked:
                unlock(np.stack(picked, axis=0), f"rd{rd}")

    picked, seen = [], set()
    for idx in np.argsort(arch_e):
        bk = int(round(arch_e[idx] / 1e-6))
        if bk not in seen:
            seen.add(bk)
            picked.append(arch_q[idx])
        if len(picked) >= 36:
            break
    if picked:
        unlock(np.stack(picked, axis=0), "final")
    return cur_a


def hunt_n(n, batch_size, chains, warm_rounds, cold_rounds, seed, out_dir):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    old_a, old_z = _load(n, out_dir)
    cur_a = old_a
    sota = _load_sota(n)

    print(
        f"\n======================================================================\n"
        f"PENTAGONS-IN-PENTAGON n={n} | cur s={1/old_a if old_a else 0:.6f} | Friedman SOTA={sota}\n"
        f"======================================================================",
        flush=True,
    )

    if n == 1:
        z1 = np.array([0.0, 0.0, THETA_UPRIGHT, 1.0], dtype=np.float64)
        ac, _ = certify(z1, 1)
        if ac > cur_a + 1e-11:
            _save(1, ac, z1, "exact_closed_form", seed, out_dir, sota=sota)
        return

    # -----------------------------------------------------------------------
    # PHASE 1: Multi-Start GPU Inflation + Wall-Aligned Ice-Ray / Shell / Symmetry Blueprints
    # -----------------------------------------------------------------------
    tp1 = time.time()
    a_guess = (1.0 / sota) if sota else None
    z0 = build_pentinpent_blueprints(n, batch_size, rng, a_guess=a_guess)
    if old_z is not None:
        z0[0] = old_z.copy()
        for k in range(1, min(16, batch_size)):
            zk = old_z.copy()
            zk[: 2 * n] += rng.normal(0.0, 0.08 * old_a, size=2 * n)
            zk[2 * n : 3 * n] = np.mod(zk[2 * n : 3 * n] + rng.normal(0.0, 0.18, size=n), TWO_PI_5)
            zk[3 * n] = old_a * 0.90
            z0[k] = zk

    a1, _, z1 = batch_optimize(
        z0,
        n,
        adam_schedule=((25.0, 1.4e-2),),
        lbfgs_mus=(150.0, 1.5e3, 1.5e4, 1.5e5),
        adam_steps=130,
        lbfgs_steps=200,
        memory_size=14,
        dtype=jnp.float32,
    )
    el_z = _pick_diverse(a1, z1, k=min(48, batch_size))
    pol1 = gpu_alm_batch(el_z, n, outer_iters=14, inner_steps=180, rho0=1.5e4)
    cpu1 = alm_polish_cpu_batch([r[2] for r in pol1[:8]], n, iters=20, rho0=3e4, maxiter=2000, max_workers=8)
    best1 = sorted(cpu1 + pol1[:2], key=lambda r: -r[0])[0]
    print(
        f"  [Phase 1 Blueprints+Inflation] {time.time()-tp1:.1f}s | top4 s={[round(1/r[0], 6) for r in pol1[:4] if r[0]>0]} "
        f"| cpu best s={1/best1[0]:.6f}",
        flush=True,
    )
    if best1[0] > cur_a + 1e-11:
        cur_a = float(best1[0])
        _save(n, cur_a, best1[2], "pip_phase1", seed, out_dir, sota=sota)

    # Lock target strictly tighter than Friedman SOTA (hunting for world records!)
    if sota:
        target_s = min(sota - 0.0025, (1.0 / cur_a) * 0.996)
    else:
        target_s = (1.0 / cur_a) * 0.990
    a_target = 1.0 / target_s

    # -----------------------------------------------------------------------
    # PHASE 2A: Warm+Cold Hybrid Fixed-a GPU Parallel Tempering
    # -----------------------------------------------------------------------
    if warm_rounds > 0 and n >= 3:
        pool = [r[2] for r in (cpu1[:6] + pol1[:32]) if r[0] > 0]
        q_hyb = np.empty((chains, 3 * n), dtype=np.float64)
        for b in range(chains):
            base = pool[b % len(pool)].copy()
            heat = (b / max(chains - 1, 1)) ** 1.3
            if b >= len(pool):
                base[: 2 * n] += rng.normal(0.0, (0.012 + 0.25 * heat) * a_target, size=2 * n)
                base[2 * n : 3 * n] += rng.normal(0.0, 0.02 + 0.45 * heat, size=n)
                if rng.random() < 0.25:
                    fl = rng.choice(n, size=max(1, n // 6), replace=False)
                    base[2 * n + fl] += PI_5
            q_hyb[b] = base[: 3 * n]
        cur_a = run_pt_block(n, q_hyb, a_target, sota, cur_a, warm_rounds, seed + 100, "hybrid_pt", out_dir)

    # -----------------------------------------------------------------------
    # PHASE 2B: Pure Fresh-Seed Cold Fixed-a GPU Parallel Tempering
    # -----------------------------------------------------------------------
    if cold_rounds > 0 and n >= 5:
        if sota:
            a_target = 1.0 / min(sota - 0.0025, (1.0 / cur_a) * 0.996)
        z_cold = build_pentinpent_blueprints(n, chains, rng, a_guess=a_target)
        cur_a = run_pt_block(n, z_cold[:, : 3 * n], a_target, sota, cur_a, cold_rounds, seed + 500, "cold_pt", out_dir)

    m_fin = metrics(n, cur_a)
    gap = (m_fin["side"] - sota) / sota * 100.0 if sota else 0.0
    status = "*** NEW SOTA!! ***" if (sota and m_fin["side"] < sota) else f"gap {gap:+.4f}% vs SOTA"
    print(
        f"=== FINISHED n={n} in {(time.time()-t0)/60:.2f} min | old s={1/old_a if old_a else 0:.6f} "
        f"-> new s={m_fin['side']:.6f} (ratio={m_fin['ratio']:.2%}) | {status} ===",
        flush=True,
    )
    clear_gpu_caches()
    gc.collect()


def parse_targets(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("targets", help="e.g. 1-50 or 4,5,10-20")
    p.add_argument("--batch", type=int, default=640)
    p.add_argument("--chains", type=int, default=384)
    p.add_argument("--warm-rounds", type=int, default=55)
    p.add_argument("--cold-rounds", type=int, default=40)
    p.add_argument("--seed", type=int, default=650000)
    p.add_argument("--out-dir", default=OUT_DIR)
    args = p.parse_args()

    print(f"JAX devices: {jax.devices()}", flush=True)
    targets = parse_targets(args.targets)
    t_all = time.time()
    for idx, n in enumerate(targets):
        hunt_n(n, args.batch, args.chains, args.warm_rounds, args.cold_rounds, args.seed + 1000 * n + idx, args.out_dir)
    print(f"\n=== ALL {len(targets)} PENT-IN-PENT TARGETS COMPLETE in {(time.time()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
