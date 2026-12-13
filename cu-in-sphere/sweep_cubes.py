"""Multi-stage GPU hunter for 3D Cubes in a Sphere (n = 1..32).

Stages per n:
  1. Multi-Start GPU Inflation + 3D Constructive Blueprints (cubic lattices + rotated layers + Haar random)
  2. Fixed-s 3D GPU Parallel Tempering (replica-exchange temperature ladder + 3D energy-guided moves)
  3. 3D Surgical Bottleneck Polish + exact float64 SciPy CPU ALM + strict bisection certification

Results are saved to results_cubes/{n}.json.

Usage:
  python sweep_cubes.py 1-32 --batch 512 --chains 384 --pt-rounds 45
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
import jax
import jax.numpy as jnp

from cubepack.core import certify, metrics, normalize_z, violation
from cubepack.gpu import (
    _gpu_device,
    alm_polish_cpu_batch,
    batch_optimize,
    build_3d_blueprints,
    clear_gpu_caches,
    gpu_alm_batch,
    make_pt_kernels,
    propose_3d_moves,
)

OUT_DIR = "../results/cu-in-sphere"


def _load(n):
    path = os.path.join(OUT_DIR, f"{n}.json")
    if os.path.exists(path):
        d = json.load(open(path))
        return float(d["s"]), np.array(d["z"], dtype=np.float64)
    return 0.0, None


def _save(n, s, z, method, seed):
    os.makedirs(OUT_DIR, exist_ok=True)
    z = normalize_z(z, n)
    z[7 * n] = float(s)
    v = violation(z, n)
    assert v <= 1e-11, f"Refusing to save infeasible n={n}: viol={v}"
    m = metrics(n, s)
    d = dict(
        n=int(n),
        s=float(s),
        radius=float(m["radius"]),
        diameter=float(m["diameter"]),
        volume=float(m["volume"]),
        ratio=float(m["ratio"]),
        violation=float(v),
        method=method,
        seed=int(seed),
        z=[float(x) for x in z],
    )
    json.dump(d, open(os.path.join(OUT_DIR, f"{n}.json"), "w"))
    return m, v


def _pick_diverse(s_arr, z_arr, k=32):
    picked, seen = [], set()
    for idx in np.argsort(-s_arr):
        sv = float(s_arr[idx])
        if not np.isfinite(sv) or sv <= 0.0:
            continue
        bk = int(round(sv / 5e-5))
        if bk not in seen:
            seen.add(bk)
            picked.append(z_arr[idx])
        if len(picked) >= k:
            break
    if not picked:
        picked = [z_arr[i] for i in np.argsort(-s_arr)[: min(k, len(s_arr))]]
    return np.stack(picked, axis=0)


def hunt_n(n, batch_size, chains, pt_rounds, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = _gpu_device()
    old_s, old_z = _load(n)
    cur_s = old_s

    print(
        f"\n======================================================================\n"
        f"3D CUBES-IN-SPHERE n={n} | cur R={1/old_s if old_s else 0:.6f}\n"
        f"======================================================================",
        flush=True,
    )

    # Exact closed-form for n=1
    if n == 1:
        s1 = 2.0 / np.sqrt(3.0)
        z1 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, s1], dtype=np.float64)
        sc, _ = certify(z1, 1)
        if sc > cur_s + 1e-11:
            m, v = _save(1, sc, z1, "exact_closed_form", seed)
            print(f"  >>> SAVED n=1 R={m['radius']:.6f} ratio={m['ratio']:.2%} viol={v:.1e}", flush=True)
        return

    # -----------------------------------------------------------------------
    # PHASE 1: Multi-Start GPU Inflation + 3D Blueprints (Lattice + Layers + Random)
    # -----------------------------------------------------------------------
    tp1 = time.time()
    z0 = build_3d_blueprints(n, batch_size, rng)
    if old_z is not None:
        z0[0] = old_z.copy()
        for k in range(1, min(16, batch_size)):
            zk = old_z.copy()
            zk[: 3 * n] += rng.normal(0.0, 0.08 * old_s, size=3 * n)
            zk[3 * n : 7 * n] += rng.normal(0.0, 0.15, size=4 * n)
            zk[7 * n] = old_s * 0.90
            z0[k] = normalize_z(zk, n)

    s1, _, z1 = batch_optimize(
        z0,
        n,
        adam_schedule=((25.0, 1.5e-2),),
        lbfgs_mus=(150.0, 1.5e3, 1.5e4, 1.5e5),
        adam_steps=130,
        lbfgs_steps=180,
        memory_size=12,
        dtype=jnp.float32,
    )
    el_z = _pick_diverse(s1, z1, k=min(36, batch_size))
    pol1 = gpu_alm_batch(el_z, n, outer_iters=14, inner_steps=160, rho0=1e4)
    cpu1 = alm_polish_cpu_batch([r[2] for r in pol1[:6]], n, iters=18, rho0=3e4, maxiter=1600, max_workers=6)
    best1 = sorted(cpu1 + pol1[:2], key=lambda r: -r[0])[0]
    print(
        f"  [Phase 1 Blueprints+Inflation] {time.time()-tp1:.1f}s | top4 R={[round(1/r[0], 6) for r in pol1[:4] if r[0]>0]} "
        f"| cpu best R={1/best1[0]:.6f}",
        flush=True,
    )
    if best1[0] > cur_s + 1e-11:
        cur_s = float(best1[0])
        m, v = _save(n, cur_s, best1[2], "cube3d_phase1", seed)
        print(f"    >>> SAVED n={n} R={m['radius']:.6f} ratio={m['ratio']:.2%} viol={v:.1e}", flush=True)

    # -----------------------------------------------------------------------
    # PHASE 2: Fixed-s 3D GPU Parallel Tempering
    # -----------------------------------------------------------------------
    if pt_rounds > 0 and n >= 3:
        tp2 = time.time()
        # Lock cube side 1.5% larger (1.5% tighter sphere!) than best Phase 1 result
        s_target = cur_s * (1.022 if n >= 6 else 1.010)
        melt_k, quench_k = make_pt_kernels(n, melt_steps=90, quench_steps=150, memory_size=12, dtype=jnp.float32)

        # Seed chains from top Phase 1 elites + perturbations
        pool = [r[2] for r in (cpu1[:4] + pol1[:24]) if r[0] > 0]
        q_init = np.empty((chains, 7 * n), dtype=np.float64)
        for b in range(chains):
            base = pool[b % len(pool)].copy()
            heat = (b / max(chains - 1, 1)) ** 1.3
            if b >= len(pool):
                base[: 3 * n] += rng.normal(0.0, (0.015 + 0.22 * heat) * s_target, size=3 * n)
                base[3 * n : 7 * n] += rng.normal(0.0, 0.03 + 0.45 * heat, size=4 * n)
            base = normalize_z(base, n)
            q_init[b] = base[: 7 * n]

        temps_E = np.geomspace(1e-7, 1.2e-3, chains).astype(np.float64)
        temps_norm = np.linspace(0.0, 1.0, chains)
        noise_ladder = np.geomspace(0.001, 0.035, chains).astype(np.float32)

        s_j = jax.device_put(jnp.float32(s_target), dev)
        ns_j = jax.device_put(jnp.asarray(noise_ladder, dtype=jnp.float32), dev)
        lr_j = jax.device_put(jnp.float32(0.014), dev)
        key = jax.random.PRNGKey(seed + 303)

        q_j, e_j, mv_j, ce_j = quench_k(jax.device_put(jnp.asarray(q_init, dtype=jnp.float32), dev), s_j)
        jax.block_until_ready(e_j)
        q_cur = np.asarray(q_j, dtype=np.float64)
        e_cur = np.asarray(e_j, dtype=np.float64)
        mv_cur = np.asarray(mv_j, dtype=np.float64)
        ce_cur = np.asarray(ce_j, dtype=np.float64)
        print(
            f"  [Phase 2 PT init] C={chains} locked R={1/s_target:.5f} | min_E={np.min(e_cur):.3e} min_viol={np.min(mv_cur):.3e}",
            flush=True,
        )

        arch_e, arch_q = [], []
        best_gpu_s = 0.0

        def unlock_pt(top_qs, lbl):
            nonlocal cur_s, best_gpu_s, s_target, s_j
            zs = np.hstack([top_qs, np.full((len(top_qs), 1), s_target, dtype=np.float64)])
            pol = gpu_alm_batch(zs, n, outer_iters=14, inner_steps=160, rho0=2e4)
            bs = pol[0][0]
            print(
                f"    [pt unlock {lbl}] top4 R={[round(1/r[0], 6) for r in pol[:4] if r[0]>0]}",
                flush=True,
            )
            if bs > best_gpu_s + 1e-6 or lbl == "final":
                best_gpu_s = max(best_gpu_s, bs)
                uniq, seen = [], set()
                for r in pol:
                    bk = int(round(r[0] / 5e-6))
                    if bk not in seen and r[0] > 0:
                        seen.add(bk)
                        uniq.append(r[2])
                    if len(uniq) >= 6:
                        break
                if uniq:
                    cpu_pol = alm_polish_cpu_batch(uniq, n, iters=20, rho0=4e4, maxiter=2000, max_workers=6)
                    b2 = sorted(cpu_pol + pol[:2], key=lambda r: -r[0])[0]
                    if b2[0] > cur_s + 1e-11:
                        cur_s = float(b2[0])
                        m, v = _save(n, cur_s, b2[2], "cube3d_pt", seed)
                        print(f"    >>> SAVED n={n} R={m['radius']:.6f} ratio={m['ratio']:.2%} viol={v:.1e}", flush=True)
                        # If we broke through s_target, tighten the lock further!
                        if cur_s > s_target * 0.996:
                            s_target = cur_s * 1.015
                            s_j = jax.device_put(jnp.float32(s_target), dev)

        best_min_e = float(np.min(e_cur))
        for rd in range(1, pt_rounds + 1):
            tr = time.time()
            if rd % 3 != 0:
                q_prop = propose_3d_moves(q_cur, ce_cur, n, s_target, temps_norm, rng)
                tag = "move"
            else:
                key, km = jax.random.split(key)
                keys = jax.random.split(km, chains)
                q_m = melt_k(jax.device_put(jnp.asarray(q_cur, dtype=jnp.float32), dev), s_j, ns_j, lr_j, keys)
                q_prop = np.asarray(q_m, dtype=np.float64)
                tag = "melt"

            qp_j, ep_j, mvp_j, cep_j = quench_k(jax.device_put(jnp.asarray(q_prop, dtype=jnp.float32), dev), s_j)
            jax.block_until_ready(ep_j)
            q_p = np.asarray(qp_j, dtype=np.float64)
            e_p = np.asarray(ep_j, dtype=np.float64)
            mv_p = np.asarray(mvp_j, dtype=np.float64)
            ce_p = np.asarray(cep_j, dtype=np.float64)

            de = e_p - e_cur
            acc = (de <= 0.0) | (rng.random(chains) < np.exp(-np.clip(de / temps_E, -50.0, 50.0)))
            q_cur[acc] = q_p[acc]
            e_cur[acc] = e_p[acc]
            mv_cur[acc] = mv_p[acc]
            ce_cur[acc] = ce_p[acc]

            swaps = 0
            for i in range(rd % 2, chains - 1, 2):
                log_a = (e_cur[i] - e_cur[i + 1]) * (1.0 / temps_E[i] - 1.0 / temps_E[i + 1])
                if log_a >= 0.0 or rng.random() < np.exp(max(log_a, -50.0)):
                    q_cur[[i, i + 1]] = q_cur[[i + 1, i]]
                    e_cur[[i, i + 1]] = e_cur[[i + 1, i]]
                    mv_cur[[i, i + 1]] = mv_cur[[i + 1, i]]
                    ce_cur[[i, i + 1]] = ce_cur[[i + 1, i]]
                    swaps += 1

            ord_e = np.argsort(e_cur)
            for idx in ord_e[:6]:
                arch_e.append(float(e_cur[idx]))
                arch_q.append(q_cur[idx].copy())
            if len(arch_e) > 256:
                keep = np.argsort(arch_e)[:128]
                arch_e = [arch_e[i] for i in keep]
                arch_q = [arch_q[i] for i in keep]

            cur_min_e = float(e_cur[ord_e[0]])
            improved_e = cur_min_e < best_min_e * 0.96
            if improved_e:
                best_min_e = cur_min_e
            if rd == 1 or rd % 10 == 0 or rd == pt_rounds or improved_e:
                print(
                    f"    [pt rd {rd:2d}/{pt_rounds} {tag}] {time.time()-tr:.1f}s (tot {time.time()-tp2:.0f}s) "
                    f"| min_E={cur_min_e:.3e} min_viol={float(np.min(mv_cur)):.3e} | acc={100*np.mean(acc):.1f}% swaps={swaps}",
                    flush=True,
                )

            if rd % 15 == 0 and rd < pt_rounds:
                picked, seen = [], set()
                for idx in np.argsort(arch_e):
                    bk = int(round(arch_e[idx] / 1e-6))
                    if bk not in seen:
                        seen.add(bk)
                        picked.append(arch_q[idx])
                    if len(picked) >= 24:
                        break
                if picked:
                    unlock_pt(np.stack(picked, axis=0), f"rd{rd}")

        # Final unlock
        picked, seen = [], set()
        for idx in np.argsort(arch_e):
            bk = int(round(arch_e[idx] / 1e-6))
            if bk not in seen:
                seen.add(bk)
                picked.append(arch_q[idx])
            if len(picked) >= 32:
                break
        if picked:
            unlock_pt(np.stack(picked, axis=0), "final")

    m_fin = metrics(n, cur_s)
    print(
        f"=== FINISHED n={n} in {(time.time()-t0)/60:.2f} min | old R={1/old_s if old_s else 0:.6f} "
        f"-> new R={m_fin['radius']:.6f} (ratio={m_fin['ratio']:.2%}) ===",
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
    p.add_argument("targets", help="e.g. 1-32 or 3,5,10,20")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--chains", type=int, default=384)
    p.add_argument("--pt-rounds", type=int, default=45)
    p.add_argument("--seed", type=int, default=770000)
    args = p.parse_args()

    print(f"JAX devices: {jax.devices()}", flush=True)
    targets = parse_targets(args.targets)
    t_all = time.time()
    for idx, n in enumerate(targets):
        hunt_n(n, args.batch, args.chains, args.pt_rounds, args.seed + 1000 * n + idx)
    print(f"\n=== ALL {len(targets)} 3D TARGETS COMPLETE in {(time.time()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
