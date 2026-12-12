"""Fixed-s GPU Parallel Tempering + Energy-Guided Overlap Annealing for SOTA packing.

Instead of inflating from s=0.02 (which freezes the contact graph early), this fixes
s = s_target (strictly beating SOTA!) and drives the pure overlap + boundary energy
E(x, y, theta; s_target) -> 0 across thousands of GPU replicas using:
  1. Geometric temperature ladder (Parallel Tempering with Metropolis replica exchange).
  2. GPU Langevin thermal melt (Adam + annealed Gaussian noise) for barrier crossing.
  3. Surgical energy-directed perturbations targeting colliding squares (e_i > 0).
  4. Fast O(1)-conditioned L-BFGS quenches directly on E(q; s_target).
  5. Periodic float64 ALM unlock to check exact feasible 1/s and ratchet s_target upward.

Usage:
  python anneal_sota.py 45 --target-invs 4.5285 --sota 4.52942 --chains 2048 --rounds 60
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.24")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import time
import numpy as np

APO = float(np.sqrt(3) / 2)
_ANG = np.radians(30 + 60 * np.arange(6))
_NORMALS_NP = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)
_WALL_ANGLES = np.radians([0.0, 30.0, 60.0])


def _load(n):
    path = f"results/{n}.json"
    if os.path.exists(path):
        d = json.load(open(path))
        return float(d["s"]), np.array(d["z"], dtype=np.float64)
    return 0.0, None


def _clamp_in_hex_batch(x, y, margin=0.95):
    """Vectorized clamp of (B, n) centers inside scaled regular hexagon."""
    B, n = x.shape
    pts = np.stack([x, y], axis=-1)  # (B, n, 2)
    limit = APO * margin
    for _ in range(2):
        proj = np.einsum("bni,ki->bnk", pts, _NORMALS_NP)  # (B, n, 6)
        k = np.argmax(proj, axis=-1)  # (B, n)
        mx = np.take_along_axis(proj, k[..., None], axis=-1)[..., 0]
        over = np.maximum(mx - limit, 0.0)
        if np.max(over) <= 0.0:
            break
        pts = pts - over[..., None] * _NORMALS_NP[k]
    return pts[..., 0], pts[..., 1]


def make_fixed_s_kernels(n, melt_steps=140, quench_steps=200, memory_size=12, dtype=None):
    import jax
    import jax.numpy as jnp
    import optax

    if dtype is None:
        dtype = jnp.float32

    normals = jnp.asarray(_NORMALS_NP, dtype=dtype)
    apo = jnp.asarray(APO, dtype=dtype)
    idx_i, idx_j = np.triu_indices(n, 1)
    idx_i_j = jnp.asarray(idx_i)
    idx_j_j = jnp.asarray(idx_j)
    half = jnp.asarray(0.5, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)

    def energy_only(q, s):
        x, y, t = q[:n], q[n:2 * n], q[2 * n:3 * n]
        c, sn = jnp.cos(t), jnp.sin(t)
        cen = jnp.stack([x, y], axis=1)
        u = jnp.stack([c, sn], axis=1)
        v = jnp.stack([-sn, c], axis=1)
        ext = half * s * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T))
        pen = jnp.sum(jax.nn.relu(cen @ normals.T + ext - apo) ** 2)
        if n > 1:
            d = cen[idx_j_j] - cen[idx_i_j]
            axes = jnp.stack([u[idx_i_j], v[idx_i_j], u[idx_j_j], v[idx_j_j]], axis=1)
            hi = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_i_j][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_i_j][:, None, :], axis=-1))
            )
            hj = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_j_j][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_j_j][:, None, :], axis=-1))
            )
            ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
            pen = pen + jnp.sum(jax.nn.relu(jnp.min(ov, axis=1)) ** 2)
        return pen

    def eval_one(q, s):
        x, y, t = q[:n], q[n:2 * n], q[2 * n:3 * n]
        c, sn = jnp.cos(t), jnp.sin(t)
        cen = jnp.stack([x, y], axis=1)
        u = jnp.stack([c, sn], axis=1)
        v = jnp.stack([-sn, c], axis=1)
        ext = half * s * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T))
        bnd_v = jax.nn.relu(cen @ normals.T + ext - apo)
        sq_e = jnp.sum(bnd_v ** 2, axis=1)
        mv = jnp.max(bnd_v)
        tot_e = jnp.sum(sq_e)
        if n > 1:
            d = cen[idx_j_j] - cen[idx_i_j]
            axes = jnp.stack([u[idx_i_j], v[idx_i_j], u[idx_j_j], v[idx_j_j]], axis=1)
            hi = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_i_j][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_i_j][:, None, :], axis=-1))
            )
            hj = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_j_j][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_j_j][:, None, :], axis=-1))
            )
            ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
            pair_v = jax.nn.relu(jnp.min(ov, axis=1))
            pair_e = pair_v ** 2
            mv = jnp.maximum(mv, jnp.max(pair_v))
            tot_e = tot_e + jnp.sum(pair_e)
            sq_e = sq_e.at[idx_i_j].add(pair_e)
            sq_e = sq_e.at[idx_j_j].add(pair_e)
        return tot_e, mv, sq_e

    @jax.jit
    def langevin_melt(qb, s, noise_scales, lr, rng_key):
        """Per-chain thermal Langevin/Adam melt at fixed s to cross energy barriers."""
        opt = optax.adam(lr)
        B = qb.shape[0]
        keys = jax.random.split(rng_key, B)
        # Scale angle noise slightly larger than position noise
        dim_scale = jnp.concatenate([
            jnp.ones((2 * n,), dtype=dtype),
            jnp.full((n,), jnp.asarray(3.0, dtype=dtype), dtype=dtype),
        ])
        step_idx = jnp.arange(melt_steps, dtype=dtype)
        # Cosine annealing decay from 1.0 down to 0.05
        decays = jnp.asarray(0.05, dtype=dtype) + jnp.asarray(0.95, dtype=dtype) * jnp.asarray(0.5, dtype=dtype) * (
            jnp.asarray(1.0, dtype=dtype) + jnp.cos(jnp.asarray(np.pi, dtype=dtype) * step_idx / jnp.asarray(max(melt_steps - 1, 1), dtype=dtype))
        )

        def one(q0, nscale, k0):
            st = opt.init(q0)

            def body(carry, inp):
                q, state, k = carry
                dec = inp
                k, kn = jax.random.split(k)
                g = jax.grad(lambda w: energy_only(w, s))(q)
                upd, new_state = opt.update(g, state, q)
                noise = jax.random.normal(kn, shape=q.shape, dtype=dtype) * (nscale * dec) * dim_scale
                q_next = q + upd + noise
                ok = jnp.all(jnp.isfinite(q_next))
                return (jnp.where(ok, q_next, q), new_state, k), None

            (q_out, _, _), _ = jax.lax.scan(body, (q0, st, k0), decays)
            return q_out

        return jax.vmap(one)(qb, noise_scales, keys)

    opt_l = optax.lbfgs(
        memory_size=memory_size,
        linesearch=optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=16, decrease_factor=0.5, increase_factor=1.5, store_grad=False
        ),
    )

    @jax.jit
    def lbfgs_quench(qb, s):
        """Pure well-conditioned L-BFGS quench on E(q; s)."""
        def one(q0):
            def loss_fn(w):
                return energy_only(w, s)

            vg = jax.value_and_grad(loss_fn)
            st = opt_l.init(q0)

            def body(carry, _):
                q, state = carry
                val, grad = vg(q)
                upd, new_state = opt_l.update(grad, state, q, value=val, grad=grad, value_fn=loss_fn)
                q_next = q + upd
                ok = jnp.all(jnp.isfinite(q_next))
                return (jnp.where(ok, q_next, q), new_state), None

            (q_out, _), _ = jax.lax.scan(body, (q0, st), None, length=quench_steps)
            e, mv, sq_e = eval_one(q_out, s)
            return q_out, e, mv, sq_e

        return jax.vmap(one)(qb)

    return langevin_melt, lbfgs_quench


def propose_energy_moves(q_cur, sq_e, n, s, temps_norm, rng):
    """Vectorized surgical + LNS + swap + crossover proposals guided by per-square collision energy."""
    B = q_cur.shape[0]
    q_prop = q_cur.copy()
    x = q_prop[:, :n]
    y = q_prop[:, n:2 * n]
    t = q_prop[:, 2 * n:3 * n]

    # Classify each chain into a move family
    u = rng.random(B)
    # Hotter chains get larger structural disruptions; colder chains get surgical kicks
    for b in range(B):
        tn = float(temps_norm[b])  # in [0, 1]
        se = sq_e[b]
        w = np.maximum(se, 0.0) + 1e-10
        w /= w.sum()
        r = u[b]

        if r < 0.30:
            # Surgical energy-guided cluster kick around a colliding square
            anchor = int(rng.choice(n, p=w))
            k_max = int(round(3 + 8 * tn))
            k = int(rng.integers(2, min(max(k_max, 3), n) + 1))
            d2 = (x[b] - x[b, anchor]) ** 2 + (y[b] - y[b, anchor]) ** 2
            idx = np.argsort(d2)[:k]
            sp = rng.uniform(0.04, 0.14 + 0.35 * tn) * s
            st = rng.uniform(0.04, 0.18 + 0.65 * tn)
            x[b, idx] += rng.normal(0.0, sp, size=k)
            y[b, idx] += rng.normal(0.0, sp, size=k)
            t[b, idx] += rng.normal(0.0, st, size=k)

        elif r < 0.52:
            # Energy-guided Ruin-and-Recreate pocket around the worst collision
            anchor = int(rng.choice(n, p=w))
            lo_k = min(5, max(2, n // 2))
            hi_k = max(lo_k, min(int(round(8 + 8 * tn)), max(n // 2, 2)))
            k = int(rng.integers(lo_k, hi_k + 1))
            d2 = (x[b] - x[b, anchor]) ** 2 + (y[b] - y[b, anchor]) ** 2
            idx = np.argsort(d2)[:k]
            cx, cy = x[b, anchor], y[b, anchor]
            rad = np.sqrt(float(d2[idx[-1]])) + 0.30 * s
            new_ang = float(rng.choice(_WALL_ANGLES)) if rng.random() < 0.6 else float(rng.uniform(0.0, np.pi / 2))
            if rng.random() < 0.5:
                side = int(np.ceil(np.sqrt(k)))
                gx, gy = np.meshgrid(np.arange(side), np.arange(side))
                ux = (gx.ravel() - 0.5 * (side - 1)) * s * 0.98
                uy = (gy.ravel() - 0.5 * (side - 1)) * s * 0.98
                ca, sa = np.cos(new_ang), np.sin(new_ang)
                px = cx + ca * ux - sa * uy
                py = cy + sa * ux + ca * uy
                pick = np.argsort((px - cx) ** 2 + (py - cy) ** 2)[:k]
                x[b, idx] = px[pick] + rng.normal(0.0, 0.06 * s, size=k)
                y[b, idx] = py[pick] + rng.normal(0.0, 0.06 * s, size=k)
                t[b, idx] = new_ang + rng.normal(0.0, 0.08, size=k)
            else:
                ap = rng.uniform(0.0, 2.0 * np.pi, size=k)
                rp = np.sqrt(rng.random(k)) * rad
                x[b, idx] = cx + rp * np.cos(ap)
                y[b, idx] = cy + rp * np.sin(ap)
                t[b, idx] = new_ang + rng.normal(0.0, 0.35, size=k)

        elif r < 0.72:
            # Teleport 1-2 highest-energy colliding squares to the lowest-density spot
            k = 1 if rng.random() < 0.7 else 2
            bad = rng.choice(n, size=k, replace=False, p=w)
            # Sample 120 quick candidate points inside hex and pick farthest from squares
            pts = rng.uniform(-0.92, 0.92, size=(160, 2))
            ok = np.all(pts @ _NORMALS_NP.T <= APO * 0.96, axis=1)
            pts = pts[ok]
            if len(pts) >= k:
                d2 = (pts[:, None, 0] - x[b][None, :]) ** 2 + (pts[:, None, 1] - y[b][None, :]) ** 2
                clr = np.min(d2, axis=1)
                top_g = pts[np.argsort(-clr)[: max(k + 3, 5)]]
                pick = top_g[rng.choice(len(top_g), size=k, replace=False)]
                x[b, bad] = pick[:, 0] + rng.normal(0.0, 0.06 * s, size=k)
                y[b, bad] = pick[:, 1] + rng.normal(0.0, 0.06 * s, size=k)
                t[b, bad] = rng.choice(_WALL_ANGLES, size=k) + rng.normal(0.0, 0.10, size=k)

        elif r < 0.86:
            # Row/column slide along a colliding square's axis OR wall-strip re-pack
            anchor = int(rng.choice(n, p=w))
            if rng.random() < 0.55:
                ang = t[b, anchor] + (0.0 if rng.random() < 0.5 else np.pi / 2.0)
                ux, uy = np.cos(ang), np.sin(ang)
                vx, vy = -uy, ux
                perp = np.abs((x[b] - x[b, anchor]) * vx + (y[b] - y[b, anchor]) * vy)
                idx = np.where(perp < 0.65 * s)[0]
                if len(idx) >= 2:
                    shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.20, 0.65) * s
                    x[b, idx] += shift * ux
                    y[b, idx] += shift * uy
            else:
                # Coherently snap a local patch around anchor to a new wall orientation
                lo_k = min(4, max(2, n // 2))
                hi_k = max(lo_k, min(11, max(n // 2, 2)))
                k = int(rng.integers(lo_k, hi_k + 1))
                d2 = (x[b] - x[b, anchor]) ** 2 + (y[b] - y[b, anchor]) ** 2
                idx = np.argsort(d2)[:k]
                t[b, idx] = float(rng.choice(_WALL_ANGLES)) + rng.normal(0.0, 0.05, size=k)
                x[b, idx] += rng.normal(0.0, 0.08 * s, size=k)
                y[b, idx] += rng.normal(0.0, 0.08 * s, size=k)

        else:
            # Pure Langevin-only chain (will get GPU thermal melt right after!)
            sp = rng.uniform(0.01, 0.04 + 0.14 * tn) * s
            st = rng.uniform(0.01, 0.05 + 0.25 * tn)
            x[b] += rng.normal(0.0, sp, size=n)
            y[b] += rng.normal(0.0, sp, size=n)
            t[b] += rng.normal(0.0, st, size=n)

    x, y = _clamp_in_hex_batch(x, y, margin=0.95)
    q_prop[:, :n] = x
    q_prop[:, n:2 * n] = y
    q_prop[:, 2 * n:3 * n] = np.mod(t, np.pi / 2.0)
    return q_prop


def run_anneal(n, target_invs, sota_invs, chains, rounds, seed, polish_every=10, init_file=None, save_best_copy=None):
    import jax
    import jax.numpy as jnp

    print("JAX devices:", jax.devices(), flush=True)
    # Lazy imports AFTER JAX initializes GPU
    from hexpack.core import metrics
    from hexpack.gpu import _gpu_device, alm_polish_cpu_batch, gpu_alm_batch
    from hexpack.plot import draw
    from hunt_sota import (
        _ensure_imports,
        asym_vortex_seed,
        band_strip_seed,
        seed_drop_k,
        seed_insert_k,
        wall_frame_core_seed,
    )
    _ensure_imports()
    from hexpack.hop import lattice_seed, multidomain_seed, vortex_seed

    dev = _gpu_device()
    rng = np.random.default_rng(seed)
    t0 = time.time()

    old_s, old_z = _load(n)
    cur_saved_s = old_s
    if init_file and os.path.exists(init_file):
        di = json.load(open(init_file))
        seed_s, seed_z = float(di["s"]), np.array(di["z"], dtype=np.float64)
        cur_local_s = seed_s
        print(f"  [init-file] Seeding warm chains from {init_file} (1/s={1/seed_s:.6f})", flush=True)
    else:
        seed_s, seed_z = old_s, old_z
        cur_local_s = old_s
    s_target = 1.0 / target_invs

    print(
        f"=== FIXED-s PARALLEL TEMPERING ANNEALER n={n} | chains={chains} rounds={rounds} ===\n"
        f"  seed 1/s={1/seed_s if seed_s else 0:.6f} | overall best 1/s={1/old_s if old_s else 0:.6f} "
        f"| SOTA={sota_invs} | locked target 1/s={target_invs:.6f} (s={s_target:.8f})",
        flush=True,
    )

    langevin_melt, lbfgs_quench = make_fixed_s_kernels(n, melt_steps=130, quench_steps=200, memory_size=12, dtype=jnp.float32)

    # Geometric temperature ladder for Metropolis acceptance on quenched energy E
    # Coldest chains T ~ 1e-8 (greedy), hottest chains T ~ 3e-4 (freely cross barriers)
    temps_E = np.geomspace(1e-8, 3e-4, chains).astype(np.float64)
    temps_norm = np.linspace(0.0, 1.0, chains)  # normalized rung index in [0, 1]
    noise_ladder = np.geomspace(0.0006, 0.028, chains).astype(np.float32)

    # Initialize chains: 65% diverse perturbations of seed_z when init_file given (else 45%), rest fresh
    neighbors_big = [(k, _load(n + k)[1]) for k in (1, 2, 3) if _load(n + k)[1] is not None]
    neighbors_small = [(k, _load(n - k)[1]) for k in (1, 2) if n - k >= 1 and _load(n - k)[1] is not None]

    q0 = np.empty((chains, 3 * n), dtype=np.float64)
    warm_frac = 0.70 if init_file else 0.45
    n_warm = int(chains * warm_frac) if seed_z is not None else 0
    for b in range(chains):
        if b < n_warm:
            z = seed_z.copy()
            # Apply varying heat so warm chains span near-current to heavily melted
            heat = (b / max(n_warm - 1, 1)) ** 1.35
            if b > 0:
                z[:n] += rng.normal(0.0, (0.01 + 0.28 * heat) * s_target, size=n)
                z[n:2 * n] += rng.normal(0.0, (0.01 + 0.28 * heat) * s_target, size=n)
                z[2 * n:3 * n] += rng.normal(0.0, 0.02 + 0.50 * heat, size=n)
            q0[b] = z[:3 * n]
        else:
            r = (b - n_warm) % 8
            if r == 0:
                z = wall_frame_core_seed(n, rng)
            elif r == 1:
                z = asym_vortex_seed(n, rng)
            elif r == 2:
                z = band_strip_seed(n, rng)
            elif r == 3 and neighbors_big:
                kd, zb = neighbors_big[int(rng.integers(0, len(neighbors_big)))]
                z = seed_drop_k(zb, kd, rng, symmetric_c3=(kd == 3 and rng.random() < 0.4))
            elif r == 4 and neighbors_small:
                ka, zs = neighbors_small[int(rng.integers(0, len(neighbors_small)))]
                z = seed_insert_k(zs, ka, rng)
            elif r == 5:
                z = multidomain_seed(n, rng)
            elif r == 6:
                z = lattice_seed(n, rng)
            else:
                z = vortex_seed(n, rng) if rng.random() < 0.4 else np.concatenate([
                    rng.uniform(-0.8, 0.8, size=2 * n), rng.uniform(0.0, np.pi / 2, size=n), [s_target]
                ])
            q0[b] = z[:3 * n]

    q0[:, :n], q0[:, n:2 * n] = _clamp_in_hex_batch(q0[:, :n], q0[:, n:2 * n])
    # Shuffle initial assignments across temperature rungs (keep chain 0 = unperturbed old_z)
    perm = rng.permutation(chains - 1) + 1
    q0[1:] = q0[perm]

    # Initial melt + quench at locked s_target
    s_j = jax.device_put(jnp.float32(s_target), dev)
    ns_j = jax.device_put(jnp.asarray(noise_ladder, dtype=jnp.float32), dev)
    lr_j = jax.device_put(jnp.float32(0.015), dev)

    q_j = jax.device_put(jnp.asarray(q0, dtype=jnp.float32), dev)
    key = jax.random.PRNGKey(seed)
    key, km = jax.random.split(key)
    # Melt only chains 1..chains-1 initially, keep chain 0 intact
    q_m = langevin_melt(q_j, s_j, ns_j * jnp.asarray(0.5, dtype=jnp.float32), lr_j, km)
    q_m = q_m.at[0].set(q_j[0])
    q_j, e_j, mv_j, sq_e_j = lbfgs_quench(q_m, s_j)
    jax.block_until_ready(e_j)

    q_cur = np.asarray(q_j, dtype=np.float64)
    e_cur = np.asarray(e_j, dtype=np.float64)
    mv_cur = np.asarray(mv_j, dtype=np.float64)
    sq_e_cur = np.asarray(sq_e_j, dtype=np.float64)

    best_e = float(np.min(e_cur))
    best_mv = float(np.min(mv_cur))
    print(
        f"  [init] {time.time()-t0:.1f}s | min_E={best_e:.3e} min_viol={best_mv:.3e} | "
        f"E_p10={np.percentile(e_cur, 10):.3e} E_med={np.median(e_cur):.3e}",
        flush=True,
    )

    # Keep global archive of lowest-energy distinct packings seen across all rounds
    archive_e = []
    archive_q = []
    best_gpu_s = 0.0

    def unlock_and_polish(top_qs, label=""):
        nonlocal cur_saved_s, cur_local_s, best_gpu_s, s_target, s_j
        zs = np.hstack([top_qs, np.full((len(top_qs), 1), s_target, dtype=np.float64)])
        pol = gpu_alm_batch(zs, n, outer_iters=14, inner_steps=180, rho0=2e4)
        bs, bv, bz = pol[0]
        m = metrics(n, bs)
        gap = (m["hex_side"] - sota_invs) / sota_invs * 100.0 if sota_invs else 0.0
        print(
            f"  [unlock {label}] top4 1/s={[round(1/r[0], 6) for r in pol[:4]]} "
            f"| best 1/s={m['hex_side']:.6f} ({gap:+.4f}% vs SOTA)",
            flush=True,
        )
        # Always run exact SciPy CPU ALM whenever GPU ALM hits a new best (or on final),
        # since SciPy CPU ALM can gain another 0.0005-0.0012 in 1/s over GPU ALM!
        run_cpu = (bs > best_gpu_s + 2e-6) or (bs > cur_saved_s + 1e-11) or (label == "final")
        if bs > best_gpu_s:
            best_gpu_s = float(bs)
        if run_cpu:
            k_cpu = 8 if label == "final" else 4
            uniq, seen_b = [], set()
            for r in pol:
                bk = int(round(r[0] / 2e-6))
                if bk not in seen_b:
                    seen_b.add(bk)
                    uniq.append(r)
                if len(uniq) >= k_cpu:
                    break
            cpu_pol = alm_polish_cpu_batch(
                [r[2] for r in uniq], n, iters=20, rho0=5e4, maxiter=2000, max_workers=min(k_cpu, 8)
            )
            fin = sorted(cpu_pol + pol[:2], key=lambda r: -r[0])[0]
            bs, bv, bz = fin
            if save_best_copy and bs > cur_local_s + 1e-11:
                cur_local_s = float(bs)
                json.dump(
                    dict(n=n, s=float(bs), seed=int(seed), method="crystal_pt_anneal", z=[float(v) for v in bz]),
                    open(f"{save_best_copy}.json", "w"),
                )
                draw(np.array(bz, dtype=np.float64), n, f"{save_best_copy}.png", s=float(bs))
                mc = metrics(n, bs)
                print(f"  >>> UPDATED {save_best_copy}: 1/s={mc['hex_side']:.6f} ratio={mc['ratio']:.2%} viol={bv:.1e}", flush=True)
            if bs > cur_saved_s + 1e-11:
                cur_saved_s = float(bs)
                os.makedirs("results", exist_ok=True)
                json.dump(
                    dict(n=n, s=float(bs), seed=int(seed), method="fixed_s_pt_anneal", z=[float(v) for v in bz]),
                    open(f"results/{n}.json", "w"),
                )
                draw(np.array(bz, dtype=np.float64), n, f"results/{n}.png", s=float(bs))
                m2 = metrics(n, bs)
                tag = " *** NEW WORLD RECORD SOTA!! ***" if (sota_invs and m2["hex_side"] < sota_invs) else ""
                print(
                    f"  >>> SAVED OVERALL BEST n={n} s={bs:.8f} 1/s={m2['hex_side']:.6f} ratio={m2['ratio']:.2%} "
                    f"viol={bv:.1e}{tag}",
                    flush=True,
                )
                if m2["hex_side"] < 1.0 / s_target:
                    new_target = m2["hex_side"] - 0.0010
                    s_target = 1.0 / new_target
                    s_j = jax.device_put(jnp.float32(s_target), dev)
                    print(f"  >>> RATCHETED locked target to 1/s={new_target:.6f} (s={s_target:.8f})!", flush=True)

    for r in range(1, rounds + 1):
        tr0 = time.time()
        # Every 3rd round: run GPU Langevin thermal melt across ALL chains (great for crossing barriers)
        # Other rounds: surgical energy-directed cluster/ruin/teleport/slide proposals
        if r % 3 == 0:
            key, km = jax.random.split(key)
            q_in = jax.device_put(jnp.asarray(q_cur, dtype=jnp.float32), dev)
            q_m = langevin_melt(q_in, s_j, ns_j, lr_j, km)
            q_p, e_p, mv_p, sq_e_p = lbfgs_quench(q_m, s_j)
            mode_tag = "melt  "
        else:
            q_prop = propose_energy_moves(q_cur, sq_e_cur, n, s_target, temps_norm, rng)
            q_in = jax.device_put(jnp.asarray(q_prop, dtype=jnp.float32), dev)
            # Short gentle melt on hotter half before quenching
            key, km = jax.random.split(key)
            hot_noise = np.where(temps_norm > 0.45, noise_ladder * 0.45, 0.0).astype(np.float32)
            q_m = langevin_melt(
                q_in, s_j, jax.device_put(jnp.asarray(hot_noise, dtype=jnp.float32), dev),
                jax.device_put(jnp.float32(0.008), dev), km
            )
            q_p, e_p, mv_p, sq_e_p = lbfgs_quench(q_m, s_j)
            mode_tag = "energy"

        jax.block_until_ready(e_p)
        q_p_np = np.asarray(q_p, dtype=np.float64)
        e_p_np = np.asarray(e_p, dtype=np.float64)
        mv_p_np = np.asarray(mv_p, dtype=np.float64)
        sq_e_p_np = np.asarray(sq_e_p, dtype=np.float64)

        # Metropolis-Hastings acceptance per chain
        valid = np.isfinite(e_p_np) & (e_p_np >= 0.0)
        delta = e_p_np - e_cur
        # Clip exponent to avoid overflow
        accept_prob = np.where(delta <= 0.0, 1.0, np.exp(-np.clip(delta / temps_E, 0.0, 50.0)))
        accept = valid & (rng.random(chains) < accept_prob)
        q_cur[accept] = q_p_np[accept]
        e_cur[accept] = e_p_np[accept]
        mv_cur[accept] = mv_p_np[accept]
        sq_e_cur[accept] = sq_e_p_np[accept]

        # Record top 8 from this round in archive
        top_r = np.argsort(e_cur)[:8]
        for idx in top_r:
            archive_e.append(float(e_cur[idx]))
            archive_q.append(q_cur[idx].copy())

        # Parallel Tempering replica exchange between adjacent temperature rungs
        n_swaps = 0
        parity = r % 2
        for i in range(parity, chains - 1, 2):
            j = i + 1
            d_beta = (1.0 / temps_E[i]) - (1.0 / temps_E[j])
            d_e = e_cur[i] - e_cur[j]
            log_p = d_beta * d_e
            if log_p >= 0.0 or rng.random() < np.exp(max(log_p, -50.0)):
                q_cur[i], q_cur[j] = q_cur[j].copy(), q_cur[i].copy()
                e_cur[i], e_cur[j] = e_cur[j], e_cur[i]
                mv_cur[i], mv_cur[j] = mv_cur[j], mv_cur[i]
                sq_e_cur[i], sq_e_cur[j] = sq_e_cur[j].copy(), sq_e_cur[i].copy()
                n_swaps += 1

        # Periodically replace dead/worst top-5% hot chains with fresh random/structural restarts
        if r % 6 == 0:
            n_reset = max(chains // 25, 16)
            worst = np.argsort(-e_cur)[:n_reset]
            for idx in worst:
                z_new = wall_frame_core_seed(n, rng) if rng.random() < 0.4 else (
                    asym_vortex_seed(n, rng) if rng.random() < 0.5 else band_strip_seed(n, rng)
                )
                q_cur[idx] = z_new[:3 * n]
                e_cur[idx] = 1.0

        cur_min_e = float(np.min(e_cur))
        cur_min_mv = float(np.min(mv_cur))
        improved_e = cur_min_e < best_e * 0.995
        if cur_min_e < best_e:
            best_e = cur_min_e
        if cur_min_mv < best_mv:
            best_mv = cur_min_mv

        print(
            f"  [rd {r:2d}/{rounds} {mode_tag}] {time.time()-tr0:.1f}s (tot {time.time()-t0:.0f}s) | "
            f"min_E={cur_min_e:.3e} min_viol={cur_min_mv:.3e} | acc={accept.mean()*100:4.1f}% swaps={n_swaps:4d} | "
            f"top4_mv={[round(float(x), 5) for x in np.sort(mv_cur)[:4]]}",
            flush=True,
        )

        # Unlock s and polish in float64 periodically OR whenever near-zero violation is achieved!
        if cur_min_mv < 6e-4 or (r % polish_every == 0) or (improved_e and cur_min_mv < 1.5e-3):
            # Deduplicate lowest-energy chains by E bucket
            ord_all = np.argsort(e_cur)
            picked = []
            seen = set()
            for idx in ord_all:
                b = int(round(e_cur[idx] / 1e-8))
                if b not in seen:
                    seen.add(b)
                    picked.append(q_cur[idx])
                if len(picked) >= 32:
                    break
            unlock_and_polish(np.stack(picked, axis=0), label=f"rd{r}")

    # Final unlock across best archived + current states
    if archive_e:
        all_e = np.concatenate([e_cur, np.array(archive_e)])
        all_q = np.vstack([q_cur, np.stack(archive_q, axis=0)])
        ord_f = np.argsort(all_e)
        picked, seen = [], set()
        for idx in ord_f:
            b = int(round(all_e[idx] / 1e-8))
            if b not in seen:
                seen.add(b)
                picked.append(all_q[idx])
            if len(picked) >= 64:
                break
        unlock_and_polish(np.stack(picked, axis=0), label="final")

    m = metrics(n, cur_saved_s)
    print(
        f"=== ANNEAL COMPLETE n={n} in {time.time()-t0:.1f}s | best 1/s={m['hex_side']:.6f} "
        f"(ratio={m['ratio']:.2%}) | SOTA={sota_invs} ===",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int)
    p.add_argument("--target-invs", type=float, default=4.5285, help="Locked target 1/s (strictly below SOTA)")
    p.add_argument("--sota", type=float, default=4.52942, help="Current SOTA 1/s to beat")
    p.add_argument("--chains", type=int, default=2048, help="Parallel tempering chains on GPU")
    p.add_argument("--rounds", type=int, default=45, help="Parallel tempering + quench rounds")
    p.add_argument("--polish-every", type=int, default=9, help="Unlock & float64 ALM check interval")
    p.add_argument("--init-file", type=str, default=None, help="Optional JSON file to seed warm chains from")
    p.add_argument("--save-copy", type=str, default=None, help="Optional path prefix to save best local copy")
    p.add_argument("--seed", type=int, default=451234)
    args = p.parse_args()

    run_anneal(
        n=args.n,
        target_invs=args.target_invs,
        sota_invs=args.sota,
        chains=args.chains,
        rounds=args.rounds,
        seed=args.seed,
        polish_every=args.polish_every,
        init_file=args.init_file,
        save_best_copy=args.save_copy,
    )
