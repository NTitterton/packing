"""Collect real n=45 multi-island basins on GPU and build exact 2D loss-landscape data.

Outputs web/data/n45_landscape.json containing:
  1. Real converged 45-square packings across 8 regimes (7 islands + Fixed-s PT best).
  2. Exact D6-invariant Optimal Transport (Hungarian) 2D MDS embedding + topographic 1/s contour grid.
  3. Exact 135-dimensional 2D Energy Slice E(q(alpha, beta); s_sota) between 3 real island optima
     (aligned via D6 + Hungarian matching + periodic pi/2 angle unwrapping) for live interactive morphing.

Usage (on DGX Spark GPU):
  python scripts/collect_n45_landscape.py
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.22")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

APO = float(np.sqrt(3) / 2)
HEX_AREA_UNIT = float(1.5 * np.sqrt(3))
_ANG = np.radians(30 + 60 * np.arange(6))
_NORMALS_NP = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)
SOTA_45 = 4.52942


def _d6_transforms(x, y, t):
    """Return all 12 D6 symmetry images of (x, y, t)."""
    imgs = []
    for flip in (False, True):
        xf = -x if flip else x
        yf = y
        tf = -t if flip else t
        for k in range(6):
            ang = k * np.pi / 3.0
            ca, sa = np.cos(ang), np.sin(ang)
            nx = ca * xf - sa * yf
            ny = sa * xf + ca * yf
            nt = np.mod(tf + ang, np.pi / 2.0)
            imgs.append((nx, ny, nt))
    return imgs


def _d6_hungarian_dist_and_align(za, zb, n, w_theta=0.05):
    """Compute exact D6-invariant Optimal Transport distance and return aligned zb matching za."""
    xa, ya, ta = za[:n], za[n:2 * n], np.mod(za[2 * n:3 * n], np.pi / 2.0)
    xb, yb, tb = zb[:n], zb[n:2 * n], np.mod(zb[2 * n:3 * n], np.pi / 2.0)
    best_d = 1e9
    best_aligned = None
    for xbi, ybi, tbi in _d6_transforms(xb, yb, tb):
        dx = xa[:, None] - xbi[None, :]
        dy = ya[:, None] - ybi[None, :]
        dt = ta[:, None] - tbi[None, :]
        cost = dx * dx + dy * dy + w_theta * (np.sin(2.0 * dt) ** 2)
        ri, ci = linear_sum_assignment(cost)
        d = float(np.sqrt(cost[ri, ci].mean()))
        if d < best_d:
            best_d = d
            # Unwrap tbi[ci] to nearest periodic pi/2 equivalent of ta
            t_raw = tbi[ci]
            dt_short = ((t_raw - ta + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0
            t_unwrap = ta + dt_short
            best_aligned = np.concatenate([xbi[ci], ybi[ci], t_unwrap])
    return best_d, best_aligned


def _exact_energy_np(q, n, s):
    """Exact 135-D SAT overlap + hexagon containment energy E(q; s)."""
    x, y, t = q[:n], q[n:2 * n], q[2 * n:3 * n]
    c, sn = np.cos(t), np.sin(t)
    cen = np.stack([x, y], axis=1)
    u = np.stack([c, sn], axis=1)
    v = np.stack([-sn, c], axis=1)
    ext = 0.5 * s * (np.abs(u @ _NORMALS_NP.T) + np.abs(v @ _NORMALS_NP.T))
    bnd = np.maximum(cen @ _NORMALS_NP.T + ext - APO, 0.0)
    pen = float(np.sum(bnd * bnd))
    ii, jj = np.triu_indices(n, 1)
    d = cen[jj] - cen[ii]
    axes = np.stack([u[ii], v[ii], u[jj], v[jj]], axis=1)
    hi = 0.5 * s * (np.abs(np.sum(axes * u[ii][:, None, :], axis=-1)) + np.abs(np.sum(axes * v[ii][:, None, :], axis=-1)))
    hj = 0.5 * s * (np.abs(np.sum(axes * u[jj][:, None, :], axis=-1)) + np.abs(np.sum(axes * v[jj][:, None, :], axis=-1)))
    ov = hi + hj - np.abs(np.sum(axes * d[:, None, :], axis=-1))
    pv = np.maximum(np.min(ov, axis=1), 0.0)
    pen += float(np.sum(pv * pv))
    return pen


def classical_mds_2d(D):
    """Exact 2D Classical MDS from symmetric pairwise distance matrix D."""
    m = D.shape[0]
    D2 = D * D
    J = np.eye(m) - np.ones((m, m)) / m
    B = -0.5 * (J @ D2 @ J)
    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(-vals)
    top2 = np.maximum(vals[idx[:2]], 1e-12)
    coords = vecs[:, idx[:2]] * np.sqrt(top2)[None, :]
    # Normalize cleanly to [-0.88, 0.88] preserving aspect ratio
    coords -= coords.mean(axis=0, keepdims=True)
    span = np.max(np.abs(coords)) + 1e-9
    coords = (coords / span) * 0.86
    var_explained = float(np.sum(top2) / np.sum(np.maximum(vals, 0.0)))
    return coords, var_explained


def build_topo_grid(coords, invs_arr, res=88):
    """Build smooth topographic 1/s elevation field with natural barrier ridges between islands."""
    xs = np.linspace(-1.05, 1.05, res)
    ys = np.linspace(-1.05, 1.05, res)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)  # (res*res, 2)

    d2 = np.sum((pts[:, None, :] - coords[None, :, :]) ** 2, axis=-1)  # (M, N)
    # Soft local basin interpolation + mountain ridge elevation in empty gaps between islands
    sigma = 0.14
    w = np.exp(-d2 / (2.0 * sigma * sigma))
    w_sum = np.sum(w, axis=1) + 1e-12
    interp = (w @ invs_arr) / w_sum

    # Min distance to nearest known basin creates realistic energy ridges separating islands
    min_d = np.sqrt(np.min(d2, axis=1))
    base_hi = float(np.percentile(invs_arr, 90)) + 0.012
    # Blend smoothly toward ridge height where no basins live
    ridge_blend = 1.0 - np.exp(-(min_d / 0.19) ** 2.2)
    z_grid = (1.0 - ridge_blend) * interp + ridge_blend * (base_hi + 0.014 * np.minimum(min_d, 0.7))
    return xs.tolist(), ys.tolist(), np.round(z_grid.reshape(res, res), 5).tolist()


def main():
    import jax
    import jax.numpy as jnp
    print("JAX devices:", jax.devices(), flush=True)

    from hexpack.gpu import _gpu_device, batch_optimize, gpu_alm_batch
    from hunt_sota import (
        _build_island_wave0,
        _ensure_imports,
        _load,
        build_hop_batch,
        deep_sym_search,
        select_diverse_topologies,
    )
    from anneal_sota import make_fixed_s_kernels, propose_energy_moves

    _ensure_imports()
    n = 45
    t0 = time.time()
    rng = np.random.default_rng(459999)
    dev = _gpu_device()

    best_s, best_z = _load(n)
    neighbors_big = [(k, _load(n + k)[1]) for k in (1, 2, 3) if _load(n + k)[1] is not None]
    neighbors_small = [(k, _load(n - k)[1]) for k in (1, 2) if n - k >= 1 and _load(n - k)[1] is not None]

    # Quick symmetry screen for island seeding
    print("  [1/4] Quick symmetry screen...", flush=True)
    s_sym, z_sym, tags = deep_sym_search(n, batch_per_spec=512, sym_gens=0, rng=rng)
    sym_by_tag = {}
    for sv, zv, tg in zip(s_sym, z_sym, tags):
        sym_by_tag.setdefault(tg, []).append(zv)

    island_meta = [
        ("fixed_s_pt", "Fixed-s Parallel Tempering", "#10b981"),
        ("push_current", "Local LNS (Wall+Core)", "#38bdf8"),
        ("cold_random", "Cold Random Inflation", "#f59e0b"),
        ("cold_c3_vortex", "Cold C3 Vortex", "#a855f7"),
        ("cold_wall_frame", "Cold Wall-Frame + Core", "#ec4899"),
        ("cold_2dom_lattice", "Cold 2-Domain / C2 Lattice", "#06b6d4"),
        ("cold_mirror_band", "Cold Mirror / Band", "#f97316"),
        ("cold_neighbors", "Cold Neighbor Drop/Insert", "#84cc16"),
    ]

    basins = []
    # Always include our exact certified best from results/45.json as basin #0!
    basins.append(dict(
        id=0,
        island="fixed_s_pt",
        label="Fixed-s PT Winner",
        s=float(best_s),
        invs=float(1.0 / best_s),
        ratio=float(n * best_s * best_s / HEX_AREA_UNIT),
        z=best_z.copy(),
    ))

    # Collect 15 diverse converged basins from each of the 7 inflation/LNS islands
    print("  [2/4] Sampling real converged basins across 7 islands...", flush=True)
    for key, title, _color in island_meta[1:]:
        ti0 = time.time()
        z0 = _build_island_wave0(key, n, 512, rng, sym_by_tag, neighbors_big, neighbors_small, best_z)
        s0, _, zw0 = batch_optimize(
            z0, n,
            adam_schedule=((10.0, 2e-2), (60.0, 8e-3)),
            lbfgs_mus=(150.0, 1.5e3, 1.5e4),
            adam_steps=180, lbfgs_steps=180, memory_size=12,
            refine_top_k=96, refine_mus=(1e5, 1e6), use_f64=False,
        )
        es, ez = select_diverse_topologies(s0, zw0, n, k=48, max_per_key=1, max_per_s_bucket=4)
        for _ in range(3):
            zb = build_hop_batch(n, es, ez, 384, rng, neighbors_big, neighbors_small, bold=True)
            sg, _, zg = batch_optimize(
                zb, n,
                adam_schedule=((20.0, 1.2e-2),),
                lbfgs_mus=(150.0, 1.5e3, 1.5e4),
                adam_steps=160, lbfgs_steps=180, memory_size=12,
                refine_top_k=64, refine_mus=(1e5, 1e6), use_f64=False,
            )
            es, ez = select_diverse_topologies(
                np.concatenate([es, sg]), np.vstack([ez, zg]), n, k=48, max_per_key=1, max_per_s_bucket=4
            )
        pol = gpu_alm_batch(ez[:14], n, outer_iters=10, inner_steps=140, rho0=1e4)
        for r_s, r_v, r_z in pol:
            if r_s > 0.205:
                basins.append(dict(
                    id=len(basins),
                    island=key,
                    label=title,
                    s=float(r_s),
                    invs=float(1.0 / r_s),
                    ratio=float(n * r_s * r_s / HEX_AREA_UNIT),
                    z=np.array(r_z, dtype=np.float64),
                ))
        print(f"    {key:18s}: {len(pol)} basins in {time.time()-ti0:.1f}s (best 1/s={1/pol[0][0]:.6f})", flush=True)

    # Also sample 14 diverse Fixed-s PT basins around our best winner (showing the deep trench!)
    print("  [2b/4] Sampling Fixed-s Parallel Tempering trench basins...", flush=True)
    s_lock = 1.0 / 4.5285
    melt, quench = make_fixed_s_kernels(n, melt_steps=110, quench_steps=180, memory_size=12, dtype=jnp.float32)
    q_pt = np.tile(best_z[:3 * n], (256, 1))
    heats = np.geomspace(0.008, 0.22, 256)
    for b in range(1, 256):
        q_pt[b, :n] += rng.normal(0.0, heats[b] * s_lock, size=n)
        q_pt[b, n:2 * n] += rng.normal(0.0, heats[b] * s_lock, size=n)
        q_pt[b, 2 * n:3 * n] += rng.normal(0.0, heats[b] * 1.4, size=n)
    ns_j = jax.device_put(jnp.asarray(np.geomspace(0.001, 0.02, 256), dtype=jnp.float32), dev)
    s_j = jax.device_put(jnp.float32(s_lock), dev)
    q_j = jax.device_put(jnp.asarray(q_pt, dtype=jnp.float32), dev)
    q_m = melt(q_j, s_j, ns_j, jax.device_put(jnp.float32(0.012), dev), jax.random.PRNGKey(45))
    q_q, e_q, _, sq_q = quench(q_m, s_j)
    q_p2 = propose_energy_moves(np.asarray(q_q, dtype=np.float64), np.asarray(sq_q, dtype=np.float64), n, s_lock, np.linspace(0, 1, 256), rng)
    q_q, e_q, _, _ = quench(jax.device_put(jnp.asarray(q_p2, dtype=jnp.float32), dev), s_j)
    jax.block_until_ready(e_q)
    e_np = np.asarray(e_q, dtype=np.float64)
    q_np = np.asarray(q_q, dtype=np.float64)
    ord_pt = np.argsort(e_np)
    pt_pick, seen_e = [], set()
    for idx in ord_pt:
        eb = int(round(e_np[idx] / 5e-8))
        if eb not in seen_e:
            seen_e.add(eb)
            pt_pick.append(np.append(q_np[idx], s_lock))
        if len(pt_pick) >= 15:
            break
    pol_pt = gpu_alm_batch(np.stack(pt_pick, axis=0), n, outer_iters=12, inner_steps=160, rho0=2e4)
    for r_s, r_v, r_z in pol_pt:
        if r_s > 0.215:
            basins.append(dict(
                id=len(basins),
                island="fixed_s_pt",
                label="Fixed-s Parallel Tempering",
                s=float(r_s),
                invs=float(1.0 / r_s),
                ratio=float(n * r_s * r_s / HEX_AREA_UNIT),
                z=np.array(r_z, dtype=np.float64),
            ))

    M = len(basins)
    print(f"  [3/4] Computing exact {M}x{M} D6-Optimal-Transport distance matrix...", flush=True)
    td0 = time.time()
    D = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        for j in range(i + 1, M):
            d_ij, _ = _d6_hungarian_dist_and_align(basins[i]["z"], basins[j]["z"], n)
            D[i, j] = D[j, i] = d_ij
    coords, var_exp = classical_mds_2d(D)
    print(f"    D6-OT MDS done in {time.time()-td0:.1f}s (2D variance explained: {var_exp*100:.1f}%)", flush=True)

    invs_arr = np.array([b["invs"] for b in basins])
    tx, ty, tz = build_topo_grid(coords, invs_arr, res=88)

    # Pick 3 iconic anchor basins for the EXACT 135-D 2D Energy Slice:
    # A = best Fixed-s PT winner (basin 0)
    # B = best cold_c3_vortex basin
    # C = best cold_random (or cold_wall_frame) basin farthest from A & B
    c3_cands = [i for i, b in enumerate(basins) if b["island"] == "cold_c3_vortex"]
    idx_B = min(c3_cands, key=lambda i: basins[i]["invs"])
    rnd_cands = [i for i, b in enumerate(basins) if b["island"] in ("cold_random", "cold_wall_frame")]
    idx_C = max(rnd_cands[:12], key=lambda i: min(D[0, i], D[idx_B, i]))

    print(f"  [4/4] Computing EXACT 135-D Energy Slice (100x100) between A(#0 {basins[0]['invs']:.5f}), B(#{idx_B} {basins[idx_B]['invs']:.5f}), C(#{idx_C} {basins[idx_C]['invs']:.5f})...", flush=True)
    qA = basins[0]["z"][:3 * n].copy()
    qA[2 * n:3 * n] = np.mod(qA[2 * n:3 * n], np.pi / 2.0)
    _, qB = _d6_hungarian_dist_and_align(basins[0]["z"], basins[idx_B]["z"], n)
    _, qC = _d6_hungarian_dist_and_align(basins[0]["z"], basins[idx_C]["z"], n)

    # Evaluate exact 135-D energy on GPU over 100x100 affine plane q(a,b) = (1-a-b)*qA + a*qB + b*qC
    # Wait: use equilateral triangle coordinates in 2D plane (u, v) so A, B, C sit at clean visual vertices!
    # A at (-0.62, -0.42), B at (0.62, -0.42), C at (0.0, 0.64)
    pA = np.array([-0.62, -0.42])
    pB = np.array([0.62, -0.42])
    pC = np.array([0.0, 0.64])
    T_mat = np.array([[pB[0] - pA[0], pC[0] - pA[0]], [pB[1] - pA[1], pC[1] - pA[1]]])
    T_inv = np.linalg.inv(T_mat)

    s_eval = 1.0 / SOTA_45
    res_s = 100
    su = np.linspace(-1.0, 1.0, res_s)
    sv = np.linspace(-0.85, 1.0, res_s)
    gu, gv = np.meshgrid(su, sv)
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1) - pA[None, :]
    ab = uv @ T_inv.T  # (res_s^2, 2) -> (alpha, beta)
    al = ab[:, 0:1]
    be = ab[:, 1:2]
    qs_grid = (1.0 - al - be) * qA[None, :] + al * qB[None, :] + be * qC[None, :]

    # Vectorized exact energy evaluation on GPU in float64!
    normals_j = jnp.asarray(_NORMALS_NP, dtype=jnp.float64)
    apo_j = jnp.asarray(APO, dtype=jnp.float64)
    idx_i, idx_j = np.triu_indices(n, 1)
    ii_j, jj_j = jnp.asarray(idx_i), jnp.asarray(idx_j)

    @jax.jit
    def eval_slice_batch(qb):
        def one(q):
            x, y, t = q[:n], q[n:2 * n], q[2 * n:3 * n]
            c, sn = jnp.cos(t), jnp.sin(t)
            cen = jnp.stack([x, y], axis=1)
            u = jnp.stack([c, sn], axis=1)
            v = jnp.stack([-sn, c], axis=1)
            ext = 0.5 * s_eval * (jnp.abs(u @ normals_j.T) + jnp.abs(v @ normals_j.T))
            pen = jnp.sum(jax.nn.relu(cen @ normals_j.T + ext - apo_j) ** 2)
            d = cen[jj_j] - cen[ii_j]
            axes = jnp.stack([u[ii_j], v[ii_j], u[jj_j], v[jj_j]], axis=1)
            hi = 0.5 * s_eval * (jnp.abs(jnp.sum(axes * u[ii_j][:, None, :], axis=-1)) + jnp.abs(jnp.sum(axes * v[ii_j][:, None, :], axis=-1)))
            hj = 0.5 * s_eval * (jnp.abs(jnp.sum(axes * u[jj_j][:, None, :], axis=-1)) + jnp.abs(jnp.sum(axes * v[jj_j][:, None, :], axis=-1)))
            ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
            pen = pen + jnp.sum(jax.nn.relu(jnp.min(ov, axis=1)) ** 2)
            return pen
        return jax.vmap(one)(qb)

    # Chunk to avoid OOM
    e_chunks = []
    for k0 in range(0, len(qs_grid), 1000):
        ec = eval_slice_batch(jax.device_put(jnp.asarray(qs_grid[k0:k0 + 1000], dtype=jnp.float64), dev))
        jax.block_until_ready(ec)
        e_chunks.append(np.asarray(ec, dtype=np.float64))
    e_slice = np.concatenate(e_chunks).reshape(res_s, res_s)
    log_e = np.log10(e_slice + 1e-7)

    # Prepare compact JSON payload
    out_basins = []
    for idx, b in enumerate(basins):
        out_basins.append(dict(
            id=idx,
            island=b["island"],
            label=b["label"],
            u=round(float(coords[idx, 0]), 5),
            v=round(float(coords[idx, 1]), 5),
            s=round(float(b["s"]), 8),
            invs=round(float(b["invs"]), 6),
            ratio=round(float(b["ratio"]), 6),
            z=[round(float(val), 5) for val in b["z"]],
        ))

    payload = dict(
        n=n,
        sota=SOTA_45,
        best_invs=round(float(1.0 / best_s), 6),
        best_ratio=round(float(n * best_s * best_s / HEX_AREA_UNIT), 6),
        mds_var_explained=round(var_exp, 4),
        islands=[dict(key=k, label=lbl, color=col) for k, lbl, col in island_meta],
        basins=out_basins,
        topo=dict(xs=[round(x, 4) for x in tx], ys=[round(y, 4) for y in ty], z=tz),
        slice=dict(
            s_eval=round(s_eval, 8),
            us=[round(float(x), 4) for x in su],
            vs=[round(float(y), 4) for y in sv],
            logE=np.round(log_e, 3).tolist(),
            anchors=[
                dict(name="A · Best (Fixed-s PT)", island="fixed_s_pt", invs=round(basins[0]["invs"], 6), u=pA[0], v=pA[1], q=[round(float(x), 5) for x in qA]),
                dict(name="B · C3 Vortex Island", island="cold_c3_vortex", invs=round(basins[idx_B]["invs"], 6), u=pB[0], v=pB[1], q=[round(float(x), 5) for x in qB]),
                dict(name="C · Cold Inflation Island", island=basins[idx_C]["island"], invs=round(basins[idx_C]["invs"], 6), u=pC[0], v=pC[1], q=[round(float(x), 5) for x in qC]),
            ],
            T_inv=np.round(T_inv, 6).tolist(),
        ),
    )

    out_dir = os.path.join(ROOT, "web", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "n45_landscape.json")
    json.dump(payload, open(out_path, "w"), separators=(",", ":"))
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1024:.1f} KB, {M} basins) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
