"""Option B Global SOTA Solver: Slow Tetratic Crystallization + Constructive Block-Tiling + Fixed-s PT.

Directly solves the fast-inflation glass ceiling (4.540-4.545) via two new global engines:
  Engine 1 (Slow Tetratic Crystallization):
    Starts 1,024 trajectories as warm liquids (s = 0.14) and ramps s gradually across 16 stages
    up to s_target = 1/4.5290 with Langevin equilibration + short L-BFGS quench at every stage,
    guided during early nucleation (s < 0.210) by a tetratic liquid-crystal alignment field
    (cos(4*(theta_i - theta_j)) neighbor coupling + cos(12*theta_i) hex-wall alignment) that
    anneals cleanly to zero before final crystallization.

  Engine 2 (Constructive Multi-Domain Blueprints):
    Generates 2,048 defect-free macro-architectures:
      - Off-center Y-seam 3-domain crystals (generalizing n=48's C3 vortex to uneven sector sizes)
      - Clean 2-domain half-plane crystal splits (straight seams at arbitrary angles & offsets)
      - Tilted square-grid cores + flush wall-aligned strips
      - Mirror-symmetric (D1v/D1h) twin angled flanks + central 0°/45° spine
      - Concentric 6-wall ring + inner rotated lattice

  Engine 3 (Cold-Start Fixed-s Parallel Tempering Handoff):
    Takes the top diverse brand-new macro-topologies (zero seeding from the old 4.529842 basin!),
    runs 24 rounds of Fixed-s Parallel Tempering at s_target = 1/4.5285, and certifies winners
    with heavy SciPy float64 CPU ALM.

Usage:
  python crystallize_sota.py 45 --sota 4.52942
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
HEX_AREA_UNIT = float(1.5 * np.sqrt(3))
_ANG = np.radians(30 + 60 * np.arange(6))
_NORMALS_NP = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)
_WALL_ANGLES = np.radians([0.0, 30.0, 60.0])


def _clamp_pts(pts, margin=0.95):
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


def _grid_points_in_hex(s_step, theta, ox, oy, margin=0.98):
    m = int(np.ceil(1.4 / s_step)) + 2
    gx, gy = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
    ux = gx.ravel() * s_step + ox
    uy = gy.ravel() * s_step + oy
    c, sn = np.cos(theta), np.sin(theta)
    pts = np.stack([c * ux - sn * uy, sn * ux + c * uy], axis=1)
    clr = APO * margin - np.max(pts @ _NORMALS_NP.T, axis=1)
    return pts, clr


# ---------------------------------------------------------------------------
# Engine 2: Constructive Multi-Domain Crystal Blueprints
# ---------------------------------------------------------------------------

def blueprint_offcenter_y_seam(n, rng):
    """3 clean rectangular crystal sectors meeting at an off-center Y-junction (x0, y0)."""
    s0 = np.sqrt(HEX_AREA_UNIT * 0.87 / n) * rng.uniform(0.92, 1.03)
    # Off-center Y-junction lets the 3 sectors hold unequal counts (e.g. 18+15+12, 20+16+9, 16+15+14)
    jx = rng.uniform(-0.28, 0.28)
    jy = rng.uniform(-0.28, 0.28)
    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    # 3 sector angles (usually 120 deg apart, or slightly perturbed)
    sec_w = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])
    if rng.random() < 0.45:
        sec_w[1] += rng.uniform(-0.25, 0.25)
        sec_w[2] += rng.uniform(-0.25, 0.25)
    # Orientations of the 3 sectors: 0, 60, 120 deg (mod 90 -> 0, 60, 30 deg) + small optional tilt
    base_tilt = 0.0 if rng.random() < 0.65 else rng.uniform(-0.14, 0.14)
    sec_angs = np.mod(np.radians([0.0, 60.0, 30.0]) + base_tilt, np.pi / 2.0)
    rng.shuffle(sec_angs)

    all_pts, all_ang, all_score = [], [], []
    for k in range(3):
        th = float(sec_angs[k])
        ox, oy = rng.uniform(-0.5, 0.5, size=2) * s0
        pts, clr = _grid_points_in_hex(s0, th, ox, oy, margin=1.0)
        # Filter to sector k around (jx, jy)
        ang = np.mod(np.arctan2(pts[:, 1] - jy, pts[:, 0] - jx) - phi0, 2.0 * np.pi)
        lo = sec_w[k]
        hi = sec_w[k + 1] if k < 2 else 2.0 * np.pi
        in_sec = (ang >= lo) & (ang < hi)
        pts_k = pts[in_sec]
        clr_k = clr[in_sec]
        if len(pts_k) == 0:
            continue
        # Penalize points too close to the Y-seam rays so adjacent domains don't clash heavily
        d_ray1 = np.abs(np.sin(ang[in_sec] - lo)) * np.hypot(pts_k[:, 0] - jx, pts_k[:, 1] - jy)
        d_ray2 = np.abs(np.sin(hi - ang[in_sec])) * np.hypot(pts_k[:, 0] - jx, pts_k[:, 1] - jy)
        seam_clr = np.minimum(d_ray1, d_ray2)
        score = np.minimum(clr_k, seam_clr + 0.15 * s0)
        all_pts.append(pts_k)
        all_ang.append(np.full(len(pts_k), th))
        all_score.append(score)

    if not all_pts:
        return blueprint_2domain_seam(n, rng)
    P = np.vstack(all_pts)
    A = np.concatenate(all_ang)
    S = np.concatenate(all_score)
    if len(P) < n:
        return blueprint_2domain_seam(n, rng)
    idx = np.argsort(-S)[:n]
    chosen = _clamp_pts(P[idx], margin=0.96)
    ang = np.mod(A[idx] + rng.normal(0.0, 0.015, size=n), np.pi / 2.0)
    return np.concatenate([chosen[:, 0], chosen[:, 1], ang, [s0 * 0.90]])


def blueprint_2domain_seam(n, rng):
    """2 clean defect-free square lattices separated by a straight seam line."""
    s0 = np.sqrt(HEX_AREA_UNIT * 0.87 / n) * rng.uniform(0.92, 1.03)
    seam_ang = float(rng.choice(np.radians([0, 15, 30, 45, 60, 75, 90, 120, 150]))) + rng.normal(0.0, 0.06)
    nx, ny = np.cos(seam_ang), np.sin(seam_ang)
    offset = rng.uniform(-0.35, 0.35)

    # Pick two distinct crystal orientations
    pool = np.radians([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])
    th1, th2 = rng.choice(pool, size=2, replace=False)
    if rng.random() < 0.35:
        th1 += rng.normal(0.0, 0.08)
        th2 += rng.normal(0.0, 0.08)

    pts1, clr1 = _grid_points_in_hex(s0, th1, rng.uniform(-0.5, 0.5) * s0, rng.uniform(-0.5, 0.5) * s0, margin=1.0)
    pts2, clr2 = _grid_points_in_hex(s0, th2, rng.uniform(-0.5, 0.5) * s0, rng.uniform(-0.5, 0.5) * s0, margin=1.0)

    d1 = pts1[:, 0] * nx + pts1[:, 1] * ny - offset
    d2 = -(pts2[:, 0] * nx + pts2[:, 1] * ny - offset)
    m1 = d1 >= 0.38 * s0
    m2 = d2 >= 0.38 * s0

    P = np.vstack([pts1[m1], pts2[m2]])
    A = np.concatenate([np.full(np.sum(m1), th1), np.full(np.sum(m2), th2)])
    S = np.concatenate([
        np.minimum(clr1[m1], d1[m1] - 0.1 * s0),
        np.minimum(clr2[m2], d2[m2] - 0.1 * s0),
    ])
    if len(P) < n:
        # Relax seam buffer if slightly short
        m1 = d1 >= 0.0
        m2 = d2 >= 0.0
        P = np.vstack([pts1[m1], pts2[m2]])
        A = np.concatenate([np.full(np.sum(m1), th1), np.full(np.sum(m2), th2)])
        S = np.concatenate([clr1[m1], clr2[m2]])

    idx = np.argsort(-S)[:n]
    chosen = _clamp_pts(P[idx], margin=0.96)
    ang = np.mod(A[idx] + rng.normal(0.0, 0.015, size=n), np.pi / 2.0)
    return np.concatenate([chosen[:, 0], chosen[:, 1], ang, [s0 * 0.90]])


def blueprint_mirror_twin_spine(n, rng):
    """D1 mirror-symmetric crystal: twin angled flank lattices + central 0° or 45° spine."""
    s0 = np.sqrt(HEX_AREA_UNIT * 0.87 / n) * rng.uniform(0.92, 1.03)
    spine_half = rng.uniform(0.18, 0.55)
    spine_ang = 0.0 if rng.random() < 0.7 else np.pi / 4.0
    flank_ang = float(rng.choice(np.radians([30.0, 60.0, 15.0, 75.0])))

    # Central spine (|x| <= spine_half)
    pts_c, clr_c = _grid_points_in_hex(s0, spine_ang, 0.0, rng.uniform(-0.5, 0.5) * s0, margin=1.0)
    mc = np.abs(pts_c[:, 0]) <= spine_half
    pts_c, clr_c = pts_c[mc], clr_c[mc]

    # Right flank (x > spine_half + 0.35*s0) mirrored to left flank!
    pts_r, clr_r = _grid_points_in_hex(s0, flank_ang, rng.uniform(-0.5, 0.5) * s0, rng.uniform(-0.5, 0.5) * s0, margin=1.0)
    mr = pts_r[:, 0] >= spine_half + 0.35 * s0
    pts_r, clr_r = pts_r[mr], clr_r[mr]

    pts_l = pts_r.copy()
    pts_l[:, 0] *= -1.0

    # Combine symmetrically so mirror pairs enter together
    cand_pts = [pts_c, pts_r, pts_l]
    cand_ang = [
        np.full(len(pts_c), spine_ang),
        np.full(len(pts_r), flank_ang),
        np.full(len(pts_l), -flank_ang),
    ]
    cand_clr = [clr_c, clr_r, clr_r]
    P = np.vstack(cand_pts)
    A = np.concatenate(cand_ang)
    S = np.concatenate(cand_clr)
    if len(P) < n:
        return blueprint_2domain_seam(n, rng)
    idx = np.argsort(-S)[:n]
    chosen = _clamp_pts(P[idx], margin=0.96)
    ang = np.mod(A[idx] + rng.normal(0.0, 0.015, size=n), np.pi / 2.0)
    # Randomly rotate by 30*k deg (vertical or horizontal mirror axis)
    rot = int(rng.integers(0, 6)) * (np.pi / 6.0)
    ca, sa = np.cos(rot), np.sin(rot)
    rx = ca * chosen[:, 0] - sa * chosen[:, 1]
    ry = sa * chosen[:, 0] + ca * chosen[:, 1]
    return np.concatenate([rx, ry, np.mod(ang + rot, np.pi / 2.0), [s0 * 0.90]])


def blueprint_tilted_lattice_walls(n, rng):
    """Single clean tilted lattice (sweeping 0..45 deg) + flush strips on 2..6 open walls."""
    s0 = np.sqrt(HEX_AREA_UNIT * 0.87 / n) * rng.uniform(0.92, 1.03)
    n_walls = int(rng.choice([0, 2, 3, 4, 6], p=[0.20, 0.20, 0.25, 0.20, 0.15]))
    pts, angs = [], []

    if n_walls > 0:
        if n_walls == 3 and rng.random() < 0.65:
            walls = [0, 2, 4] if rng.random() < 0.5 else [1, 3, 5]
        elif n_walls == 2 and rng.random() < 0.6:
            w0 = int(rng.integers(0, 3))
            walls = [w0, w0 + 3]
        elif n_walls == 4 and rng.random() < 0.6:
            walls = [0, 2, 3, 5]
        else:
            walls = sorted(rng.choice(6, size=n_walls, replace=False).tolist())
        layers = int(rng.choice([1, 2], p=[0.75, 0.25]))
        for w in walls:
            na = np.radians(30.0 + 60.0 * w)
            ta = na + np.pi / 2.0
            nx, ny, tx, ty = np.cos(na), np.sin(na), np.cos(ta), np.sin(ta)
            sq_a = float(np.mod(ta, np.pi / 2.0))
            for lay in range(layers):
                depth = APO - (lay + 0.5) * s0
                cnt = max(2, int(np.floor(1.0 / s0)) - lay)
                if rng.random() < 0.35:
                    cnt = max(2, cnt - 1)
                off = rng.uniform(-0.12, 0.12) * s0
                for j in range(cnt):
                    u = (j - 0.5 * (cnt - 1)) * s0 + off
                    px, py = depth * nx + u * tx, depth * ny + u * ty
                    if np.max(np.array([px, py]) @ _NORMALS_NP.T) <= APO - 0.46 * s0:
                        if all((px - qx) ** 2 + (py - qy) ** 2 >= (0.88 * s0) ** 2 for qx, qy in pts):
                            pts.append((px, py))
                            angs.append(sq_a)

    if len(pts) > n:
        pts, angs = pts[:n], angs[:n]
    need = n - len(pts)
    if need > 0:
        core_ang = float(rng.uniform(0.0, np.pi / 4.0)) if rng.random() < 0.7 else float(rng.choice(_WALL_ANGLES))
        cand, clr = _grid_points_in_hex(s0, core_ang, rng.uniform(-0.5, 0.5) * s0, rng.uniform(-0.5, 0.5) * s0, margin=1.0)
        if pts:
            kp = np.array(pts)
            d_ex = np.sqrt(np.min(np.sum((cand[:, None, :] - kp[None, :, :]) ** 2, axis=-1), axis=1))
            score = np.minimum(clr, d_ex - 0.55 * s0)
        else:
            score = clr
        idx = np.argsort(-score)[:need]
        for i in idx:
            pts.append((float(cand[i, 0]), float(cand[i, 1])))
            angs.append(core_ang)

    arr = _clamp_pts(np.array(pts, dtype=float), margin=0.96)
    ang = np.mod(np.array(angs, dtype=float) + rng.normal(0.0, 0.015, size=n), np.pi / 2.0)
    return np.concatenate([arr[:, 0], arr[:, 1], ang, [s0 * 0.90]])


def build_constructive_batch(n, batch_size, rng):
    seeds = []
    for i in range(batch_size):
        r = i % 4
        if r == 0:
            seeds.append(blueprint_offcenter_y_seam(n, rng))
        elif r == 1:
            seeds.append(blueprint_2domain_seam(n, rng))
        elif r == 2:
            seeds.append(blueprint_mirror_twin_spine(n, rng))
        else:
            seeds.append(blueprint_tilted_lattice_walls(n, rng))
    return np.stack(seeds, axis=0)


# ---------------------------------------------------------------------------
# Engine 1: Slow Tetratic Liquid-Crystal Growth (Gradual Langevin Inflation)
# ---------------------------------------------------------------------------

def make_tetratic_growth_kernels(n, melt_steps=90, quench_steps=80, dtype=None):
    import jax
    import jax.numpy as jnp
    import optax

    if dtype is None:
        dtype = jnp.float32

    normals = jnp.asarray(_NORMALS_NP, dtype=dtype)
    apo = jnp.asarray(APO, dtype=dtype)
    idx_i, idx_j = np.triu_indices(n, 1)
    ii = jnp.asarray(idx_i)
    jj = jnp.asarray(idx_j)
    half = jnp.asarray(0.5, dtype=dtype)

    def overlap_energy(q, s):
        x, y, t = q[:n], q[n:2 * n], q[2 * n:3 * n]
        c, sn = jnp.cos(t), jnp.sin(t)
        cen = jnp.stack([x, y], axis=1)
        u = jnp.stack([c, sn], axis=1)
        v = jnp.stack([-sn, c], axis=1)
        ext = half * s * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T))
        pen = jnp.sum(jax.nn.relu(cen @ normals.T + ext - apo) ** 2)
        d = cen[jj] - cen[ii]
        axes = jnp.stack([u[ii], v[ii], u[jj], v[jj]], axis=1)
        hi = half * s * (jnp.abs(jnp.sum(axes * u[ii][:, None, :], axis=-1)) + jnp.abs(jnp.sum(axes * v[ii][:, None, :], axis=-1)))
        hj = half * s * (jnp.abs(jnp.sum(axes * u[jj][:, None, :], axis=-1)) + jnp.abs(jnp.sum(axes * v[jj][:, None, :], axis=-1)))
        ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
        return pen + jnp.sum(jax.nn.relu(jnp.min(ov, axis=1)) ** 2)

    def tetratic_energy(q, s, alpha_pair, alpha_wall):
        """Pure overlap energy + gentle tetratic liquid-crystal alignment during nucleation."""
        e = overlap_energy(q, s)
        x, y, t = q[:n], q[n:2 * n], q[2 * n:3 * n]
        # Neighbor tetratic alignment: cos(4*(theta_i - theta_j)) weighted by smooth proximity kernel
        dx = x[jj] - x[ii]
        dy = y[jj] - y[ii]
        r2 = dx * dx + dy * dy
        sigma2 = (jnp.asarray(1.45, dtype=dtype) * s) ** 2
        w_nb = jnp.exp(-r2 / sigma2)
        e_pair = jnp.sum(w_nb * (jnp.asarray(1.0, dtype=dtype) - jnp.cos(jnp.asarray(4.0, dtype=dtype) * (t[ii] - t[jj]))))
        # Wall orientation alignment: prefers 0, 30, 60 deg (mod 90 deg) via 1 - cos(12*theta)
        e_wall = jnp.sum(jnp.asarray(1.0, dtype=dtype) - jnp.cos(jnp.asarray(12.0, dtype=dtype) * t))
        return e + alpha_pair * e_pair + alpha_wall * e_wall

    @jax.jit
    def grow_step(qb, s, noise_scales, alpha_pairs, alpha_walls, lr, rng_key):
        opt = optax.adam(lr)
        B = qb.shape[0]
        keys = jax.random.split(rng_key, B)
        dim_scale = jnp.concatenate([
            jnp.ones((2 * n,), dtype=dtype),
            jnp.full((n,), jnp.asarray(2.5, dtype=dtype), dtype=dtype),
        ])
        decays = jnp.linspace(jnp.asarray(1.0, dtype=dtype), jnp.asarray(0.15, dtype=dtype), melt_steps)

        def one(q0, nscale, ap, aw, k0):
            st = opt.init(q0)

            def body(carry, dec):
                q, state, k = carry
                k, kn = jax.random.split(k)
                g = jax.grad(lambda w: tetratic_energy(w, s, ap, aw))(q)
                upd, new_state = opt.update(g, state, q)
                noise = jax.random.normal(kn, shape=q.shape, dtype=dtype) * (nscale * dec) * dim_scale
                q_next = q + upd + noise
                ok = jnp.all(jnp.isfinite(q_next))
                return (jnp.where(ok, q_next, q), new_state, k), None

            (q_out, _, _), _ = jax.lax.scan(body, (q0, st, k0), decays)
            return q_out

        return jax.vmap(one)(qb, noise_scales, alpha_pairs, alpha_walls, keys)

    opt_l = optax.lbfgs(
        memory_size=10,
        linesearch=optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=14, decrease_factor=0.5, increase_factor=1.5, store_grad=False
        ),
    )

    @jax.jit
    def quench_step(qb, s):
        def one(q0):
            def loss_fn(w):
                return overlap_energy(w, s)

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
            return q_out, overlap_energy(q_out, s)

        return jax.vmap(one)(qb)

    return grow_step, quench_step


def main():
    import jax
    import jax.numpy as jnp

    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, default=45, nargs="?")
    p.add_argument("--sota", type=float, default=4.52942)
    p.add_argument("--cryst-batch", type=int, default=1024, help="Engine 1 slow-crystallization trajectories")
    p.add_argument("--blue-batch", type=int, default=2048, help="Engine 2 constructive multi-domain blueprints")
    p.add_argument("--pt-chains", type=int, default=1536, help="Engine 3 cold-start Fixed-s PT chains")
    p.add_argument("--pt-rounds", type=int, default=24, help="Engine 3 Fixed-s PT rounds")
    p.add_argument("--seed", type=int, default=457777)
    args = p.parse_args()

    print("JAX devices:", jax.devices(), flush=True)
    from hexpack.core import metrics
    from hexpack.gpu import _gpu_device, alm_polish_cpu_batch, batch_optimize, gpu_alm_batch
    from hexpack.plot import draw
    from anneal_sota import make_fixed_s_kernels, propose_energy_moves
    from hunt_sota import _ensure_imports, _load, select_diverse_topologies

    _ensure_imports()
    n = args.n
    sota = args.sota
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    dev = _gpu_device()

    old_s, _ = _load(n)
    cur_saved_s = old_s
    print(f"=== OPTION B GLOBAL CRYSTAL HUNT n={n} | cur best={1/old_s if old_s else 0:.6f} | SOTA={sota} ===", flush=True)

    # -----------------------------------------------------------------------
    # ENGINE 1: Slow Tetratic Liquid-Crystal Growth (16 gradual density stages)
    # -----------------------------------------------------------------------
    t1 = time.time()
    B1 = args.cryst_batch
    grow_step, quench_step = make_tetratic_growth_kernels(n, melt_steps=95, quench_steps=85, dtype=jnp.float32)

    # Start as uniform warm liquid inside hexagon
    q_liq = np.empty((B1, 3 * n), dtype=np.float64)
    for b in range(B1):
        pts = []
        while len(pts) < n:
            cnd = rng.uniform(-0.92, 0.92, size=(128, 2))
            ok = np.all(cnd @ _NORMALS_NP.T <= APO * 0.90, axis=1)
            pts.extend(cnd[ok].tolist())
        arr = np.array(pts[:n])
        q_liq[b, :n] = arr[:, 0]
        q_liq[b, n:2 * n] = arr[:, 1]
        q_liq[b, 2 * n:3 * n] = rng.uniform(0.0, np.pi / 2.0, size=n)

    # Assign 4 sub-regimes of tetratic alignment across the 1,024 trajectories:
    # 25% pure overlap (no alignment), 35% neighbor tetratic only, 20% wall+neighbor, 20% strong tetratic
    ap_base = np.zeros(B1, dtype=np.float32)
    aw_base = np.zeros(B1, dtype=np.float32)
    ap_base[B1 // 4: (3 * B1) // 5] = 4e-5
    ap_base[(3 * B1) // 5: (4 * B1) // 5] = 3e-5
    aw_base[(3 * B1) // 5: (4 * B1) // 5] = 1.2e-5
    ap_base[(4 * B1) // 5:] = 1.2e-4
    aw_base[(4 * B1) // 5:] = 2.5e-5

    # Gradual density ramp from s = 0.145 (liquid) up to 1/4.5290 = 0.22080 (SOTA solid!)
    s_schedule = [
        (0.145, 0.025, 1.0, 0.018),
        (0.165, 0.020, 1.0, 0.016),
        (0.180, 0.016, 1.0, 0.014),
        (0.192, 0.013, 0.9, 0.012),
        (0.200, 0.010, 0.7, 0.010),
        (0.206, 0.008, 0.5, 0.009),
        (0.210, 0.006, 0.25, 0.008),
        (0.213, 0.0045, 0.0, 0.007),
        (0.2155, 0.0035, 0.0, 0.006),
        (0.2175, 0.0025, 0.0, 0.005),
        (0.2190, 0.0018, 0.0, 0.004),
        (0.2200, 0.0012, 0.0, 0.003),
        (0.2206, 0.0008, 0.0, 0.0025),
        (0.2208, 0.0005, 0.0, 0.002),
    ]

    q_j = jax.device_put(jnp.asarray(q_liq, dtype=jnp.float32), dev)
    key = jax.random.PRNGKey(args.seed)
    for st_i, (s_val, noise_v, align_mult, lr_v) in enumerate(s_schedule):
        key, km = jax.random.split(key)
        # Spread noise slightly across trajectories for diversity
        ns_arr = noise_v * np.geomspace(0.5, 1.8, B1).astype(np.float32)
        q_j = grow_step(
            q_j,
            jax.device_put(jnp.float32(s_val), dev),
            jax.device_put(jnp.asarray(ns_arr, dtype=jnp.float32), dev),
            jax.device_put(jnp.asarray(ap_base * align_mult, dtype=jnp.float32), dev),
            jax.device_put(jnp.asarray(aw_base * align_mult, dtype=jnp.float32), dev),
            jax.device_put(jnp.float32(lr_v), dev),
            km,
        )
        q_j, e_j = quench_step(q_j, jax.device_put(jnp.float32(s_val), dev))
        jax.block_until_ready(e_j)
        if st_i in (3, 6, 9, 11, 13):
            e_np = np.asarray(e_j, dtype=np.float64)
            print(
                f"  [Engine 1 stage {st_i+1:2d}/{len(s_schedule)} s={s_val:.4f} (1/s={1/s_val:.3f})] "
                f"{time.time()-t1:.1f}s | min_E={np.min(e_np):.2e} p10={np.percentile(e_np, 10):.2e}",
                flush=True,
            )

    q_cryst_np = np.asarray(q_j, dtype=np.float64)
    e_cryst_np = np.asarray(e_j, dtype=np.float64)
    # Unlock top 64 lowest-energy crystals in float64 GPU ALM
    ord_c = np.argsort(e_cryst_np)[:64]
    z_cryst_in = np.hstack([q_cryst_np[ord_c], np.full((len(ord_c), 1), 0.2208, dtype=np.float64)])
    pol_cryst = gpu_alm_batch(z_cryst_in, n, outer_iters=14, inner_steps=180, rho0=1e4)
    print(
        f"  [Engine 1 DONE] {time.time()-t1:.1f}s | COLD Slow Tetratic Crystal top6 1/s="
        f"{[round(1/r[0], 6) for r in pol_cryst[:6]]}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # ENGINE 2: Constructive Multi-Domain Blueprints (2,048 clean macro-layouts)
    # -----------------------------------------------------------------------
    t2 = time.time()
    z_blue0 = build_constructive_batch(n, args.blue_batch, rng)
    s_blue, _, z_blue = batch_optimize(
        z_blue0,
        n,
        adam_schedule=((15.0, 1.2e-2),),
        lbfgs_mus=(120.0, 1.2e3, 1.2e4),
        adam_steps=120,
        lbfgs_steps=220,
        memory_size=14,
        refine_top_k=160,
        refine_mus=(1e5, 1e6),
        use_f64=False,
    )
    es_b, ez_b = select_diverse_topologies(s_blue, z_blue, n, k=64, max_per_key=2, max_per_s_bucket=5)
    pol_blue = gpu_alm_batch(ez_b[: min(64, len(ez_b))], n, outer_iters=14, inner_steps=180, rho0=1e4)
    print(
        f"  [Engine 2 DONE] {time.time()-t2:.1f}s | Constructive Blueprints top6 1/s="
        f"{[round(1/r[0], 6) for r in pol_blue[:6]]}",
        flush=True,
    )

    # Combine top brand-new cold macro-topologies from Engine 1 + Engine 2 (ZERO seeding from old 4.529842!)
    all_new = sorted(pol_cryst + pol_blue, key=lambda r: -r[0])
    new_s = np.array([r[0] for r in all_new])
    new_z = np.stack([np.array(r[2], dtype=np.float64) for r in all_new], axis=0)
    el_s, el_z = select_diverse_topologies(new_s, new_z, n, k=48, max_per_key=2, max_per_s_bucket=4)
    print(
        f"  [Combined Cold Pool] {len(el_s)} distinct brand-new macro-topologies | "
        f"top6 1/s={[round(1/float(x), 6) for x in el_s[:6]]}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # ENGINE 3: Fixed-s GPU Parallel Tempering strictly on the brand-new topologies!
    # -----------------------------------------------------------------------
    t3 = time.time()
    C = args.pt_chains
    s_target = 1.0 / 4.5285
    melt_pt, quench_pt = make_fixed_s_kernels(n, melt_steps=130, quench_steps=200, memory_size=12, dtype=jnp.float32)

    temps_E = np.geomspace(1e-8, 4e-4, C).astype(np.float64)
    temps_norm = np.linspace(0.0, 1.0, C)
    noise_ladder = np.geomspace(0.0008, 0.032, C).astype(np.float32)

    q_pt = np.empty((C, 3 * n), dtype=np.float64)
    k_el = len(el_z)
    ranks = np.arange(k_el, dtype=np.float64)
    probs = np.exp(-ranks / max(k_el / 3.0, 4.0))
    probs /= probs.sum()
    for b in range(C):
        if b < k_el:
            q_pt[b] = el_z[b, :3 * n].copy()
        else:
            p_idx = int(rng.choice(k_el, p=probs))
            q = el_z[p_idx, :3 * n].copy()
            heat = rng.uniform(0.01, 0.20)
            q[:n] += rng.normal(0.0, heat * s_target, size=n)
            q[n:2 * n] += rng.normal(0.0, heat * s_target, size=n)
            q[2 * n:3 * n] += rng.normal(0.0, heat * 1.4, size=n)
            q_pt[b] = q

    s_j = jax.device_put(jnp.float32(s_target), dev)
    ns_j = jax.device_put(jnp.asarray(noise_ladder, dtype=jnp.float32), dev)
    lr_j = jax.device_put(jnp.float32(0.014), dev)
    q_j, e_j, mv_j, sq_j = quench_pt(jax.device_put(jnp.asarray(q_pt, dtype=jnp.float32), dev), s_j)
    jax.block_until_ready(e_j)

    q_cur = np.asarray(q_j, dtype=np.float64)
    e_cur = np.asarray(e_j, dtype=np.float64)
    mv_cur = np.asarray(mv_j, dtype=np.float64)
    sq_cur = np.asarray(sq_j, dtype=np.float64)
    print(f"  [Engine 3 PT init] min_E={np.min(e_cur):.3e} min_viol={np.min(mv_cur):.3e}", flush=True)

    arch_e, arch_q = [], []
    for r in range(1, args.pt_rounds + 1):
        tr0 = time.time()
        if r % 3 == 0:
            key, km = jax.random.split(key)
            q_m = melt_pt(jax.device_put(jnp.asarray(q_cur, dtype=jnp.float32), dev), s_j, ns_j, lr_j, km)
            q_p, e_p, mv_p, sq_p = quench_pt(q_m, s_j)
            mtag = "melt  "
        else:
            q_prop = propose_energy_moves(q_cur, sq_cur, n, s_target, temps_norm, rng)
            key, km = jax.random.split(key)
            hot_n = np.where(temps_norm > 0.45, noise_ladder * 0.45, 0.0).astype(np.float32)
            q_m = melt_pt(
                jax.device_put(jnp.asarray(q_prop, dtype=jnp.float32), dev),
                s_j,
                jax.device_put(jnp.asarray(hot_n, dtype=jnp.float32), dev),
                jax.device_put(jnp.float32(0.008), dev),
                km,
            )
            q_p, e_p, mv_p, sq_p = quench_pt(q_m, s_j)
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

        if r % 4 == 0 or r == args.pt_rounds:
            print(
                f"  [PT rd {r:2d}/{args.pt_rounds} {mtag}] {time.time()-tr0:.1f}s (tot {time.time()-t0:.0f}s) | "
                f"min_E={np.min(e_cur):.3e} min_viol={np.min(mv_cur):.3e} | acc={acc.mean()*100:4.1f}% swaps={swaps}",
                flush=True,
            )

    # Final GPU float64 ALM + heavy SciPy CPU ALM on top 12 distinct cold-discovered topologies!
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

    z_fin = np.hstack([np.stack(picked, axis=0), np.full((len(picked), 1), s_target, dtype=np.float64)])
    pol_fin = gpu_alm_batch(z_fin, n, outer_iters=16, inner_steps=200, rho0=2e4)
    print(f"  [Final GPU f64 ALM] top6 1/s={[round(1/r[0], 6) for r in pol_fin[:6]]}", flush=True)

    uniq, seen2 = [], set()
    for r in pol_fin:
        bk = int(round(r[0] / 2e-6))
        if bk not in seen2:
            seen2.add(bk)
            uniq.append(r)
        if len(uniq) >= 12:
            break

    cpu_pol = alm_polish_cpu_batch(
        [r[2] for r in uniq], n, iters=22, rho0=5e4, maxiter=2400, max_workers=min(len(uniq), 8)
    )
    winners = sorted(cpu_pol + uniq[:2], key=lambda r: -r[0])
    print(f"  [Final SciPy CPU ALM] top6 1/s={[round(1/r[0], 6) for r in winners[:6]]}", flush=True)

    best_s, best_v, best_z = winners[0]
    m = metrics(n, best_s)
    gap = (m["hex_side"] - sota) / sota * 100.0
    # Always save the best brand-new cold crystal to results/45_crystal.json/png for inspection!
    json.dump(
        dict(n=n, s=float(best_s), seed=args.seed, method="tetratic_crystal_pt", z=[float(v) for v in best_z]),
        open(f"results/{n}_crystal.json", "w"),
    )
    draw(np.array(best_z, dtype=np.float64), n, f"results/{n}_crystal.png", s=float(best_s))

    if best_s > cur_saved_s + 1e-11:
        json.dump(
            dict(n=n, s=float(best_s), seed=args.seed, method="tetratic_crystal_pt", z=[float(v) for v in best_z]),
            open(f"results/{n}.json", "w"),
        )
        draw(np.array(best_z, dtype=np.float64), n, f"results/{n}.png", s=float(best_s))
        tag = " *** NEW WORLD RECORD SOTA!! ***" if m["hex_side"] < sota else f" (NEW BEST! {gap:+.4f}% vs SOTA)"
        print(f"  >>> SAVED NEW OVERALL BEST n={n}: 1/s={m['hex_side']:.6f} ratio={m['ratio']:.2%} viol={best_v:.1e}{tag}", flush=True)
    else:
        print(
            f"  === Cold Crystal Winner: 1/s={m['hex_side']:.6f} ({gap:+.4f}% vs SOTA, cur best {1/cur_saved_s:.6f}) "
            f"| saved to results/{n}_crystal.png ===",
            flush=True,
        )
    print(f"=== OPTION B COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
