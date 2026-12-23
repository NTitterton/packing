"""Vectorized JAX GPU kernels for 2D Regular Pentagons in a Unit Regular Pentagon:
- Batched Adam + L-BFGS inflation optimization
- Batched float64 GPU Augmented Lagrangian (ALM) polish
- Fixed-a GPU Parallel Tempering with 36-deg (180-deg inversion) pentagon flips,
  wall-aligned pocket teleports, Ice-Ray stripe moves, and Langevin thermal melts
- Pentagon-container-tailored blueprints:
    0-1: Wall-aligned & free-angle Ice-Ray double-lattice clipped to unit pentagon
    2:   Nested pentagonal shells (corner-tucked upright + inverted rosettes)
    3:   Exact D5 / C5 / D1 symmetry seeds matching the outer pentagon's symmetries
    4:   Uniform interior-pentagon random starts
- Parallel float64 SciPy CPU ALM certification
"""
from concurrent.futures import ThreadPoolExecutor
import math
import numpy as np
import jax
import jax.numpy as jnp
import optax

from pentinpent.core import (
    APOTHEM_UNIT,
    KAPPA,
    OUTER_NX,
    OUTER_NX_NP,
    OUTER_NY,
    OUTER_NY_NP,
    OUTER_VERT_ANGLES_NP,
    PI_5,
    THETA_INVERTED,
    THETA_UPRIGHT,
    TWO_PI_5,
    _constraints_dt,
    alm_polish,
    certify,
)

PHI = 0.5 * (1.0 + math.sqrt(5.0))


def _gpu_device():
    for d in jax.devices():
        if d.platform in ("gpu", "cuda"):
            return d
    return jax.devices()[0]


def _pent_gauge_np(x, y):
    """Minkowski gauge of (x, y) in unit pentagon: <= APOTHEM_UNIT iff inside."""
    return np.max(x[:, None] * OUTER_NX_NP[None, :] + y[:, None] * OUTER_NY_NP[None, :], axis=1)


def _clamp_in_pent_np(x, y, frac=0.95):
    lim = frac * APOTHEM_UNIT
    g = _pent_gauge_np(x, y)
    scale = np.where(g > lim, lim / np.maximum(g, 1e-12), 1.0)
    return x * scale, y * scale


def _sample_in_pent_np(k, rng, frac=0.90):
    """Exact uniform rejection sampling inside frac-scaled unit regular pentagon."""
    lim = frac * APOTHEM_UNIT
    rmax = frac * KAPPA
    xs, ys = [], []
    need = k
    while need > 0:
        m = max(need * 2, 64)
        px = rng.uniform(-rmax, rmax, size=m)
        py = rng.uniform(-rmax, rmax, size=m)
        ok = _pent_gauge_np(px, py) <= lim
        px, py = px[ok], py[ok]
        take = min(need, len(px))
        if take > 0:
            xs.append(px[:take])
            ys.append(py[:take])
            need -= take
    return np.concatenate(xs), np.concatenate(ys)


def _clamp_q_jax(q, n, dtype):
    x = q[:n]
    y = q[n : 2 * n]
    th = jnp.mod(q[2 * n : 3 * n], jnp.array(TWO_PI_5, dtype=dtype))
    onx = OUTER_NX.astype(dtype)
    ony = OUTER_NY.astype(dtype)
    g = jnp.max(x[:, None] * onx[None, :] + y[:, None] * ony[None, :], axis=1)
    lim = jnp.array(0.96 * APOTHEM_UNIT, dtype=dtype)
    scale = jnp.where(g > lim, lim / jnp.maximum(g, jnp.array(1e-12, dtype=dtype)), jnp.array(1.0, dtype=dtype))
    return jnp.concatenate([x * scale, y * scale, th])


def _fixed_a_energy(q, a, n, triu_i, triu_j, dtype):
    z = jnp.concatenate([q, jnp.array([a], dtype=dtype)])
    cv = _constraints_dt(z, n, triu_i, triu_j, dtype)
    pos = jnp.maximum(jnp.array(0.0, dtype=dtype), cv)
    c_wall = pos[: 25 * n].reshape((n, 25))
    pent_e = jnp.sum(c_wall * c_wall, axis=1)
    if n > 1:
        ov = pos[25 * n :]
        ov2 = ov * ov
        pent_e = pent_e.at[triu_i].add(ov2)
        pent_e = pent_e.at[triu_j].add(ov2)
    return jnp.sum(pos * pos), jnp.max(cv), pent_e


_batch_opt_cache = {}
_gpu_alm_cache = {}
_pt_cache = {}


def clear_gpu_caches():
    _batch_opt_cache.clear()
    _gpu_alm_cache.clear()
    _pt_cache.clear()
    jax.clear_caches()


def batch_optimize(
    z0_batch,
    n,
    adam_schedule=((25.0, 1.4e-2),),
    lbfgs_mus=(150.0, 1.5e3, 1.5e4, 1.5e5),
    adam_steps=130,
    lbfgs_steps=200,
    memory_size=14,
    dtype=jnp.float32,
):
    dev = _gpu_device()
    key = (n, adam_schedule, lbfgs_mus, adam_steps, lbfgs_steps, memory_size, dtype)
    if key not in _batch_opt_cache:
        triu_i, triu_j = np.triu_indices(n, 1) if n > 1 else (np.array([], int), np.array([], int))

        def loss_fn(z, mu):
            cv = _constraints_dt(z, n, triu_i, triu_j, dtype)
            pos = jnp.maximum(jnp.array(0.0, dtype=dtype), cv)
            a_reg = jnp.maximum(jnp.array(0.0, dtype=dtype), jnp.array(0.02, dtype=dtype) - z[3 * n]) ** 2
            return (-z[3 * n] + mu * (jnp.sum(pos * pos) + a_reg)) / mu

        def solve_one(z):
            for mu_val, lr in adam_schedule:
                mu = jnp.array(mu_val, dtype=dtype)
                opt = optax.adam(lr)
                st = opt.init(z)
                vg = jax.value_and_grad(lambda zz: loss_fn(zz, mu))

                def a_step(carry, _):
                    zz, st_ = carry
                    _, g = vg(zz)
                    upd, st_ = opt.update(g, st_, zz)
                    return (optax.apply_updates(zz, upd), st_), None

                (z, _), _ = jax.lax.scan(a_step, (z, st), None, length=adam_steps)

            for mu_val in lbfgs_mus:
                mu = jnp.array(mu_val, dtype=dtype)
                opt = optax.lbfgs(memory_size=memory_size)
                st = opt.init(z)
                vg = jax.value_and_grad(lambda zz: loss_fn(zz, mu))

                def l_step(carry, _):
                    zz, st_ = carry
                    val, g = vg(zz)
                    upd, st_ = opt.update(g, st_, zz, value=val, grad=g, value_fn=lambda x: loss_fn(x, mu))
                    return (optax.apply_updates(zz, upd), st_), None

                (z, _), _ = jax.lax.scan(l_step, (z, st), None, length=lbfgs_steps)

            mv = jnp.max(_constraints_dt(z, n, triu_i, triu_j, dtype))
            a_est = jnp.maximum(
                jnp.array(0.0, dtype=dtype),
                z[3 * n] - jnp.array(2.6, dtype=dtype) * jnp.maximum(jnp.array(0.0, dtype=dtype), mv),
            )
            return a_est, mv, z

        _batch_opt_cache[key] = jax.jit(jax.vmap(solve_one))

    fn = _batch_opt_cache[key]
    z_j = jax.device_put(jnp.asarray(z0_batch, dtype=dtype), dev)
    a_j, v_j, z_out = fn(z_j)
    jax.block_until_ready(a_j)
    return np.asarray(a_j, dtype=np.float64), np.asarray(v_j, dtype=np.float64), np.asarray(z_out, dtype=np.float64)


def gpu_alm_batch(z0_batch, n, outer_iters=14, inner_steps=180, rho0=1.5e4):
    """Vectorized float64 GPU Augmented Lagrangian polish."""
    dev = _gpu_device()
    dtype = jnp.float64
    key = (n, outer_iters, inner_steps, float(rho0))
    if key not in _gpu_alm_cache:
        triu_i, triu_j = np.triu_indices(n, 1) if n > 1 else (np.array([], int), np.array([], int))
        m_con = 25 * n + (n * (n - 1)) // 2

        def solve_one(z):
            lam = jnp.zeros(m_con, dtype=dtype)
            rho = jnp.array(rho0, dtype=dtype)

            def outer_body(carry, it):
                zz, lm, rh = carry

                def obj(x):
                    cv = _constraints_dt(x, n, triu_i, triu_j, dtype)
                    return (-x[3 * n] + (0.5 / rh) * jnp.sum(jnp.maximum(0.0, lm + rh * cv) ** 2)) / rh

                opt = optax.lbfgs(memory_size=18)
                st = opt.init(zz)
                vg = jax.value_and_grad(obj)

                def inner_step(ic, _):
                    x, st_ = ic
                    val, g = vg(x)
                    upd, st_ = opt.update(g, st_, x, value=val, grad=g, value_fn=obj)
                    return (optax.apply_updates(x, upd), st_), None

                (zz, _), _ = jax.lax.scan(inner_step, (zz, st), None, length=inner_steps)
                cv = _constraints_dt(zz, n, triu_i, triu_j, dtype)
                lm = jnp.maximum(0.0, lm + rh * cv)
                rh = jnp.where((jnp.max(cv) > 1e-9) & ((it % 3) == 2), jnp.minimum(rh * 4.0, 1e9), rh)
                return (zz, lm, rh), None

            (z, _, _), _ = jax.lax.scan(outer_body, (z, lam, rho), jnp.arange(outer_iters))
            mv = jnp.max(_constraints_dt(z, n, triu_i, triu_j, dtype))
            a_est = jnp.maximum(0.0, z[3 * n] - 2.6 * jnp.maximum(0.0, mv))
            return a_est, mv, z

        _gpu_alm_cache[key] = jax.jit(jax.vmap(solve_one))

    fn = _gpu_alm_cache[key]
    z_j = jax.device_put(jnp.asarray(z0_batch, dtype=dtype), dev)
    a_j, _, z_out = fn(z_j)
    jax.block_until_ready(a_j)
    z_np = np.asarray(z_out, dtype=np.float64)
    res = []
    for k in range(len(z_np)):
        zk = z_np[k].copy()
        zk[2 * n : 3 * n] = np.mod(zk[2 * n : 3 * n], TWO_PI_5)
        ac, rv = certify(zk, n)
        zk[3 * n] = ac
        res.append((ac, rv, zk))
    res.sort(key=lambda r: -r[0])
    return res


def alm_polish_cpu_batch(zs, n, iters=20, rho0=3e4, maxiter=2000, max_workers=8):
    def _one(z):
        zp = alm_polish(z, n, iters=iters, rho0=rho0, maxiter=maxiter)
        ac, rv = certify(zp, n)
        zp[3 * n] = ac
        return (ac, rv, zp)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(zs)))) as ex:
        res = list(ex.map(_one, zs))
    res.sort(key=lambda r: -r[0])
    return res


def make_pt_kernels(n, melt_steps=110, quench_steps=180, memory_size=14, dtype=jnp.float32):
    key = (n, melt_steps, quench_steps, memory_size, dtype)
    if key in _pt_cache:
        return _pt_cache[key]
    triu_i, triu_j = np.triu_indices(n, 1) if n > 1 else (np.array([], int), np.array([], int))

    def e_only(q, a):
        e, _, _ = _fixed_a_energy(q, a, n, triu_i, triu_j, dtype)
        return e

    def melt_one(q, a, noise, lr, rng_key):
        opt = optax.adam(lr)
        st = opt.init(q)
        vg = jax.value_and_grad(lambda x: e_only(x, a))

        def step(carry, _):
            x, st_, rk = carry
            rk, k1 = jax.random.split(rk)
            _, g = vg(x)
            upd, st_ = opt.update(g, st_, x)
            x = optax.apply_updates(x, upd)
            eps = jax.random.normal(k1, shape=x.shape, dtype=dtype)
            scale = jnp.concatenate([
                jnp.full(2 * n, noise * a, dtype=dtype),
                jnp.full(n, noise * jnp.array(2.5, dtype=dtype), dtype=dtype),
            ])
            x = _clamp_q_jax(x + eps * scale, n, dtype)
            return (x, st_, rk), None

        (q_out, _, _), _ = jax.lax.scan(step, (q, st, rng_key), None, length=melt_steps)
        return q_out

    def quench_one(q, a):
        opt = optax.lbfgs(memory_size=memory_size)
        st = opt.init(q)
        vg = jax.value_and_grad(lambda x: e_only(x, a))

        def step(carry, _):
            x, st_ = carry
            val, g = vg(x)
            upd, st_ = opt.update(g, st_, x, value=val, grad=g, value_fn=lambda xx: e_only(xx, a))
            return (optax.apply_updates(x, upd), st_), None

        (q_out, _), _ = jax.lax.scan(step, (q, st), None, length=quench_steps)
        q_out = _clamp_q_jax(q_out, n, dtype)
        e, mv, pe = _fixed_a_energy(q_out, a, n, triu_i, triu_j, dtype)
        return q_out, e, mv, pe

    melt_k = jax.jit(jax.vmap(melt_one, in_axes=(0, None, 0, None, 0)))
    quench_k = jax.jit(jax.vmap(quench_one, in_axes=(0, None)))
    _pt_cache[key] = (melt_k, quench_k)
    return melt_k, quench_k


def build_pentinpent_blueprints(n, count, rng, a_guess=None):
    """Build diverse high-quality 2D pentagon seeds inside the unit-side regular pentagon:
    0-1: Wall-aligned & free-angle Ice-Ray double-lattice clipped by exact pentagon gauge!
    2:   Nested pentagonal shells (corner-tucked upright + wall-aligned inverted rings)
    3:   Exact D5 / C5 / D1 symmetry seeds respecting the outer pentagon's dihedral group
    4:   Uniform interior-pentagon random starts
    """
    if a_guess is None:
        a_guess = math.sqrt(0.80 / max(n, 1))
    a_guess = min(a_guess, 1.0)
    out = np.empty((count, 3 * n + 1), dtype=np.float64)

    for b in range(count):
        mode = b % 5
        if mode in (0, 1):
            # Ice-Ray double-lattice clipped by exact pentagon Minkowski gauge!
            a_sc = a_guess * rng.uniform(0.84, 0.99)
            dx = PHI * a_sc
            dy_pair = 2.0 * APOTHEM_UNIT * math.cos(PI_5) * a_sc * rng.uniform(0.95, 1.05)
            dy_gap = 2.0 * APOTHEM_UNIT * a_sc * rng.uniform(0.95, 1.05)
            dy_period = dy_pair + dy_gap
            nx_h = int(math.ceil(2.2 * KAPPA / max(dx, 0.04))) + 2
            ny_h = int(math.ceil(2.2 * KAPPA / max(dy_period, 0.04))) + 2
            ox = rng.uniform(-0.5, 0.5) * dx
            oy = rng.uniform(-0.5, 0.5) * dy_period
            pts, angs = [], []
            for j in range(-ny_h, ny_h + 1):
                y0 = j * dy_period + oy
                for i in range(-nx_h, nx_h + 1):
                    pts.append((i * dx + ox, y0))
                    angs.append(THETA_UPRIGHT)
                    pts.append(((i + 0.5) * dx + ox, y0 + dy_pair))
                    angs.append(THETA_INVERTED)
            pts = np.array(pts, dtype=np.float64)
            angs = np.array(angs, dtype=np.float64)
            # Mode 0: align strips parallel to one of the 5 outer pentagon walls (+ 180-deg flip option)!
            # Mode 1: arbitrary global rotation
            if mode == 0:
                rot = int(rng.integers(0, 5)) * TWO_PI_5 + (PI_5 if rng.random() < 0.35 else 0.0)
            else:
                rot = rng.uniform(0.0, 2.0 * math.pi)
            cr, sr = math.cos(rot), math.sin(rot)
            xr = cr * pts[:, 0] - sr * pts[:, 1]
            yr = sr * pts[:, 0] + cr * pts[:, 1]
            # Pick the n points closest in exact outer-pentagon Minkowski gauge!
            g = _pent_gauge_np(xr, yr)
            pick = np.argsort(g)[:n]
            x, y = xr[pick], yr[pick]
            th = np.mod(angs[pick] + rot + rng.normal(0.0, 0.05, size=n), TWO_PI_5)
            x += rng.normal(0.0, 0.04 * a_sc, size=n)
            y += rng.normal(0.0, 0.04 * a_sc, size=n)
            x, y = _clamp_in_pent_np(x, y, frac=0.90)
            out[b] = np.concatenate([x, y, th, [a_sc * 0.72]])

        elif mode == 2:
            # Nested pentagonal shells: corner-tucked upright pentagons + edge-hugging rings!
            a_sc = a_guess * rng.uniform(0.84, 0.98)
            xs, ys, ts = [], [], []
            rem = n
            # 1. Tuck upright pentagons into all 5 outer corners when n >= 5
            if rem >= 5:
                r_corner = max(0.05, (1.0 - a_sc) * KAPPA)
                for k in range(5):
                    ang = OUTER_VERT_ANGLES_NP[k]
                    xs.append(r_corner * math.cos(ang))
                    ys.append(r_corner * math.sin(ang))
                    ts.append(THETA_UPRIGHT + rng.normal(0.0, 0.03))
                rem -= 5
            # 2. Optional center pentagon (inverted forms the exact n=6 star!)
            if rem > 0 and (rem == 1 or (rem % 5 == 1) or rng.random() < 0.5):
                xs.append(0.0)
                ys.append(0.0)
                ts.append((THETA_INVERTED if rng.random() < 0.7 else THETA_UPRIGHT) + rng.normal(0.0, 0.04))
                rem -= 1
            # 3. Fill remaining pentagons along shrunken concentric pentagonal perimeters
            layer = 1
            while rem > 0:
                scale = max(0.18, 1.0 - layer * (1.85 * a_sc))
                perim_verts = np.stack(
                    [scale * KAPPA * np.cos(OUTER_VERT_ANGLES_NP), scale * KAPPA * np.sin(OUTER_VERT_ANGLES_NP)],
                    axis=1,
                )
                per_edge = max(1, int(round(scale / max(1.15 * a_sc, 0.08))))
                pts_layer, ang_layer = [], []
                for e in range(5):
                    p0 = perim_verts[e]
                    p1 = perim_verts[(e + 1) % 5]
                    for j in range(per_edge):
                        u = (j + 0.5) / per_edge
                        p = (1.0 - u) * p0 + u * p1
                        pts_layer.append(p)
                        ang_layer.append(THETA_UPRIGHT if (j % 2 == 0) else THETA_INVERTED)
                take = min(rem, len(pts_layer))
                order = rng.permutation(len(pts_layer))[:take]
                for idx in order:
                    xs.append(float(pts_layer[idx][0]) + rng.normal(0.0, 0.04 * a_sc))
                    ys.append(float(pts_layer[idx][1]) + rng.normal(0.0, 0.04 * a_sc))
                    ts.append(float(ang_layer[idx]) + rng.normal(0.0, 0.08))
                rem -= take
                layer += 1
                if layer > 12 and rem > 0:
                    rx, ry = _sample_in_pent_np(rem, rng, frac=0.86)
                    xs.extend(rx.tolist()); ys.extend(ry.tolist())
                    ts.extend(rng.uniform(0.0, TWO_PI_5, size=rem).tolist())
                    rem = 0
            x = np.array(xs[:n], dtype=np.float64)
            y = np.array(ys[:n], dtype=np.float64)
            th = np.mod(np.array(ts[:n], dtype=np.float64), TWO_PI_5)
            x, y = _clamp_in_pent_np(x, y, frac=0.92)
            out[b] = np.concatenate([x, y, th, [a_sc * 0.68]])

        elif mode == 3:
            # Exact D5 / C5 / D1 symmetry seeds matching the outer regular pentagon!
            sym_choices = ["D1", "D1"]
            if n % 5 in (0, 1):
                sym_choices.extend(["C5", "C5", "D5", "D5"])
            sym = str(rng.choice(sym_choices))
            xs, ys, ts = [], [], []
            if sym == "D1":
                # Mirror across vertical y-axis (x = 0): (x, y, th) <-> (-x, y, pi - th)
                n_axis = n % 2 + 2 * int(rng.integers(0, min(4, n // 2 + 1)))
                n_axis = min(n_axis, n)
                n_pairs = (n - n_axis) // 2
                n_axis = n - 2 * n_pairs
                for _ in range(n_axis):
                    xs.append(0.0)
                    ys.append(rng.uniform(-0.88 * APOTHEM_UNIT, 0.88 * KAPPA))
                    ts.append(THETA_UPRIGHT if rng.random() < 0.5 else THETA_INVERTED)
                if n_pairs > 0:
                    rx, ry = _sample_in_pent_np(n_pairs, rng, frac=0.88)
                    rx = np.abs(rx) + 0.02 * a_guess
                    for px, py in zip(rx, ry):
                        pt = rng.uniform(0.0, TWO_PI_5)
                        xs.extend([float(px), float(-px)])
                        ys.extend([float(py), float(py)])
                        ts.extend([pt, math.pi - pt])
            elif sym == "C5":
                has_center = (n % 5) == 1
                if has_center:
                    xs.append(0.0); ys.append(0.0)
                    ts.append(THETA_INVERTED if rng.random() < 0.6 else THETA_UPRIGHT)
                orbits = (n - (1 if has_center else 0)) // 5
                if orbits > 0:
                    rx, ry = _sample_in_pent_np(orbits, rng, frac=0.88)
                    for px, py in zip(rx, ry):
                        rad = math.hypot(px, py)
                        ang = math.atan2(py, px)
                        pt = rng.uniform(0.0, TWO_PI_5)
                        for m in range(5):
                            da = m * TWO_PI_5
                            xs.append(rad * math.cos(ang + da))
                            ys.append(rad * math.sin(ang + da))
                            ts.append(pt + da)
            else:
                # Full D5 dihedral symmetry: center + 5-fold on-axis orbits + 10-fold general orbits
                has_center = (n % 5) == 1
                if has_center:
                    xs.append(0.0); ys.append(0.0)
                    ts.append(THETA_INVERTED if rng.random() < 0.65 else THETA_UPRIGHT)
                rem_orbits5 = (n - (1 if has_center else 0)) // 5
                n_orb10 = int(rng.integers(0, rem_orbits5 // 2 + 1))
                n_orb5 = rem_orbits5 - 2 * n_orb10
                for _ in range(n_orb5):
                    # On one of the 5 mirror rays (either vertex ray or edge-midpoint ray)
                    on_vert = rng.random() < 0.6
                    base_ang = math.pi / 2.0 if on_vert else (math.pi / 2.0 + PI_5)
                    rmax = 0.88 * (KAPPA if on_vert else APOTHEM_UNIT)
                    rad = rng.uniform(0.18 * rmax, rmax)
                    pt = THETA_UPRIGHT if rng.random() < 0.55 else THETA_INVERTED
                    for m in range(5):
                        da = m * TWO_PI_5
                        xs.append(rad * math.cos(base_ang + da))
                        ys.append(rad * math.sin(base_ang + da))
                        ts.append(pt + da)
                if n_orb10 > 0:
                    rx, ry = _sample_in_pent_np(n_orb10, rng, frac=0.86)
                    for px, py in zip(rx, ry):
                        pt = rng.uniform(0.0, TWO_PI_5)
                        for sign_x, th0 in ((1.0, pt), (-1.0, math.pi - pt)):
                            rad = math.hypot(px, py)
                            ang = math.atan2(py, sign_x * px)
                            for m in range(5):
                                da = m * TWO_PI_5
                                xs.append(rad * math.cos(ang + da))
                                ys.append(rad * math.sin(ang + da))
                                ts.append(th0 + da)
            x = np.array(xs[:n], dtype=np.float64) + rng.normal(0.0, 0.008 * a_guess, size=n)
            y = np.array(ys[:n], dtype=np.float64) + rng.normal(0.0, 0.008 * a_guess, size=n)
            th = np.mod(np.array(ts[:n], dtype=np.float64), TWO_PI_5)
            x, y = _clamp_in_pent_np(x, y, frac=0.92)
            out[b] = np.concatenate([x, y, th, [a_guess * 0.58]])

        else:
            # Uniform random interior-pentagon start
            rx, ry = _sample_in_pent_np(n, rng, frac=0.86)
            out[b] = np.concatenate([rx, ry, rng.random(n) * TWO_PI_5, [a_guess * rng.uniform(0.28, 0.68)]])

    return out


def propose_pentinpent_moves(q_cur, pent_e, n, a, temps_norm, rng):
    """Energy-guided 2D pentagon MCMC moves inside the unit pentagon, including
    36-deg (180-deg inversion) flips, interior-pentagon pocket teleports, and wall-aligned stripes!
    """
    C = q_cur.shape[0]
    q_new = q_cur.copy()
    x = q_new[:, :n]
    y = q_new[:, n : 2 * n]
    t = q_new[:, 2 * n : 3 * n]

    for b in range(C):
        tn = float(temps_norm[b])
        w = np.maximum(pent_e[b], 0.0) + 1e-11
        w /= w.sum()
        r = rng.random()

        if r < 0.28:
            # Local cluster kick around highest-stress pentagon
            anchor = int(rng.choice(n, p=w))
            k_hi = max(2, min(int(round(3 + 7 * tn)), n))
            k = int(rng.integers(1, k_hi + 1))
            d2 = (x[b] - x[b, anchor]) ** 2 + (y[b] - y[b, anchor]) ** 2
            idx = np.argsort(d2)[:k]
            sp = rng.uniform(0.04, 0.16 + 0.38 * tn) * a
            st = rng.uniform(0.05, 0.22 + 0.55 * tn)
            x[b, idx] += rng.normal(0.0, sp, size=k)
            y[b, idx] += rng.normal(0.0, sp, size=k)
            t[b, idx] += rng.normal(0.0, st, size=k)
            if rng.random() < 0.35:
                t[b, idx[: max(1, k // 2)]] += PI_5

        elif r < 0.50:
            # Dedicated 180-deg pentagon flip (+pi/5) on 1-3 stressed pentagons
            k = int(rng.integers(1, min(4, n) + 1))
            bad = rng.choice(n, size=k, replace=False, p=w)
            t[b, bad] += PI_5 + rng.normal(0.0, 0.08, size=k)
            x[b, bad] += rng.normal(0.0, 0.10 * a, size=k)
            y[b, bad] += rng.normal(0.0, 0.10 * a, size=k)

        elif r < 0.72:
            # Teleport 1-2 stressed pentagons into the emptiest pocket inside the unit pentagon
            k = 1 if rng.random() < 0.72 or n < 3 else 2
            bad = rng.choice(n, size=k, replace=False, p=w)
            px, py = _sample_in_pent_np(160, rng, frac=0.92)
            d2 = (px[:, None] - x[b][None, :]) ** 2 + (py[:, None] - y[b][None, :]) ** 2
            clr = np.min(d2, axis=1)
            top_g = np.argsort(-clr)[: max(k + 3, 5)]
            pick = top_g[rng.choice(len(top_g), size=k, replace=False)]
            x[b, bad] = px[pick] + rng.normal(0.0, 0.04 * a, size=k)
            y[b, bad] = py[pick] + rng.normal(0.0, 0.04 * a, size=k)
            # Align upright/inverted (flush with pentagon walls!) with 65% probability, else random
            near_wall = _pent_gauge_np(x[b, bad], y[b, bad]) > 0.65 * APOTHEM_UNIT
            wall_ang = rng.choice([THETA_UPRIGHT, THETA_INVERTED], size=k)
            t[b, bad] = np.where(near_wall, wall_ang, rng.uniform(0.0, TWO_PI_5, size=k)) + rng.normal(0.0, 0.08, size=k)

        elif r < 0.88:
            # Coherent Ice-Ray / wall-aligned stripe alignment of a local neighborhood
            anchor = int(rng.choice(n, p=w))
            lo_k = min(4, max(2, n // 2))
            hi_k = max(lo_k, min(10, max(n // 2, 2)))
            k = int(rng.integers(lo_k, hi_k + 1))
            d2 = (x[b] - x[b, anchor]) ** 2 + (y[b] - y[b, anchor]) ** 2
            idx = np.argsort(d2)[:k]
            rr = rng.random()
            if rr < 0.45:
                ref = THETA_UPRIGHT
            elif rr < 0.80:
                ref = float(t[b, int(rng.integers(0, n))])
            else:
                ref = float(rng.uniform(0.0, TWO_PI_5))
            flips = rng.choice([0.0, PI_5], size=k)
            t[b, idx] = ref + flips + rng.normal(0.0, 0.05, size=k)
            x[b, idx] += rng.normal(0.0, 0.08 * a, size=k)
            y[b, idx] += rng.normal(0.0, 0.08 * a, size=k)

        else:
            # Mild global thermal shake
            sp = rng.uniform(0.01, 0.04 + 0.14 * tn) * a
            st = rng.uniform(0.01, 0.05 + 0.22 * tn)
            x[b] += rng.normal(0.0, sp, size=n)
            y[b] += rng.normal(0.0, sp, size=n)
            t[b] += rng.normal(0.0, st, size=n)

        x[b], y[b] = _clamp_in_pent_np(x[b], y[b], frac=0.95)
        t[b] = np.mod(t[b], TWO_PI_5)

    return q_new
