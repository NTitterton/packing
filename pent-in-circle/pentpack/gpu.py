"""Vectorized JAX GPU kernels for 2D Regular Pentagons in the Unit Circle:
- Batched Adam + L-BFGS inflation optimization
- Batched float64 GPU Augmented Lagrangian (ALM) polish
- Fixed-a GPU Parallel Tempering with 36-deg (180-deg inversion) pentagon flips,
  pocket teleports, local cluster kicks, and Langevin thermal melts
- Constructive Pentagon Blueprints (Ice-Ray double-lattice, 5-fold rosettes,
  concentric flat-rim rings, C5/C2/C3/D1 symmetry seeds, and slow crystallization)
- Parallel float64 SciPy CPU ALM certification
"""
from concurrent.futures import ThreadPoolExecutor
import math
import numpy as np
import jax
import jax.numpy as jnp
import optax

from pentpack.core import (
    APOTHEM_UNIT,
    KAPPA,
    PENT_AREA_UNIT,
    _constraints_dt,
    alm_polish,
    certify,
)

PHI = 0.5 * (1.0 + math.sqrt(5.0))
TWO_PI_5 = 2.0 * math.pi / 5.0
PI_5 = math.pi / 5.0


def _gpu_device():
    for d in jax.devices():
        if d.platform in ("gpu", "cuda"):
            return d
    return jax.devices()[0]


def _clamp_in_circle_np(x, y, max_r=0.96):
    r = np.hypot(x, y)
    scale = np.where(r > max_r, max_r / np.maximum(r, 1e-12), 1.0)
    return x * scale, y * scale


def _clamp_q_jax(q, n, dtype):
    x = q[:n]
    y = q[n : 2 * n]
    th = jnp.mod(q[2 * n : 3 * n], jnp.array(TWO_PI_5, dtype=dtype))
    r = jnp.sqrt(x * x + y * y + jnp.array(1e-12, dtype=dtype))
    lim = jnp.array(0.96, dtype=dtype)
    scale = jnp.where(r > lim, lim / r, jnp.array(1.0, dtype=dtype))
    return jnp.concatenate([x * scale, y * scale, th])


def _fixed_a_energy(q, a, n, triu_i, triu_j, dtype):
    z = jnp.concatenate([q, jnp.array([a], dtype=dtype)])
    cv = _constraints_dt(z, n, triu_i, triu_j, dtype)
    pos = jnp.maximum(jnp.array(0.0, dtype=dtype), cv)
    c_circ = pos[: 5 * n].reshape((n, 5))
    pent_e = jnp.sum(c_circ * c_circ, axis=1)
    if n > 1:
        ov = pos[5 * n :]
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
        m_con = 5 * n + (n * (n - 1)) // 2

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


def build_pentagon_blueprints(n, count, rng, a_guess=None):
    """Build diverse high-quality 2D pentagon seeds inside the unit circle:
    0: Ice-Ray double-lattice (the 92.13% densest infinite pentagon crystal!)
    1: Concentric flat-rim circular rings (flat pentagon edges hugging the circle!)
    2: Exact C5 / C2 / C3 / D1 symmetry seeds
    3: Uniform disk + random angle starts
    """
    if a_guess is None:
        a_guess = math.sqrt(math.pi * 0.78 / (max(n, 1) * PENT_AREA_UNIT))
    a_guess = min(a_guess, 1.0 / KAPPA)
    out = np.empty((count, 3 * n + 1), dtype=np.float64)

    for b in range(count):
        mode = b % 5
        if mode in (0, 1):
            # Ice-Ray double-lattice: alternating upright (-pi/10) and inverted (+pi/10) double rows!
            a_sc = a_guess * rng.uniform(0.84, 0.98)
            dx = PHI * a_sc
            # Vertical spacing between upright and interlocked inverted row, then next upright row
            dy_pair = 2.0 * APOTHEM_UNIT * math.cos(math.pi / 5.0) * a_sc * rng.uniform(0.95, 1.05)
            dy_gap = 2.0 * APOTHEM_UNIT * a_sc * rng.uniform(0.95, 1.05)
            dy_period = dy_pair + dy_gap
            nx_h = int(math.ceil(2.5 / max(dx, 0.05))) + 2
            ny_h = int(math.ceil(2.5 / max(dy_period, 0.05))) + 2
            ox = rng.uniform(-0.5, 0.5) * dx
            oy = rng.uniform(-0.5, 0.5) * dy_period
            pts, angs = [], []
            for j in range(-ny_h, ny_h + 1):
                y0 = j * dy_period + oy
                for i in range(-nx_h, nx_h + 1):
                    # Upright pentagon (flat bottom edge -> vertex 0 at pi/2 - 2pi/5 = pi/10?
                    # Vertex at top = pi/2 => vertex 0 at pi/2; inverted = pi/2 + pi/5)
                    pts.append((i * dx + ox, y0))
                    angs.append(math.pi / 2.0)
                    pts.append(((i + 0.5) * dx + ox, y0 + dy_pair))
                    angs.append(math.pi / 2.0 + PI_5)
            pts = np.array(pts, dtype=np.float64)
            angs = np.array(angs, dtype=np.float64)
            d2 = pts[:, 0] ** 2 + pts[:, 1] ** 2
            pick = np.argsort(d2)[:n]
            x, y, th = pts[pick, 0], pts[pick, 1], angs[pick]
            # Global random rotation
            rot = rng.uniform(0.0, 2.0 * math.pi)
            cr, sr = math.cos(rot), math.sin(rot)
            xr, yr = cr * x - sr * y, sr * x + cr * y
            th = np.mod(th + rot + rng.normal(0.0, 0.06, size=n), TWO_PI_5)
            xr += rng.normal(0.0, 0.05 * a_sc, size=n)
            yr += rng.normal(0.0, 0.05 * a_sc, size=n)
            rm = np.max(np.hypot(xr, yr))
            if rm > 0.88:
                xr *= 0.88 / rm
                yr *= 0.88 / rm
            out[b] = np.concatenate([xr, yr, th, [a_sc * 0.72]])

        elif mode == 2:
            # Concentric circular rings with outer edges aligned tangent to the circle!
            a_sc = a_guess * rng.uniform(0.82, 0.96)
            step_r = 2.0 * APOTHEM_UNIT * a_sc * rng.uniform(0.95, 1.08)
            xs, ys, ts = [], [], []
            rem = n
            ring_idx = 0
            # Optionally put 1 center pentagon
            if (n % 5 == 1) or (rng.random() < 0.45):
                xs.append(0.0); ys.append(0.0); ts.append(rng.uniform(0.0, TWO_PI_5))
                rem -= 1
                ring_idx = 1
            else:
                ring_idx = 0
            while rem > 0:
                rad = (ring_idx + (0.45 if ring_idx == 0 else 0.0)) * step_r
                cap = max(3, int(round(2.0 * math.pi * max(rad, 0.5 * step_r) / (1.42 * a_sc))))
                k_ring = min(rem, cap)
                phi0 = rng.uniform(0.0, 2.0 * math.pi)
                # Edge normal is at th + pi/5 -> setting th = phi - pi/5 puts a flat edge facing outward!
                flip_out = 0.0 if rng.random() < 0.7 else PI_5
                for j in range(k_ring):
                    phi = phi0 + 2.0 * math.pi * j / k_ring
                    xs.append(rad * math.cos(phi))
                    ys.append(rad * math.sin(phi))
                    ts.append(phi - PI_5 + flip_out + rng.normal(0.0, 0.08))
                rem -= k_ring
                ring_idx += 1
            x = np.array(xs, dtype=np.float64)
            y = np.array(ys, dtype=np.float64)
            th = np.mod(np.array(ts, dtype=np.float64), TWO_PI_5)
            rm = np.max(np.hypot(x, y))
            if rm > 0.88:
                x *= 0.88 / rm
                y *= 0.88 / rm
            out[b] = np.concatenate([x, y, th, [a_sc * 0.65]])

        elif mode == 3:
            # Rotational / mirror symmetry seeds (C5 when n%5 in (0,1), C2, C3, or D1 mirror!)
            sym_choices = ["D1", "C2"]
            if n % 5 in (0, 1):
                sym_choices.extend(["C5", "C5"])
            if n % 3 in (0, 1):
                sym_choices.append("C3")
            sym = str(rng.choice(sym_choices))
            xs, ys, ts = [], [], []
            if sym == "D1":
                # Bilateral mirror across x-axis
                n_axis = n % 2 + 2 * int(rng.integers(0, min(4, n // 2 + 1)))
                n_axis = min(n_axis, n)
                n_pairs = (n - n_axis) // 2
                n_axis = n - 2 * n_pairs
                for _ in range(n_axis):
                    xs.append(rng.uniform(-0.82, 0.82))
                    ys.append(0.0)
                    ts.append(0.0 if rng.random() < 0.5 else PI_5)
                for _ in range(n_pairs):
                    px = rng.uniform(-0.80, 0.80)
                    py = rng.uniform(0.05, 0.80)
                    if math.hypot(px, py) > 0.86:
                        sc = 0.86 / math.hypot(px, py)
                        px *= sc; py *= sc
                    pt = rng.uniform(0.0, TWO_PI_5)
                    xs.extend([px, px]); ys.extend([py, -py]); ts.extend([pt, -pt])
            else:
                k_rot = int(sym[1])
                has_center = (n % k_rot) == 1
                if has_center:
                    xs.append(0.0); ys.append(0.0); ts.append(rng.uniform(0.0, TWO_PI_5))
                orbits = (n - (1 if has_center else 0)) // k_rot
                for _ in range(orbits):
                    rad = math.sqrt(rng.random()) * 0.82
                    ang = rng.uniform(0.0, 2.0 * math.pi)
                    pt = rng.uniform(0.0, TWO_PI_5)
                    for m in range(k_rot):
                        da = 2.0 * math.pi * m / k_rot
                        xs.append(rad * math.cos(ang + da))
                        ys.append(rad * math.sin(ang + da))
                        ts.append(pt + da)
            x = np.array(xs[:n], dtype=np.float64) + rng.normal(0.0, 0.01 * a_guess, size=n)
            y = np.array(ys[:n], dtype=np.float64) + rng.normal(0.0, 0.01 * a_guess, size=n)
            th = np.mod(np.array(ts[:n], dtype=np.float64), TWO_PI_5)
            out[b] = np.concatenate([x, y, th, [a_guess * 0.55]])

        else:
            # Pure random disk + uniform orientation
            rad = np.sqrt(rng.random(n)) * 0.84
            ang = rng.random(n) * 2.0 * math.pi
            out[b] = np.concatenate([rad * np.cos(ang), rad * np.sin(ang), rng.random(n) * TWO_PI_5, [a_guess * rng.uniform(0.25, 0.65)]])

    return out


def propose_pentagon_moves(q_cur, pent_e, n, a, temps_norm, rng):
    """Energy-guided 2D pentagon MCMC moves including 36-deg (180-deg inversion) flips!"""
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
            # 35% chance to invert (180 deg = +pi/5 mod 2pi/5) one or more pentagons in the cluster!
            if rng.random() < 0.35:
                t[b, idx[: max(1, k // 2)]] += PI_5

        elif r < 0.50:
            # Dedicated 180-deg pentagon flip (pi/5) on 1-3 stressed pentagons + tiny neighborhood relax
            k = int(rng.integers(1, min(4, n) + 1))
            bad = rng.choice(n, size=k, replace=False, p=w)
            t[b, bad] += PI_5 + rng.normal(0.0, 0.08, size=k)
            x[b, bad] += rng.normal(0.0, 0.10 * a, size=k)
            y[b, bad] += rng.normal(0.0, 0.10 * a, size=k)

        elif r < 0.72:
            # Teleport 1-2 stressed pentagons into the emptiest pocket inside the unit circle
            k = 1 if rng.random() < 0.72 or n < 3 else 2
            bad = rng.choice(n, size=k, replace=False, p=w)
            rad = np.sqrt(rng.random(180)) * 0.92
            ang = rng.random(180) * 2.0 * math.pi
            px, py = rad * np.cos(ang), rad * np.sin(ang)
            d2 = (px[:, None] - x[b][None, :]) ** 2 + (py[:, None] - y[b][None, :]) ** 2
            clr = np.min(d2, axis=1)
            top_g = np.argsort(-clr)[: max(k + 3, 5)]
            pick = top_g[rng.choice(len(top_g), size=k, replace=False)]
            x[b, bad] = px[pick] + rng.normal(0.0, 0.05 * a, size=k)
            y[b, bad] = py[pick] + rng.normal(0.0, 0.05 * a, size=k)
            # Align flat edge outward if near boundary, else random
            phi = np.arctan2(y[b, bad], x[b, bad])
            t[b, bad] = np.where(np.hypot(x[b, bad], y[b, bad]) > 0.65, phi - PI_5, rng.uniform(0.0, TWO_PI_5, size=k)) + rng.normal(0.0, 0.10, size=k)

        elif r < 0.88:
            # Coherent Ice-Ray stripe alignment of a local neighborhood (alternating +0 / +pi/5!)
            anchor = int(rng.choice(n, p=w))
            lo_k = min(4, max(2, n // 2))
            hi_k = max(lo_k, min(10, max(n // 2, 2)))
            k = int(rng.integers(lo_k, hi_k + 1))
            d2 = (x[b] - x[b, anchor]) ** 2 + (y[b] - y[b, anchor]) ** 2
            idx = np.argsort(d2)[:k]
            ref = float(t[b, int(rng.integers(0, n))]) if rng.random() < 0.6 else float(rng.uniform(0.0, TWO_PI_5))
            flips = rng.choice([0.0, PI_5], size=k)
            t[b, idx] = ref + flips + rng.normal(0.0, 0.06, size=k)
            x[b, idx] += rng.normal(0.0, 0.08 * a, size=k)
            y[b, idx] += rng.normal(0.0, 0.08 * a, size=k)

        else:
            # Mild global thermal shake
            sp = rng.uniform(0.01, 0.04 + 0.14 * tn) * a
            st = rng.uniform(0.01, 0.05 + 0.22 * tn)
            x[b] += rng.normal(0.0, sp, size=n)
            y[b] += rng.normal(0.0, sp, size=n)
            t[b] += rng.normal(0.0, st, size=n)

        x[b], y[b] = _clamp_in_circle_np(x[b], y[b], max_r=0.95)
        t[b] = np.mod(t[b], TWO_PI_5)

    return q_new
