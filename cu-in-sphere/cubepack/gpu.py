"""Vectorized JAX GPU kernels for 3D Cubes-in-a-Sphere:
- Batched Adam + L-BFGS inflation optimization
- Batched GPU Augmented Lagrangian (ALM) polish
- Fixed-s 3D GPU Parallel Tempering (Langevin melt + L-BFGS quench + 3D energy-guided moves)
- Slow 3D Crystallization + Constructive 3D Blueprints (lattice clips & rotated layers)
- Parallel float64 CPU SciPy ALM certification
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax
import jax.numpy as jnp
import optax

from cubepack.core import (
    CORNER_SIGNS,
    alm_polish,
    certify,
    normalize_z,
    quat_to_rotmat,
    random_init,
    unpack,
)


def _gpu_device():
    for d in jax.devices():
        if d.platform in ("gpu", "cuda"):
            return d
    return jax.devices()[0]


def _constraints_dt(z, n, triu_i, triu_j, dtype):
    """Dtype-flexible 3D constraints (8*n sphere corners + M 15-axis SAT overlaps)."""
    c = z[: 3 * n].reshape((n, 3))
    q = z[3 * n : 7 * n].reshape((n, 4))
    s = z[7 * n]
    qn = q / jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + jnp.array(1e-12, dtype=dtype))
    w, x, y, zv = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    r00 = 1.0 - 2.0 * (y * y + zv * zv)
    r01 = 2.0 * (x * y - zv * w)
    r02 = 2.0 * (x * zv + y * w)
    r10 = 2.0 * (x * y + zv * w)
    r11 = 1.0 - 2.0 * (x * x + zv * zv)
    r12 = 2.0 * (y * zv - x * w)
    r20 = 2.0 * (x * zv - y * w)
    r21 = 2.0 * (y * zv + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    R = jnp.stack(
        [
            jnp.stack([r00, r01, r02], axis=-1),
            jnp.stack([r10, r11, r12], axis=-1),
            jnp.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )
    cs = CORNER_SIGNS.astype(dtype)
    corners = c[:, None, :] + jnp.array(0.5, dtype=dtype) * s * jnp.einsum("nij,kj->nki", R, cs)
    c_sph = (jnp.sqrt(jnp.sum(corners * corners, axis=-1) + jnp.array(1e-12, dtype=dtype)) - jnp.array(1.0, dtype=dtype)).ravel()
    if n <= 1:
        return c_sph

    d = c[triu_j] - c[triu_i]
    Ai = jnp.swapaxes(R[triu_i], -1, -2)  # (M, 3, 3)
    Aj = jnp.swapaxes(R[triu_j], -1, -2)  # (M, 3, 3)

    faces = jnp.concatenate([Ai, Aj], axis=1)  # (M, 6, 3)
    half_s = jnp.array(0.5, dtype=dtype) * s
    hi_f = half_s * jnp.sum(jnp.abs(jnp.einsum("mak,mpk->map", faces, Ai)), axis=-1)
    hj_f = half_s * jnp.sum(jnp.abs(jnp.einsum("mak,mqk->maq", faces, Aj)), axis=-1)
    proj_f = jnp.abs(jnp.einsum("mak,mk->ma", faces, d))
    ov_f = hi_f + hj_f - proj_f

    cross = jnp.cross(Ai[:, :, None, :], Aj[:, None, :, :]).reshape((-1, 9, 3))
    norms = jnp.sqrt(jnp.sum(cross * cross, axis=-1) + jnp.array(1e-24, dtype=dtype))
    hi_e = half_s * jnp.sum(jnp.abs(jnp.einsum("mak,mpk->map", cross, Ai)), axis=-1)
    hj_e = half_s * jnp.sum(jnp.abs(jnp.einsum("mak,mqk->maq", cross, Aj)), axis=-1)
    proj_e = jnp.abs(jnp.einsum("mak,mk->ma", cross, d))
    eps = jnp.array(1e-5 if dtype == jnp.float32 else 1e-7, dtype=dtype)
    ov_e = jnp.where(norms > eps, (hi_e + hj_e - proj_e) / jnp.maximum(norms, eps), jnp.array(1e5, dtype=dtype))

    ov_all = jnp.concatenate([ov_f, ov_e], axis=1)
    c_ov = jnp.min(ov_all, axis=1)
    return jnp.concatenate([c_sph, c_ov])


def _fixed_s_energy(q_vec, s, n, triu_i, triu_j, dtype):
    """Smooth fixed-s overlap + sphere containment energy and per-cube stress."""
    z = jnp.concatenate([q_vec, jnp.array([s], dtype=dtype)])
    c = q_vec[: 3 * n].reshape((n, 3))
    q = q_vec[3 * n : 7 * n].reshape((n, 4))
    cv = _constraints_dt(z, n, triu_i, triu_j, dtype)
    pos = jnp.maximum(jnp.array(0.0, dtype=dtype), cv)
    q_reg = jnp.array(1e-5, dtype=dtype) * jnp.sum((jnp.sum(q * q, axis=-1) - 1.0) ** 2)
    c_sph = pos[: 8 * n].reshape((n, 8))
    cube_e = jnp.sum(c_sph * c_sph, axis=1)
    if n > 1:
        ov = pos[8 * n :]
        ov2 = ov * ov
        cube_e = cube_e.at[triu_i].add(ov2)
        cube_e = cube_e.at[triu_j].add(ov2)
    e_tot = jnp.sum(pos * pos) + q_reg
    max_v = jnp.max(cv)
    return e_tot, max_v, cube_e


def _normalize_q_jax(q_vec, n, dtype):
    c = q_vec[: 3 * n].reshape((n, 3))
    q = q_vec[3 * n : 7 * n].reshape((n, 4))
    cn = jnp.sqrt(jnp.sum(c * c, axis=-1, keepdims=True) + jnp.array(1e-12, dtype=dtype))
    c = jnp.where(cn > 0.96, c * (0.96 / cn), c)
    qn = jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + jnp.array(1e-12, dtype=dtype))
    q = q / qn
    return jnp.concatenate([c.ravel(), q.ravel()])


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
    adam_schedule=((25.0, 1.5e-2),),
    lbfgs_mus=(150.0, 1.5e3, 1.5e4, 1.5e5),
    adam_steps=140,
    lbfgs_steps=200,
    memory_size=12,
    dtype=jnp.float32,
):
    """Run vectorized Adam + L-BFGS inflation on a batch of cube packings."""
    dev = _gpu_device()
    key = (n, adam_schedule, lbfgs_mus, adam_steps, lbfgs_steps, memory_size, dtype)
    if key not in _batch_opt_cache:
        triu_i, triu_j = np.triu_indices(n, 1) if n > 1 else (np.array([], int), np.array([], int))

        def loss_fn(z, mu):
            cv = _constraints_dt(z, n, triu_i, triu_j, dtype)
            pos = jnp.maximum(jnp.array(0.0, dtype=dtype), cv)
            q = z[3 * n : 7 * n].reshape((n, 4))
            q_reg = jnp.array(1e-5, dtype=dtype) * jnp.sum((jnp.sum(q * q, axis=-1) - 1.0) ** 2)
            # Keep s positive
            s_reg = jnp.maximum(jnp.array(0.0, dtype=dtype), jnp.array(0.02, dtype=dtype) - z[7 * n]) ** 2
            return (-z[7 * n] + mu * (jnp.sum(pos * pos) + s_reg) + q_reg) / mu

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
                    zz = optax.apply_updates(zz, upd)
                    return (zz, st_), None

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
                    zz = optax.apply_updates(zz, upd)
                    return (zz, st_), None

                (z, _), _ = jax.lax.scan(l_step, (z, st), None, length=lbfgs_steps)

            mv = jnp.max(_constraints_dt(z, n, triu_i, triu_j, dtype))
            s_est = jnp.maximum(jnp.array(0.0, dtype=dtype), z[7 * n] - jnp.array(2.2, dtype=dtype) * jnp.maximum(jnp.array(0.0, dtype=dtype), mv))
            return s_est, mv, z

        _batch_opt_cache[key] = jax.jit(jax.vmap(solve_one))

    fn = _batch_opt_cache[key]
    z_j = jax.device_put(jnp.asarray(z0_batch, dtype=dtype), dev)
    s_j, v_j, z_out = fn(z_j)
    jax.block_until_ready(s_j)
    return np.asarray(s_j, dtype=np.float64), np.asarray(v_j, dtype=np.float64), np.asarray(z_out, dtype=np.float64)


def gpu_alm_batch(z0_batch, n, outer_iters=14, inner_steps=160, rho0=1e4):
    """Vectorized float64 GPU Augmented Lagrangian polish on a batch of packings."""
    dev = _gpu_device()
    dtype = jnp.float64
    key = (n, outer_iters, inner_steps, float(rho0))
    if key not in _gpu_alm_cache:
        triu_i, triu_j = np.triu_indices(n, 1) if n > 1 else (np.array([], int), np.array([], int))
        m_con = 8 * n + (n * (n - 1)) // 2

        def solve_one(z):
            lam = jnp.zeros(m_con, dtype=dtype)
            rho = jnp.array(rho0, dtype=dtype)

            def outer_body(carry, it):
                zz, lm, rh = carry

                def obj(x):
                    cv = _constraints_dt(x, n, triu_i, triu_j, dtype)
                    q = x[3 * n : 7 * n].reshape((n, 4))
                    q_reg = 1e-5 * jnp.sum((jnp.sum(q * q, axis=-1) - 1.0) ** 2)
                    return (-x[7 * n] + (0.5 / rh) * jnp.sum(jnp.maximum(0.0, lm + rh * cv) ** 2) + q_reg) / rh

                opt = optax.lbfgs(memory_size=16)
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
            s_est = jnp.maximum(0.0, z[7 * n] - 2.2 * jnp.maximum(0.0, mv))
            return s_est, mv, z

        _gpu_alm_cache[key] = jax.jit(jax.vmap(solve_one))

    fn = _gpu_alm_cache[key]
    z_norm = np.stack([normalize_z(z, n) for z in z0_batch], axis=0)
    z_j = jax.device_put(jnp.asarray(z_norm, dtype=dtype), dev)
    s_j, v_j, z_out = fn(z_j)
    jax.block_until_ready(s_j)
    s_np = np.asarray(s_j, dtype=np.float64)
    v_np = np.asarray(v_j, dtype=np.float64)
    z_np = np.asarray(z_out, dtype=np.float64)
    res = []
    for k in range(len(s_np)):
        sc, rv = certify(z_np[k], n)
        zk = normalize_z(z_np[k], n)
        zk[7 * n] = sc
        res.append((sc, rv, zk))
    res.sort(key=lambda r: -r[0])
    return res


def alm_polish_cpu_batch(zs, n, iters=18, rho0=3e4, maxiter=1800, max_workers=6):
    """Run high-precision float64 SciPy CPU ALM on a small batch of finalists."""
    def _one(z):
        zp = alm_polish(z, n, iters=iters, rho0=rho0, maxiter=maxiter)
        sc, rv = certify(zp, n)
        zp = normalize_z(zp, n)
        zp[7 * n] = sc
        return (sc, rv, zp)

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(zs)))) as ex:
        res = list(ex.map(_one, zs))
    res.sort(key=lambda r: -r[0])
    return res


def make_pt_kernels(n, melt_steps=100, quench_steps=160, memory_size=12, dtype=jnp.float32):
    """Build GPU Langevin thermal melt + L-BFGS quench kernels at fixed cube side s."""
    key = (n, melt_steps, quench_steps, memory_size, dtype)
    if key in _pt_cache:
        return _pt_cache[key]
    triu_i, triu_j = np.triu_indices(n, 1) if n > 1 else (np.array([], int), np.array([], int))

    def e_only(q_vec, s):
        e, _, _ = _fixed_s_energy(q_vec, s, n, triu_i, triu_j, dtype)
        return e

    def melt_one(q_vec, s, noise, lr, rng_key):
        opt = optax.adam(lr)
        st = opt.init(q_vec)
        vg = jax.value_and_grad(lambda x: e_only(x, s))

        def step(carry, _):
            x, st_, rk = carry
            rk, k1 = jax.random.split(rk)
            _, g = vg(x)
            upd, st_ = opt.update(g, st_, x)
            x = optax.apply_updates(x, upd)
            # Langevin noise: position scaled by s, quaternion noise slightly larger
            eps = jax.random.normal(k1, shape=x.shape, dtype=dtype)
            scale = jnp.concatenate([jnp.full(3 * n, noise * s, dtype=dtype), jnp.full(4 * n, noise * jnp.array(2.2, dtype=dtype), dtype=dtype)])
            x = _normalize_q_jax(x + eps * scale, n, dtype)
            return (x, st_, rk), None

        (q_out, _, _), _ = jax.lax.scan(step, (q_vec, st, rng_key), None, length=melt_steps)
        return q_out

    def quench_one(q_vec, s):
        opt = optax.lbfgs(memory_size=memory_size)
        st = opt.init(q_vec)
        vg = jax.value_and_grad(lambda x: e_only(x, s))

        def step(carry, _):
            x, st_ = carry
            val, g = vg(x)
            upd, st_ = opt.update(g, st_, x, value=val, grad=g, value_fn=lambda xx: e_only(xx, s))
            x = optax.apply_updates(x, upd)
            return (x, st_), None

        (q_out, _), _ = jax.lax.scan(step, (q_vec, st), None, length=quench_steps)
        q_out = _normalize_q_jax(q_out, n, dtype)
        e, mv, ce = _fixed_s_energy(q_out, s, n, triu_i, triu_j, dtype)
        return q_out, e, mv, ce

    melt_k = jax.jit(jax.vmap(melt_one, in_axes=(0, None, 0, None, 0)))
    quench_k = jax.jit(jax.vmap(quench_one, in_axes=(0, None)))
    _pt_cache[key] = (melt_k, quench_k)
    return melt_k, quench_k


def build_3d_blueprints(n, count, rng):
    """Construct diverse 3D initial seeds: cubic lattice clips, rotated horizontal layers, and random."""
    out = np.empty((count, 7 * n + 1), dtype=np.float64)
    # Approximate cube side for target density ~0.50..0.65
    s_guess = float(((4.0 / 3.0) * np.pi * 0.55 / max(n, 1)) ** (1.0 / 3.0))
    s_guess = min(s_guess, 2.0 / np.sqrt(3.0))

    for b in range(count):
        mode = b % 4
        if mode == 0:
            # 1. Axis-aligned or globally rotated cubic lattice clip inside sphere
            grid_rad = int(np.ceil(1.0 / max(s_guess, 0.15))) + 1
            coords = np.arange(-grid_rad, grid_rad + 1, dtype=np.float64)
            gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
            pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
            # Random half-cell shift (e.g. centered on vertex, edge, face, or cell center)
            shift = rng.choice([0.0, 0.5], size=3) + rng.normal(0.0, 0.08, size=3)
            pts = (pts + shift) * s_guess * rng.uniform(0.82, 0.96)
            d2 = np.sum(pts * pts, axis=1)
            pick = np.argsort(d2)[:n]
            c = pts[pick]
            # Global random SO(3) rotation + small per-cube jitter
            q0 = rng.normal(size=4)
            q0 /= np.linalg.norm(q0) + 1e-12
            q = np.tile(q0, (n, 1)) + rng.normal(0.0, rng.uniform(0.01, 0.18), size=(n, 4))
            q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
            c += rng.normal(0.0, 0.05 * s_guess, size=(n, 3))
            rmax = np.max(np.linalg.norm(c, axis=1))
            if rmax > 0.85:
                c *= 0.85 / rmax
            out[b] = np.concatenate([c.ravel(), q.ravel(), [s_guess * 0.65]])

        elif mode == 1:
            # 2. Horizontal cylindrical layers with independent z-axis rotations per layer
            n_layers = max(1, min(n, int(round(2.0 / max(s_guess, 0.25)))))
            if rng.random() < 0.5 and n_layers > 1:
                n_layers = max(1, n_layers + int(rng.choice([-1, 0, 1])))
            zs = np.linspace(-0.75, 0.75, n_layers) if n_layers > 1 else np.array([0.0])
            # Allocate cubes roughly proportional to cross-section area (1 - z^2)
            weights = np.maximum(0.15, 1.0 - zs ** 2)
            weights /= weights.sum()
            counts = np.floor(weights * n).astype(int)
            rem = n - counts.sum()
            for idx in np.argsort(-weights)[:rem]:
                counts[idx] += 1
            cs, qs = [], []
            for lz, cnt in zip(zs, counts):
                if cnt <= 0:
                    continue
                ang = rng.uniform(0.0, np.pi / 2.0)
                q_lay = np.array([np.cos(ang / 2.0), 0.0, 0.0, np.sin(ang / 2.0)])
                side = int(np.ceil(np.sqrt(cnt)))
                gx, gy = np.meshgrid(np.arange(side), np.arange(side))
                px = (gx.ravel() - 0.5 * (side - 1)) * s_guess * 0.90
                py = (gy.ravel() - 0.5 * (side - 1)) * s_guess * 0.90
                pick = np.argsort(px * px + py * py)[:cnt]
                ca, sa = np.cos(ang), np.sin(ang)
                rx = ca * px[pick] - sa * py[pick]
                ry = sa * px[pick] + ca * py[pick]
                for xk, yk in zip(rx, ry):
                    cs.append([xk, yk, lz])
                    qj = q_lay + rng.normal(0.0, 0.08, size=4)
                    qs.append(qj / (np.linalg.norm(qj) + 1e-12))
            c = np.array(cs, dtype=np.float64)
            q = np.array(qs, dtype=np.float64)
            rmax = np.max(np.linalg.norm(c, axis=1))
            if rmax > 0.85:
                c *= 0.85 / rmax
            out[b] = np.concatenate([c.ravel(), q.ravel(), [s_guess * 0.60]])

        else:
            # 3. Pure uniform 3D sphere + Haar SO(3) random starts
            out[b] = random_init(n, rng, s0=s_guess * rng.uniform(0.25, 0.65))

    return out


def propose_3d_moves(q_cur, cube_e, n, s, temps_norm, rng):
    """3D energy-guided MCMC proposals for Parallel Tempering chains."""
    C = q_cur.shape[0]
    q_new = q_cur.copy()
    for b in range(C):
        tn = float(temps_norm[b])
        c = q_new[b, : 3 * n].reshape((n, 3))
        q = q_new[b, 3 * n : 7 * n].reshape((n, 4))
        w = np.maximum(cube_e[b], 0.0) + 1e-10
        w /= w.sum()

        r = rng.random()
        if r < 0.35:
            # Local 3D cluster kick around highest-stress cube
            anchor = int(rng.choice(n, p=w))
            k_hi = max(2, min(int(round(3 + 5 * tn)), n))
            k = int(rng.integers(1, k_hi + 1))
            d2 = np.sum((c - c[anchor]) ** 2, axis=1)
            idx = np.argsort(d2)[:k]
            c[idx] += rng.normal(0.0, rng.uniform(0.04, 0.14 + 0.30 * tn) * s, size=(k, 3))
            q[idx] += rng.normal(0.0, rng.uniform(0.05, 0.20 + 0.55 * tn), size=(k, 4))
        elif r < 0.60:
            # Teleport 1 stressed cube to the emptiest 3D pocket inside the sphere
            bad = int(rng.choice(n, p=w))
            u = rng.normal(size=(180, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
            pts = u * (0.88 * (rng.random((180, 1)) ** (1.0 / 3.0)))
            d2 = np.sum((pts[:, None, :] - c[None, :, :]) ** 2, axis=-1)
            clr = np.min(d2, axis=1)
            top_g = pts[np.argsort(-clr)[:5]]
            pick = top_g[int(rng.integers(0, len(top_g)))]
            c[bad] = pick + rng.normal(0.0, 0.05 * s, size=3)
            q[bad] = rng.normal(size=4)
        elif r < 0.80:
            # Coherent orientation alignment of a 3D neighborhood to a neighbor's rotation
            anchor = int(rng.choice(n, p=w))
            k = int(rng.integers(2, max(3, min(8, n)) + 1))
            d2 = np.sum((c - c[anchor]) ** 2, axis=1)
            idx = np.argsort(d2)[:k]
            ref_q = q[int(rng.integers(0, n))] if rng.random() < 0.6 else rng.normal(size=4)
            ref_q = ref_q / (np.linalg.norm(ref_q) + 1e-12)
            q[idx] = ref_q + rng.normal(0.0, 0.08 + 0.15 * tn, size=(k, 4))
            c[idx] += rng.normal(0.0, 0.06 * s, size=(k, 3))
        else:
            # Global mild thermal shake
            c += rng.normal(0.0, rng.uniform(0.01, 0.04 + 0.12 * tn) * s, size=(n, 3))
            q += rng.normal(0.0, rng.uniform(0.02, 0.06 + 0.25 * tn), size=(n, 4))

        cn = np.linalg.norm(c, axis=1, keepdims=True)
        c = np.where(cn > 0.94, c * (0.94 / np.maximum(cn, 1e-12)), c)
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        q_new[b, : 3 * n] = c.ravel()
        q_new[b, 3 * n : 7 * n] = q.ravel()
    return q_new
