"""GPU-vectorized (jax.vmap + Adam/L-BFGS) batch optimizer + single-process float64 CPU polish."""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import jax
import jax.numpy as jnp
import optax
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

APO = float(np.sqrt(3) / 2)
_ANG = np.radians(30 + 60 * np.arange(6))
_NORMALS_NP = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)

_kernel_cache = {}
_homotopy_cache = {}
_gpu_alm_cache = {}
_cpu_polish_cache = {}
_cpu_alm_cache = {}


def _gpu_device():
    try:
        return jax.local_devices(backend="gpu")[0]
    except Exception:
        return jax.local_devices()[0]


def _cpu_device():
    return jax.local_devices(backend="cpu")[0]


def _penalty_and_viol(n, dtype):
    normals = jnp.asarray(_NORMALS_NP, dtype=dtype)
    apo = jnp.asarray(APO, dtype=dtype)
    idx_i, idx_j = np.triu_indices(n, 1)
    idx_i = jnp.asarray(idx_i)
    idx_j = jnp.asarray(idx_j)
    half = jnp.asarray(0.5, dtype=dtype)

    def penalty_one(z):
        x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n]
        c, sn = jnp.cos(t), jnp.sin(t)
        cen = jnp.stack([x, y], axis=1)
        u = jnp.stack([c, sn], axis=1)
        v = jnp.stack([-sn, c], axis=1)
        ext = half * s * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T))
        pen = jnp.sum(jax.nn.relu(cen @ normals.T + ext - apo) ** 2)
        if n > 1:
            d = cen[idx_j] - cen[idx_i]
            axes = jnp.stack([u[idx_i], v[idx_i], u[idx_j], v[idx_j]], axis=1)
            hi = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_i][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_i][:, None, :], axis=-1))
            )
            hj = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_j][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_j][:, None, :], axis=-1))
            )
            ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
            pen = pen + jnp.sum(jax.nn.relu(jnp.min(ov, axis=1)) ** 2)
        return pen

    def violation_one(z):
        x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n]
        c, sn = jnp.cos(t), jnp.sin(t)
        cen = jnp.stack([x, y], axis=1)
        u = jnp.stack([c, sn], axis=1)
        v = jnp.stack([-sn, c], axis=1)
        ext = half * s * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T))
        m = jnp.max(cen @ normals.T + ext - apo)
        if n > 1:
            d = cen[idx_j] - cen[idx_i]
            axes = jnp.stack([u[idx_i], v[idx_i], u[idx_j], v[idx_j]], axis=1)
            hi = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_i][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_i][:, None, :], axis=-1))
            )
            hj = half * s * (
                jnp.abs(jnp.sum(axes * u[idx_j][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_j][:, None, :], axis=-1))
            )
            ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
            m = jnp.maximum(m, jnp.max(jnp.min(ov, axis=1)))
        return m

    return penalty_one, violation_one


def _make_kernels(n, adam_steps=200, lbfgs_steps=160, memory_size=10, dtype=jnp.float32):
    penalty_one, violation_one = _penalty_and_viol(n, dtype)
    s_min = jnp.asarray(0.01, dtype=dtype)
    s_max = jnp.asarray(1.5, dtype=dtype)

    @jax.jit
    def adam_stage(zb, mu, lr):
        opt = optax.adam(lr)

        def one(z):
            st = opt.init(z)

            def body(carry, _):
                zz, state = carry
                g = jax.grad(lambda w: -w[3 * n] + mu * penalty_one(w))(zz)
                upd, new_state = opt.update(g, state, zz)
                zz_next = zz + upd
                zz_next = zz_next.at[3 * n].set(jnp.clip(zz_next[3 * n], s_min, s_max))
                ok = jnp.all(jnp.isfinite(zz_next))
                return (jnp.where(ok, zz_next, zz), new_state), None

            (z_out, _), _ = jax.lax.scan(body, (z, st), None, length=adam_steps)
            return z_out

        return jax.vmap(one)(zb)

    opt_l = optax.lbfgs(
        memory_size=memory_size,
        linesearch=optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=16, decrease_factor=0.5, increase_factor=1.5, store_grad=False
        ),
    )

    @jax.jit
    def lbfgs_stage(zb, mu):
        inv_mu = jnp.asarray(1.0, dtype=dtype) / mu

        def one(z):
            def loss_fn(w):
                return -inv_mu * w[3 * n] + penalty_one(w)

            vg = jax.value_and_grad(loss_fn)
            st = opt_l.init(z)

            def body(carry, _):
                zz, state = carry
                val, grad = vg(zz)
                upd, new_state = opt_l.update(
                    grad, state, zz, value=val, grad=grad, value_fn=loss_fn
                )
                zz_next = zz + upd
                zz_next = zz_next.at[3 * n].set(jnp.clip(zz_next[3 * n], s_min, s_max))
                ok = jnp.all(jnp.isfinite(zz_next))
                return (jnp.where(ok, zz_next, zz), new_state), None

            (z_out, _), _ = jax.lax.scan(body, (z, st), None, length=lbfgs_steps)
            return z_out

        return jax.vmap(one)(zb)

    @jax.jit
    def eval_batch(zb):
        def one(z):
            v = violation_one(z)
            s_c = jnp.maximum(
                jnp.asarray(0.0, dtype=dtype),
                z[3 * n] - jnp.asarray(2.0, dtype=dtype) * jnp.maximum(v, jnp.asarray(0.0, dtype=dtype)),
            )
            return s_c, v

        return jax.vmap(one)(zb)

    return adam_stage, lbfgs_stage, eval_batch


def batch_optimize(
    z0_batch,
    n,
    adam_schedule=((10.0, 2e-2), (60.0, 8e-3)),
    lbfgs_mus=(120.0, 1.2e3, 1.5e4),
    adam_steps=200,
    lbfgs_steps=160,
    memory_size=10,
    refine_top_k=128,
    refine_mus=(1e5, 1e6),
    use_f64=False,
):
    """Optimize a batch of initial packings (B, 3n+1) in parallel on GPU.

    Screens the full batch in float32, then refines the top `refine_top_k` candidates
    in float64 on GPU so elite ranking is accurate to ~6 digits.
    """
    dtype = jnp.float64 if use_f64 else jnp.float32
    key = (n, adam_steps, lbfgs_steps, memory_size, use_f64)
    if key not in _kernel_cache:
        _kernel_cache[key] = _make_kernels(
            n, adam_steps=adam_steps, lbfgs_steps=lbfgs_steps, memory_size=memory_size, dtype=dtype
        )
    adam_stage, lbfgs_stage, eval_batch = _kernel_cache[key]
    dev = _gpu_device()

    z = jax.device_put(jnp.asarray(z0_batch, dtype=dtype), dev)
    for mu, lr in adam_schedule:
        z = adam_stage(
            z,
            jax.device_put(jnp.asarray(mu, dtype=dtype), dev),
            jax.device_put(jnp.asarray(lr, dtype=dtype), dev),
        )
    for mu in lbfgs_mus:
        z = lbfgs_stage(z, jax.device_put(jnp.asarray(mu, dtype=dtype), dev))
    s_cert, viol = eval_batch(z)
    jax.block_until_ready(s_cert)

    s_np = np.asarray(s_cert, dtype=np.float64)
    v_np = np.asarray(viol, dtype=np.float64)
    z_np = np.asarray(z, dtype=np.float64)

    if refine_top_k and not use_f64 and len(z_np) > 0:
        # Rank strictly by feasible certified side length (s - 2*max(v, 0))
        score = np.where(np.isfinite(s_np), s_np, -1.0)
        k = min(refine_top_k, len(z_np))
        top_idx = np.argpartition(-score, k - 1)[:k]
        z_top = z_np[top_idx]
        key64 = (n, adam_steps, lbfgs_steps, memory_size, True)
        if key64 not in _kernel_cache:
            _kernel_cache[key64] = _make_kernels(
                n, adam_steps=adam_steps, lbfgs_steps=lbfgs_steps, memory_size=memory_size, dtype=jnp.float64
            )
        _, lbfgs64, eval64 = _kernel_cache[key64]
        zt = jax.device_put(jnp.asarray(z_top, dtype=jnp.float64), dev)
        for mu in refine_mus:
            zt = lbfgs64(zt, jax.device_put(jnp.asarray(mu, dtype=jnp.float64), dev))
        sc64, v64 = eval64(zt)
        jax.block_until_ready(sc64)
        return (
            np.asarray(sc64, dtype=np.float64),
            np.asarray(v64, dtype=np.float64),
            np.asarray(zt, dtype=np.float64),
        )

    return s_np, v_np, z_np


def _cpu_polish_fns(n):
    if n not in _cpu_polish_cache:
        cpu = _cpu_device()
        with jax.default_device(cpu):
            penalty_one, violation_one = _penalty_and_viol(n, jnp.float64)
            vg = jax.jit(jax.value_and_grad(lambda z, mu: -z[3 * n] + mu * penalty_one(z)))
            vf = jax.jit(violation_one)
            # Warmup compilation once on CPU before spawning threads
            dummy = jax.device_put(jnp.zeros(3 * n + 1, dtype=jnp.float64), cpu)
            vg(dummy, jax.device_put(jnp.float64(1e5), cpu))
            vf(dummy)
        _cpu_polish_cache[n] = (vg, vf, cpu)
    return _cpu_polish_cache[n]


def polish_cpu_batch(z_batch, n, mus=(1e5, 1e6, 1e7, 1e8, 1e9), maxiter=1200, max_workers=12):
    """Polish a list/array of packings in exact float64 on CPU threads (zero subprocess overhead)."""
    vg, vf, cpu = _cpu_polish_fns(n)
    mus_dev = [jax.device_put(np.float64(m), cpu) for m in mus]

    def one(z0):
        with jax.default_device(cpu):
            z = np.array(z0, dtype=np.float64, copy=True)
            for mu_d in mus_dev:
                def fun(w):
                    val, grad = vg(jax.device_put(np.asarray(w, dtype=np.float64), cpu), mu_d)
                    return float(val), np.asarray(grad, dtype=np.float64)
                r = minimize(
                    fun, z, jac=True, method="L-BFGS-B",
                    options=dict(maxiter=maxiter, maxcor=25, ftol=1e-15, gtol=1e-10),
                )
                z = r.x
            v = float(vf(jax.device_put(np.asarray(z, dtype=np.float64), cpu)))
            s_cert = max(0.0, float(z[3 * n]) - 2.0 * max(v, 0.0))
            return s_cert, v, z.tolist()

    with ThreadPoolExecutor(max_workers=min(max_workers, len(z_batch))) as ex:
        results = list(ex.map(one, z_batch))
    results.sort(key=lambda r: -r[0])
    return results


def _make_homotopy_kernels(n, adam_steps=180, lbfgs_steps=160, memory_size=10, dtype=jnp.float32):
    normals = jnp.asarray(_NORMALS_NP, dtype=dtype)
    apo = jnp.asarray(APO, dtype=dtype)
    idx_i, idx_j = np.triu_indices(n, 1)
    idx_i = jnp.asarray(idx_i)
    idx_j = jnp.asarray(idx_j)
    half = jnp.asarray(0.5, dtype=dtype)
    eps = jnp.asarray(1e-10, dtype=dtype)
    s_min = jnp.asarray(0.01, dtype=dtype)
    s_max = jnp.asarray(1.5, dtype=dtype)

    def rounded_penalty_one(z, alpha):
        x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n]
        s_in = (jnp.asarray(1.0, dtype=dtype) - alpha) * s
        r = half * alpha * s
        c, sn = jnp.cos(t), jnp.sin(t)
        cen = jnp.stack([x, y], axis=1)
        u = jnp.stack([c, sn], axis=1)
        v = jnp.stack([-sn, c], axis=1)
        ext = half * s_in * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T)) + r
        pen = jnp.sum(jax.nn.relu(cen @ normals.T + ext - apo) ** 2)
        if n > 1:
            d = cen[idx_j] - cen[idx_i]
            d_hat = d / jnp.sqrt(jnp.sum(d * d, axis=-1, keepdims=True) + eps)
            axes = jnp.stack([u[idx_i], v[idx_i], u[idx_j], v[idx_j], d_hat], axis=1)
            hi = half * s_in * (
                jnp.abs(jnp.sum(axes * u[idx_i][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_i][:, None, :], axis=-1))
            ) + r
            hj = half * s_in * (
                jnp.abs(jnp.sum(axes * u[idx_j][:, None, :], axis=-1))
                + jnp.abs(jnp.sum(axes * v[idx_j][:, None, :], axis=-1))
            ) + r
            ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
            pen = pen + jnp.sum(jax.nn.relu(jnp.min(ov, axis=1)) ** 2)
        return pen

    @jax.jit
    def adam_h(zb, mu, lr, alpha):
        opt = optax.adam(lr)

        def one(z):
            st = opt.init(z)

            def body(carry, _):
                zz, state = carry
                g = jax.grad(lambda w: -w[3 * n] + mu * rounded_penalty_one(w, alpha))(zz)
                upd, new_state = opt.update(g, state, zz)
                zz_next = zz + upd
                zz_next = zz_next.at[3 * n].set(jnp.clip(zz_next[3 * n], s_min, s_max))
                ok = jnp.all(jnp.isfinite(zz_next))
                return (jnp.where(ok, zz_next, zz), new_state), None

            (z_out, _), _ = jax.lax.scan(body, (z, st), None, length=adam_steps)
            return z_out

        return jax.vmap(one)(zb)

    opt_l = optax.lbfgs(
        memory_size=memory_size,
        linesearch=optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=16, decrease_factor=0.5, increase_factor=1.5, store_grad=False
        ),
    )

    @jax.jit
    def lbfgs_h(zb, mu, alpha):
        inv_mu = jnp.asarray(1.0, dtype=dtype) / mu

        def one(z):
            def loss_fn(w):
                return -inv_mu * w[3 * n] + rounded_penalty_one(w, alpha)

            vg = jax.value_and_grad(loss_fn)
            st = opt_l.init(z)

            def body(carry, _):
                zz, state = carry
                val, grad = vg(zz)
                upd, new_state = opt_l.update(
                    grad, state, zz, value=val, grad=grad, value_fn=loss_fn
                )
                zz_next = zz + upd
                zz_next = zz_next.at[3 * n].set(jnp.clip(zz_next[3 * n], s_min, s_max))
                ok = jnp.all(jnp.isfinite(zz_next))
                return (jnp.where(ok, zz_next, zz), new_state), None

            (z_out, _), _ = jax.lax.scan(body, (z, st), None, length=lbfgs_steps)
            return z_out

        return jax.vmap(one)(zb)

    return adam_h, lbfgs_h


def homotopy_optimize(
    z0_batch,
    n,
    alphas=(1.0, 0.55, 0.25, 0.08, 0.0),
    refine_top_k=128,
    refine_mus=(1e5, 1e6),
):
    """Circle-to-square homotopy on GPU: inflate circles (alpha=1) and smoothly sharpen corners to exact squares (alpha=0)."""
    dev = _gpu_device()
    key = (n, 180, 160, 10)
    if key not in _homotopy_cache:
        _homotopy_cache[key] = _make_homotopy_kernels(n, adam_steps=180, lbfgs_steps=160, memory_size=10, dtype=jnp.float32)
    adam_h, lbfgs_h = _homotopy_cache[key]

    z = jax.device_put(jnp.asarray(z0_batch, dtype=jnp.float32), dev)
    # Stage 1: inflate circles cleanly from tiny s
    z = adam_h(z, jax.device_put(jnp.float32(15.0), dev), jax.device_put(jnp.float32(2e-2), dev), jax.device_put(jnp.float32(alphas[0]), dev))
    z = lbfgs_h(z, jax.device_put(jnp.float32(200.0), dev), jax.device_put(jnp.float32(alphas[0]), dev))
    # Stage 2: smoothly morph circles -> rounded squares -> sharp squares
    mus = (400.0, 1.5e3, 6e3, 2e4)
    for alpha, mu in zip(alphas[1:], mus):
        z = lbfgs_h(z, jax.device_put(jnp.float32(mu), dev), jax.device_put(jnp.float32(alpha), dev))

    # Evaluate exact sharp-square feasibility and refine top_k in float64 on GPU
    key32 = (n, 200, 200, 12, False)
    if key32 not in _kernel_cache:
        _kernel_cache[key32] = _make_kernels(n, adam_steps=200, lbfgs_steps=200, memory_size=12, dtype=jnp.float32)
    _, _, eval32 = _kernel_cache[key32]
    sc32, _ = eval32(z)
    jax.block_until_ready(sc32)

    s_np = np.asarray(sc32, dtype=np.float64)
    z_np = np.asarray(z, dtype=np.float64)
    score = np.where(np.isfinite(s_np), s_np, -1.0)
    k = min(refine_top_k, len(z_np))
    top_idx = np.argpartition(-score, k - 1)[:k]

    key64 = (n, 200, 200, 12, True)
    if key64 not in _kernel_cache:
        _kernel_cache[key64] = _make_kernels(n, adam_steps=200, lbfgs_steps=200, memory_size=12, dtype=jnp.float64)
    _, lbfgs64, eval64 = _kernel_cache[key64]
    zt = jax.device_put(jnp.asarray(z_np[top_idx], dtype=jnp.float64), dev)
    for mu in refine_mus:
        zt = lbfgs64(zt, jax.device_put(jnp.float64(mu), dev))
    sc64, v64 = eval64(zt)
    jax.block_until_ready(sc64)
    return (
        np.asarray(sc64, dtype=np.float64),
        np.asarray(v64, dtype=np.float64),
        np.asarray(zt, dtype=np.float64),
    )


def _cpu_alm_fns(n):
    if n not in _cpu_alm_cache:
        cpu = _cpu_device()
        with jax.default_device(cpu):
            normals = jnp.asarray(_NORMALS_NP, dtype=jnp.float64)
            apo = jnp.asarray(APO, dtype=jnp.float64)
            idx_i, idx_j = np.triu_indices(n, 1)
            idx_i = jnp.asarray(idx_i)
            idx_j = jnp.asarray(idx_j)

            def constraints_one(z):
                x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n]
                c, sn = jnp.cos(t), jnp.sin(t)
                cen = jnp.stack([x, y], axis=1)
                u = jnp.stack([c, sn], axis=1)
                v = jnp.stack([-sn, c], axis=1)
                ext = 0.5 * s * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T))
                c_hex = (cen @ normals.T + ext - apo).ravel()
                if n <= 1:
                    return c_hex
                d = cen[idx_j] - cen[idx_i]
                axes = jnp.stack([u[idx_i], v[idx_i], u[idx_j], v[idx_j]], axis=1)
                hi = 0.5 * s * (
                    jnp.abs(jnp.sum(axes * u[idx_i][:, None, :], axis=-1))
                    + jnp.abs(jnp.sum(axes * v[idx_i][:, None, :], axis=-1))
                )
                hj = 0.5 * s * (
                    jnp.abs(jnp.sum(axes * u[idx_j][:, None, :], axis=-1))
                    + jnp.abs(jnp.sum(axes * v[idx_j][:, None, :], axis=-1))
                )
                ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
                return jnp.concatenate([c_hex, jnp.min(ov, axis=1)])

            def alm_loss(z, lam, rho):
                c = constraints_one(z)
                return -z[3 * n] + (0.5 / rho) * jnp.sum(jnp.maximum(0.0, lam + rho * c) ** 2)

            cf = jax.jit(constraints_one)
            vg = jax.jit(jax.value_and_grad(alm_loss))
            dummy = jax.device_put(np.zeros(3 * n + 1, dtype=np.float64), cpu)
            c0 = cf(dummy)
            vg(dummy, jax.device_put(np.zeros(len(c0), dtype=np.float64), cpu), jax.device_put(np.float64(1e4), cpu))
        _cpu_alm_cache[n] = (cf, vg, len(c0), cpu)
    return _cpu_alm_cache[n]


def alm_polish_cpu_batch(z_batch, n, iters=18, rho0=1e4, maxiter=1500, max_workers=10):
    """Exact float64 Augmented Lagrangian polish on CPU threads (glides along active contacts)."""
    cf, vg, m, cpu = _cpu_alm_fns(n)

    def one(z0):
        with jax.default_device(cpu):
            z = np.array(z0, dtype=np.float64, copy=True)
            lam = np.zeros(m, dtype=np.float64)
            rho = float(rho0)
            cv0 = np.asarray(cf(jax.device_put(z, cpu)), dtype=np.float64)
            v0 = float(np.max(cv0))
            best_s = max(0.0, float(z[3 * n]) - 2.0 * max(v0, 0.0))
            best_v = v0
            best_z = z.copy()
            for it in range(iters):
                ld = jax.device_put(lam, cpu)
                rd = jax.device_put(np.float64(rho), cpu)
                def fun(w):
                    val, grad = vg(jax.device_put(np.asarray(w, dtype=np.float64), cpu), ld, rd)
                    return float(val), np.asarray(grad, dtype=np.float64)
                r = minimize(
                    fun, z, jac=True, method="L-BFGS-B",
                    options=dict(maxiter=maxiter, maxcor=35, ftol=1e-16, gtol=1e-12),
                )
                z = r.x
                cv = np.asarray(cf(jax.device_put(z, cpu)), dtype=np.float64)
                v = float(np.max(cv))
                lam = np.maximum(0.0, lam + rho * cv)
                if v > 1e-10 and it % 3 == 2:
                    rho = min(rho * 4.0, 1e9)
                sc = max(0.0, float(z[3 * n]) - 2.0 * max(v, 0.0))
                if sc > best_s:
                    best_s, best_v, best_z = sc, v, z.copy()
            return best_s, best_v, best_z.tolist()

    with ThreadPoolExecutor(max_workers=min(max_workers, len(z_batch))) as ex:
        results = list(ex.map(one, z_batch))
    results.sort(key=lambda r: -r[0])
    return results


def _make_gpu_alm_kernels(n, inner_steps=140, memory_size=12):
    normals = jnp.asarray(_NORMALS_NP, dtype=jnp.float64)
    apo = jnp.asarray(APO, dtype=jnp.float64)
    idx_i, idx_j = np.triu_indices(n, 1)
    idx_i = jnp.asarray(idx_i)
    idx_j = jnp.asarray(idx_j)
    s_min = jnp.float64(0.01)
    s_max = jnp.float64(1.5)

    def constraints_one(z):
        x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n]
        c, sn = jnp.cos(t), jnp.sin(t)
        cen = jnp.stack([x, y], axis=1)
        u = jnp.stack([c, sn], axis=1)
        v = jnp.stack([-sn, c], axis=1)
        ext = 0.5 * s * (jnp.abs(u @ normals.T) + jnp.abs(v @ normals.T))
        c_hex = (cen @ normals.T + ext - apo).ravel()
        if n <= 1:
            return c_hex
        d = cen[idx_j] - cen[idx_i]
        axes = jnp.stack([u[idx_i], v[idx_i], u[idx_j], v[idx_j]], axis=1)
        hi = 0.5 * s * (
            jnp.abs(jnp.sum(axes * u[idx_i][:, None, :], axis=-1))
            + jnp.abs(jnp.sum(axes * v[idx_i][:, None, :], axis=-1))
        )
        hj = 0.5 * s * (
            jnp.abs(jnp.sum(axes * u[idx_j][:, None, :], axis=-1))
            + jnp.abs(jnp.sum(axes * v[idx_j][:, None, :], axis=-1))
        )
        ov = hi + hj - jnp.abs(jnp.sum(axes * d[:, None, :], axis=-1))
        return jnp.concatenate([c_hex, jnp.min(ov, axis=1)])

    opt_l = optax.lbfgs(
        memory_size=memory_size,
        linesearch=optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=16, decrease_factor=0.5, increase_factor=1.5, store_grad=False
        ),
    )

    @jax.jit
    def alm_step(zb, ub, rho):
        """One outer ALM step using scaled dual u = lam / rho (O(1) Hessian for all rho)."""
        inv_rho = jnp.float64(1.0) / rho

        def one(z, u_dual):
            def loss_fn(w):
                c = constraints_one(w)
                return -inv_rho * w[3 * n] + 0.5 * jnp.sum(jnp.maximum(0.0, u_dual + c) ** 2)

            vg = jax.value_and_grad(loss_fn)
            st = opt_l.init(z)

            def body(carry, _):
                zz, state = carry
                val, grad = vg(zz)
                upd, new_state = opt_l.update(
                    grad, state, zz, value=val, grad=grad, value_fn=loss_fn
                )
                zz_next = zz + upd
                zz_next = zz_next.at[3 * n].set(jnp.clip(zz_next[3 * n], s_min, s_max))
                ok = jnp.all(jnp.isfinite(zz_next))
                return (jnp.where(ok, zz_next, zz), new_state), None

            (z_out, _), _ = jax.lax.scan(body, (z, st), None, length=inner_steps)
            c_out = constraints_one(z_out)
            u_new = jnp.maximum(0.0, u_dual + c_out)
            v_out = jnp.max(c_out)
            s_c = jnp.maximum(0.0, z_out[3 * n] - 2.0 * jnp.maximum(v_out, 0.0))
            return z_out, u_new, s_c, v_out

        return jax.vmap(one)(zb, ub)

    m_con = 6 * n + (n * (n - 1)) // 2
    return alm_step, m_con


def gpu_alm_batch(z_batch, n, outer_iters=10, inner_steps=140, rho0=1e4, rho_mult=3.0):
    """GPU-batched float64 Augmented Lagrangian polish for B elites simultaneously."""
    dev = _gpu_device()
    key = (n, inner_steps)
    if key not in _gpu_alm_cache:
        _gpu_alm_cache[key] = _make_gpu_alm_kernels(n, inner_steps=inner_steps)
    alm_step, m_con = _gpu_alm_cache[key]

    z_np = np.asarray(z_batch, dtype=np.float64)
    B = len(z_np)
    zb = jax.device_put(jnp.asarray(z_np, dtype=jnp.float64), dev)
    ub = jax.device_put(jnp.zeros((B, m_con), dtype=jnp.float64), dev)
    rho = float(rho0)

    best_s = np.full(B, -1.0, dtype=np.float64)
    best_v = np.full(B, 1.0, dtype=np.float64)
    best_z = z_np.copy()

    for it in range(outer_iters):
        zb, ub, sc, vv = alm_step(zb, ub, jax.device_put(jnp.float64(rho), dev))
        jax.block_until_ready(sc)
        sc_np = np.asarray(sc, dtype=np.float64)
        vv_np = np.asarray(vv, dtype=np.float64)
        z_cur = np.asarray(zb, dtype=np.float64)
        better = np.isfinite(sc_np) & (sc_np > best_s)
        best_s = np.where(better, sc_np, best_s)
        best_v = np.where(better, vv_np, best_v)
        best_z[better] = z_cur[better]
        if it % 3 == 2 and rho < 1e8:
            rho = min(rho * rho_mult, 1e8)
            ub = ub / jax.device_put(jnp.float64(rho_mult), dev)

    order = np.argsort(-best_s)
    return [(float(best_s[i]), float(best_v[i]), best_z[i].tolist()) for i in order]
