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
_cpu_polish_cache = {}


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
