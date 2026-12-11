"""Symmetry-constrained GPU optimization for square packings in a regular hexagon.

Optimizes directly in reduced symmetry subspaces (C2, C3, C6, D1v, D1h, D2) via
pure-JAX `expand(u) -> z` maps, then lifts the best symmetric packings to full
unconstrained space for symmetry-breaking refinement and exact float64 polishing.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax
import jax.numpy as jnp
import optax

from .gpu import APO, _gpu_device, _penalty_and_viol

jax.config.update("jax_enable_x64", True)

_sym_kernel_cache = {}


def _rot_mats(k, dtype):
    angles = [2.0 * np.pi * j / k for j in range(k)]
    cs = [jnp.asarray(np.cos(a), dtype=dtype) for a in angles]
    ss = [jnp.asarray(np.sin(a), dtype=dtype) for a in angles]
    return angles, cs, ss


def _make_expander(n, group, on_axis=0, axis_diag=False, dtype=jnp.float32):
    """Return (dim_u, expand_fn, init_fn) for a symmetry group.

    Convention: last coordinate u[-1] is ALWAYS the square side length `s`.
    """
    if group in ("c2", "c3", "c6"):
        order = {"c2": 2, "c3": 3, "c6": 6}[group]
        rem = n % order
        if rem not in (0, 1):
            return None
        k = n // order
        dim_u = 3 * k + (1 if rem else 0) + 1
        angles, cs, ss = _rot_mats(order, dtype)
        ang_arr = [jnp.asarray(a, dtype=dtype) for a in angles]

        def expand(u):
            bx = u[:k]
            by = u[k:2 * k]
            bt = u[2 * k:3 * k]
            xs, ys, ts = [], [], []
            for j in range(order):
                xs.append(cs[j] * bx - ss[j] * by)
                ys.append(ss[j] * bx + cs[j] * by)
                ts.append(bt + ang_arr[j])
            if rem:
                xs.append(jnp.zeros((1,), dtype=dtype))
                ys.append(jnp.zeros((1,), dtype=dtype))
                ts.append(u[3 * k:3 * k + 1])
            return jnp.concatenate([jnp.concatenate(xs), jnp.concatenate(ys), jnp.concatenate(ts), u[-1:]])

        def init_batch(B, rng):
            r = np.sqrt(rng.random((B, k))) * 0.82
            a = rng.random((B, k)) * (2.0 * np.pi / order)
            bx = r * np.cos(a)
            by = r * np.sin(a)
            bt = rng.random((B, k)) * (np.pi / 2)
            parts = [bx, by, bt]
            if rem:
                parts.append(rng.random((B, 1)) * (np.pi / 2))
            parts.append(np.full((B, 1), 0.02))
            return np.concatenate(parts, axis=1)

        return dim_u, expand, init_batch

    if group in ("d1v", "d1h"):
        # Mirror across x=0 (d1v, edge-to-edge) or y=0 (d1h, vertex-to-vertex)
        if on_axis < 0 or on_axis > n or (n - on_axis) % 2 != 0:
            return None
        k = (n - on_axis) // 2
        m = on_axis
        dim_u = 3 * k + m + 1
        axis_theta = jnp.asarray(np.pi / 4 if axis_diag else 0.0, dtype=dtype)

        def expand(u):
            bx = u[:k]
            by = u[k:2 * k]
            bt = u[2 * k:3 * k]
            ax_coord = u[3 * k:3 * k + m]
            if group == "d1v":
                xs = [bx, -bx]
                ys = [by, by]
                ts = [bt, -bt]
                if m:
                    xs.append(jnp.zeros((m,), dtype=dtype))
                    ys.append(ax_coord)
                    ts.append(jnp.full((m,), axis_theta, dtype=dtype))
            else:
                xs = [bx, bx]
                ys = [by, -by]
                ts = [bt, -bt]
                if m:
                    xs.append(ax_coord)
                    ys.append(jnp.zeros((m,), dtype=dtype))
                    ts.append(jnp.full((m,), axis_theta, dtype=dtype))
            return jnp.concatenate([jnp.concatenate(xs), jnp.concatenate(ys), jnp.concatenate(ts), u[-1:]])

        def init_batch(B, rng):
            r = np.sqrt(rng.random((B, k))) * 0.82
            a = rng.random((B, k)) * np.pi - (np.pi / 2 if group == "d1v" else 0.0)
            bx = r * np.cos(a)
            by = r * np.sin(a)
            bt = rng.random((B, k)) * (np.pi / 2)
            parts = [bx, by, bt]
            if m:
                lim = APO * 0.85 if group == "d1v" else 0.85
                parts.append(rng.uniform(-lim, lim, size=(B, m)))
            parts.append(np.full((B, 1), 0.02))
            return np.concatenate(parts, axis=1)

        return dim_u, expand, init_batch

    if group == "d2":
        # Both x=0 and y=0 mirrors (4-fold dihedral)
        # on_axis encodes (mx, my, center) via tuple
        mx, my, ctr = on_axis
        rem = n - 2 * mx - 2 * my - ctr
        if rem < 0 or rem % 4 != 0:
            return None
        k = rem // 4
        dim_u = 3 * k + mx + my + 1
        axis_theta = jnp.asarray(np.pi / 4 if axis_diag else 0.0, dtype=dtype)

        def expand(u):
            bx = u[:k]
            by = u[k:2 * k]
            bt = u[2 * k:3 * k]
            ax_x = u[3 * k:3 * k + mx]
            ax_y = u[3 * k + mx:3 * k + mx + my]
            xs = [bx, -bx, bx, -bx]
            ys = [by, by, -by, -by]
            ts = [bt, -bt, -bt, bt]
            if mx:
                xs.extend([ax_x, -ax_x])
                ys.extend([jnp.zeros((mx,), dtype=dtype)] * 2)
                ts.extend([jnp.full((mx,), axis_theta, dtype=dtype)] * 2)
            if my:
                xs.extend([jnp.zeros((my,), dtype=dtype)] * 2)
                ys.extend([ax_y, -ax_y])
                ts.extend([jnp.full((my,), axis_theta, dtype=dtype)] * 2)
            if ctr:
                xs.append(jnp.zeros((1,), dtype=dtype))
                ys.append(jnp.zeros((1,), dtype=dtype))
                ts.append(jnp.full((1,), axis_theta, dtype=dtype))
            return jnp.concatenate([jnp.concatenate(xs), jnp.concatenate(ys), jnp.concatenate(ts), u[-1:]])

        def init_batch(B, rng):
            bx = rng.uniform(0.05, 0.80, size=(B, k))
            by = rng.uniform(0.05, 0.72, size=(B, k))
            bt = rng.random((B, k)) * (np.pi / 2)
            parts = [bx, by, bt]
            if mx:
                parts.append(rng.uniform(0.08, 0.82, size=(B, mx)))
            if my:
                parts.append(rng.uniform(0.08, 0.75, size=(B, my)))
            parts.append(np.full((B, 1), 0.02))
            return np.concatenate(parts, axis=1)

        return dim_u, expand, init_batch

    return None


def _make_sym_kernels(n, spec, adam_steps=220, lbfgs_steps=180, dtype=jnp.float32):
    group, on_axis, axis_diag = spec
    exp = _make_expander(n, group, on_axis=on_axis, axis_diag=axis_diag, dtype=dtype)
    if exp is None:
        return None
    dim_u, expand, init_batch = exp
    penalty_one, violation_one = _penalty_and_viol(n, dtype)
    s_min = jnp.asarray(0.01, dtype=dtype)
    s_max = jnp.asarray(1.5, dtype=dtype)

    @jax.jit
    def adam_stage(ub, mu, lr):
        opt = optax.adam(lr)

        def one(u):
            st = opt.init(u)

            def body(carry, _):
                uu, state = carry
                g = jax.grad(lambda w: -w[-1] + mu * penalty_one(expand(w)))(uu)
                upd, new_state = opt.update(g, state, uu)
                uu_next = uu + upd
                uu_next = uu_next.at[-1].set(jnp.clip(uu_next[-1], s_min, s_max))
                ok = jnp.all(jnp.isfinite(uu_next))
                return (jnp.where(ok, uu_next, uu), new_state), None

            (u_out, _), _ = jax.lax.scan(body, (u, st), None, length=adam_steps)
            return u_out

        return jax.vmap(one)(ub)

    opt_l = optax.lbfgs(
        memory_size=10,
        linesearch=optax.scale_by_backtracking_linesearch(
            max_backtracking_steps=16, decrease_factor=0.5, increase_factor=1.5, store_grad=False
        ),
    )

    @jax.jit
    def lbfgs_stage(ub, mu):
        inv_mu = jnp.asarray(1.0, dtype=dtype) / mu

        def one(u):
            def loss_fn(w):
                return -inv_mu * w[-1] + penalty_one(expand(w))

            vg = jax.value_and_grad(loss_fn)
            st = opt_l.init(u)

            def body(carry, _):
                uu, state = carry
                val, grad = vg(uu)
                upd, new_state = opt_l.update(
                    grad, state, uu, value=val, grad=grad, value_fn=loss_fn
                )
                uu_next = uu + upd
                uu_next = uu_next.at[-1].set(jnp.clip(uu_next[-1], s_min, s_max))
                ok = jnp.all(jnp.isfinite(uu_next))
                return (jnp.where(ok, uu_next, uu), new_state), None

            (u_out, _), _ = jax.lax.scan(body, (u, st), None, length=lbfgs_steps)
            return u_out

        return jax.vmap(one)(ub)

    @jax.jit
    def eval_and_expand(ub):
        def one(u):
            z = expand(u)
            v = violation_one(z)
            s_c = jnp.maximum(
                jnp.asarray(0.0, dtype=dtype),
                z[3 * n] - jnp.asarray(2.0, dtype=dtype) * jnp.maximum(v, jnp.asarray(0.0, dtype=dtype)),
            )
            return s_c, v, z

        return jax.vmap(one)(ub)

    return adam_stage, lbfgs_stage, eval_and_expand, init_batch


def default_specs_for_n(n, compact=False, ultra=False):
    """Return a curated high-yield list of (group, on_axis, axis_diag) symmetry specs valid for n."""
    specs = []
    if n % 6 in (0, 1) and n >= 6:
        specs.append(("c6", 0, False))
    if n % 3 in (0, 1) and n >= 3:
        specs.append(("c3", 0, False))
    specs.append(("c2", 0, False))

    start_m = n % 2
    if ultra:
        # 4-5 highest-yield groups for very large n (61..100)
        specs.append(("d1v", start_m, False))
        specs.append(("d1h", start_m, False))
        return specs
    if compact:
        # Lean 6-7 highest-yield groups for fast sweeps at large n
        for grp in ("d1v", "d1h"):
            for m in (start_m, start_m + 2):
                if m <= n:
                    specs.append((grp, m, False))
        return specs

    # Mirror symmetries (vertical edge-to-edge and horizontal vertex-to-vertex)
    for grp in ("d1v", "d1h"):
        for m in (start_m, start_m + 2, start_m + 4):
            if m <= n:
                specs.append((grp, m, False))
        if start_m > 0 and start_m <= n:
            specs.append((grp, start_m, True))

    # D2 (both mirrors) - top few axis counts
    ctr = n % 2
    for mx in range(0, 3):
        for my in range(0, 3):
            rem = n - 2 * mx - 2 * my - ctr
            if rem >= 0 and rem % 4 == 0:
                specs.append(("d2", (mx, my, ctr), False))
    return specs


def sym_search_n(n, batch_per_spec=1024, top_k_per_spec=16, seed=70000, compact=False, ultra=False):
    """Run symmetry-constrained GPU optimization across valid symmetry groups for n.

    Screens each symmetry group in float32 inside its reduced subspace, lifts the top
    candidates to full 3n+1 space, and refines the combined pool together in float64 on GPU
    (avoiding compiling separate float64 kernels per symmetry group).
    """
    from .gpu import _make_kernels, _kernel_cache

    dev = _gpu_device()
    rng = np.random.default_rng(seed)
    specs = default_specs_for_n(n, compact=compact, ultra=ultra)

    lifted_z, lifted_tags = [], []
    for spec in specs:
        key32 = (n, spec, False)
        if key32 not in _sym_kernel_cache:
            _sym_kernel_cache[key32] = _make_sym_kernels(n, spec, dtype=jnp.float32)
        kern32 = _sym_kernel_cache[key32]
        if kern32 is None:
            continue
        adam32, lbfgs32, eval32, init_batch = kern32
        u0 = init_batch(batch_per_spec, rng)
        u = jax.device_put(jnp.asarray(u0, dtype=jnp.float32), dev)
        for mu, lr in ((10.0, 2e-2), (60.0, 8e-3)):
            u = adam32(u, jax.device_put(jnp.float32(mu), dev), jax.device_put(jnp.float32(lr), dev))
        for mu in (150.0, 1.5e3, 1.5e4):
            u = lbfgs32(u, jax.device_put(jnp.float32(mu), dev))
        sc32, _, z32 = eval32(u)
        jax.block_until_ready(sc32)

        sc_np = np.asarray(sc32, dtype=np.float64)
        z_np = np.asarray(z32, dtype=np.float64)
        score = np.where(np.isfinite(sc_np), sc_np, -1.0)
        k = min(top_k_per_spec, len(z_np))
        order = np.argsort(-score)[:k]
        tag = f"{spec[0]}:{spec[1]}{'d' if spec[2] else ''}"
        for j in order:
            if np.isfinite(sc_np[j]) and sc_np[j] > 0.0:
                lifted_z.append(z_np[j])
                lifted_tags.append(tag)

    if not lifted_z:
        return np.zeros(0), np.zeros((0, 3 * n + 1)), []

    # One shared full-space float64 GPU refine across ALL lifted symmetric candidates
    key64 = (n, 200, 200, 12, True)
    if key64 not in _kernel_cache:
        _kernel_cache[key64] = _make_kernels(n, adam_steps=200, lbfgs_steps=200, memory_size=12, dtype=jnp.float64)
    _, lbfgs64, eval64 = _kernel_cache[key64]
    zt = jax.device_put(jnp.asarray(np.stack(lifted_z, axis=0), dtype=jnp.float64), dev)
    for mu in (1e5, 1e6):
        zt = lbfgs64(zt, jax.device_put(jnp.float64(mu), dev))
    sc64, _ = eval64(zt)
    jax.block_until_ready(sc64)
    return np.asarray(sc64, dtype=np.float64), np.asarray(zt, dtype=np.float64), lifted_tags
