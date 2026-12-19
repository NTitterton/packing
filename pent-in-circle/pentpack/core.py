"""Differentiable 2D geometry, exact 10-axis convex-polygon SAT, float64 ALM polish,
strict bisection certification, and HiGHS LP verification for packing n regular
pentagons (free rotation) inside the unit circle.

State vector z has length 3*n + 1:
  - z[0 : n]      -> x centers
  - z[n : 2*n]    -> y centers
  - z[2*n : 3*n]  -> rotation angles theta_i (vertex 0 direction; periodic mod 2*pi/5)
  - z[3*n]        -> common pentagon side length a (inside unit circle R = 1)

Metrics for unit-side pentagons (matching Erich Friedman's Pentagons-in-Circles convention):
  - circle_radius = 1 / a
  - circle_area   = pi * (1 / a)^2
  - pent_area     = (1/4) * sqrt(5 * (5 + 2*sqrt(5)))  (~1.7204774)
  - ratio         = n * pent_area / circle_area
"""
import math
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize, linprog

jax.config.update("jax_enable_x64", True)

# Circumradius per unit side length: 1 / (2 * sin(pi/5)) = sqrt((5 + sqrt(5)) / 10)
KAPPA = float(1.0 / (2.0 * math.sin(math.pi / 5.0)))
# Inradius (apothem) per unit side length: 1 / (2 * tan(pi/5))
APOTHEM_UNIT = float(1.0 / (2.0 * math.tan(math.pi / 5.0)))
# Area of a unit-side regular pentagon
PENT_AREA_UNIT = float(0.25 * math.sqrt(5.0 * (5.0 + 2.0 * math.sqrt(5.0))))
# Densest infinite plane packing of regular pentagons (Kuperberg / Henley ice-ray double lattice)
INF_DENSITY_PENT = float((5.0 - math.sqrt(5.0)) / 3.0)  # ~0.92131067...

VERT_OFFSETS = jnp.array([2.0 * math.pi * k / 5.0 for k in range(5)], dtype=jnp.float64)
NORM_OFFSETS = jnp.array([math.pi / 5.0 + 2.0 * math.pi * k / 5.0 for k in range(5)], dtype=jnp.float64)


def unpack(z, n):
    return z[:n], z[n : 2 * n], z[2 * n : 3 * n], z[3 * n]


def metrics(n, a):
    a = float(a)
    r = 1.0 / a if a > 0 else float("inf")
    c_area = math.pi * (r ** 2)
    ratio = (n * PENT_AREA_UNIT) / c_area if c_area > 0 and math.isfinite(c_area) else 0.0
    return dict(a=a, radius=r, circle_area=c_area, ratio=ratio)


def _constraints_dt(z, n, triu_i, triu_j, dtype):
    """Exact 5*n circle-vertex containment + M 10-axis SAT pairwise overlap constraints."""
    x = z[:n]
    y = z[n : 2 * n]
    th = z[2 * n : 3 * n]
    a = z[3 * n]
    r_p = jnp.array(KAPPA, dtype=dtype) * a

    vo = VERT_OFFSETS.astype(dtype)
    ang_v = th[:, None] + vo[None, :]  # (n, 5)
    vx = x[:, None] + r_p * jnp.cos(ang_v)  # (n, 5)
    vy = y[:, None] + r_p * jnp.sin(ang_v)  # (n, 5)

    # 1. Exact circle containment on all 5*n vertices
    c_circ = (jnp.sqrt(vx * vx + vy * vy + jnp.array(1e-24 if dtype == jnp.float64 else 1e-12, dtype=dtype)) - jnp.array(1.0, dtype=dtype)).ravel()
    if n <= 1:
        return c_circ

    # 2. Exact 10-axis convex-polygon SAT for all n*(n-1)/2 pairs
    no = NORM_OFFSETS.astype(dtype)
    ang_n = th[:, None] + no[None, :]  # (n, 5)
    nx = jnp.cos(ang_n)  # (n, 5)
    ny = jnp.sin(ang_n)  # (n, 5)

    ax = jnp.concatenate([nx[triu_i], nx[triu_j]], axis=1)  # (M, 10)
    ay = jnp.concatenate([ny[triu_i], ny[triu_j]], axis=1)  # (M, 10)

    # Project 5 vertices of i and j onto all 10 unit axes: shape (M, 10, 5)
    pi_proj = ax[:, :, None] * vx[triu_i, None, :] + ay[:, :, None] * vy[triu_i, None, :]
    pj_proj = ax[:, :, None] * vx[triu_j, None, :] + ay[:, :, None] * vy[triu_j, None, :]

    li = jnp.min(pi_proj, axis=-1)
    ui = jnp.max(pi_proj, axis=-1)
    lj = jnp.min(pj_proj, axis=-1)
    uj = jnp.max(pj_proj, axis=-1)

    ov10 = jnp.minimum(ui, uj) - jnp.maximum(li, lj)  # (M, 10)
    c_ov = jnp.min(ov10, axis=1)  # (M,)
    return jnp.concatenate([c_circ, c_ov])


_cache = {}
def _fns(n):
    if n not in _cache:
        triu_i, triu_j = np.triu_indices(n, 1) if n > 1 else (np.array([], int), np.array([], int))

        def c_fn(z):
            return _constraints_dt(z, n, triu_i, triu_j, jnp.float64)

        def v_fn(z):
            return jnp.max(c_fn(z))

        def alm_f(z, lam, rho):
            cv = c_fn(z)
            return -z[3 * n] + (0.5 / rho) * jnp.sum(jnp.maximum(0.0, lam + rho * cv) ** 2)

        _cache[n] = (jax.jit(c_fn), jax.jit(v_fn), jax.jit(jax.value_and_grad(alm_f)))
    return _cache[n]


def violation(z, n):
    _, vfn, _ = _fns(n)
    return float(vfn(jnp.asarray(z, dtype=jnp.float64)))


def certify(z, n):
    """Exact bisection certification guaranteeing max_violation <= 0.0. Returns (a_cert, raw_viol)."""
    _, vfn, _ = _fns(n)
    z0 = np.array(z, dtype=np.float64, copy=True)
    a_raw = float(z0[3 * n])
    raw_v = float(vfn(jnp.asarray(z0, dtype=jnp.float64)))
    if a_raw <= 0.0 or not np.isfinite(raw_v):
        return 0.0, float("inf")
    if raw_v <= 0.0:
        return a_raw, raw_v
    if np.max(np.hypot(z0[:n], z0[n : 2 * n])) >= 1.0 - 1e-12:
        return 0.0, raw_v

    hi = a_raw
    lo = max(0.0, a_raw - 2.5 * raw_v / APOTHEM_UNIT)
    zt = z0.copy()
    zt[3 * n] = lo
    if float(vfn(jnp.asarray(zt, dtype=jnp.float64))) > 0.0:
        lo = 0.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        zt[3 * n] = mid
        if float(vfn(jnp.asarray(zt, dtype=jnp.float64))) <= 0.0:
            lo = mid
        else:
            hi = mid
    return float(lo), raw_v


def alm_polish(z0, n, iters=18, rho0=2e4, maxiter=1800):
    """High-precision float64 Augmented Lagrangian polish on CPU."""
    c_fn, _, vg = _fns(n)
    z = np.array(z0, dtype=np.float64, copy=True)
    z[2 * n : 3 * n] = np.mod(z[2 * n : 3 * n], 2.0 * math.pi / 5.0)
    m = len(c_fn(jnp.asarray(z, dtype=jnp.float64)))
    lam = np.zeros(m, dtype=np.float64)
    rho = float(rho0)
    best_a, _ = certify(z, n)
    best_z = z.copy()
    for it in range(iters):
        lj, rj = jnp.asarray(lam), jnp.float64(rho)
        fun = lambda zz: tuple(np.asarray(o, dtype=np.float64) for o in vg(jnp.asarray(zz, dtype=jnp.float64), lj, rj))
        r = minimize(fun, z, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=40, ftol=1e-16, gtol=1e-12))
        z = r.x
        cv = np.asarray(c_fn(jnp.asarray(z, dtype=jnp.float64)))
        lam = np.maximum(0.0, lam + rho * cv)
        if np.max(cv) > 1e-10 and it % 3 == 2:
            rho = min(rho * 4.0, 1e9)
        ac, _ = certify(z, n)
        if ac > best_a:
            best_a, best_z = ac, z.copy()
    best_z[2 * n : 3 * n] = np.mod(best_z[2 * n : 3 * n], 2.0 * math.pi / 5.0)
    best_z[3 * n] = best_a
    return best_z


def lp_verify(z, n):
    """Completely independent HiGHS Linear Programming feasibility check.
    Returns (max_vertex_r, max_lp_overlap).
    """
    z = np.asarray(z, dtype=np.float64)
    x, y, th, a = z[:n], z[n : 2 * n], z[2 * n : 3 * n], float(z[3 * n])
    r_p = KAPPA * a
    apo = APOTHEM_UNIT * a
    vo = np.array([2.0 * math.pi * k / 5.0 for k in range(5)])
    no = np.array([math.pi / 5.0 + 2.0 * math.pi * k / 5.0 for k in range(5)])

    vx = x[:, None] + r_p * np.cos(th[:, None] + vo[None, :])
    vy = y[:, None] + r_p * np.sin(th[:, None] + vo[None, :])
    max_vr = float(np.max(np.hypot(vx, vy)))

    max_ov = -1e9
    for i in range(n):
        ni = np.stack([np.cos(th[i] + no), np.sin(th[i] + no)], axis=1)  # (5, 2)
        bi = ni @ np.array([x[i], y[i]]) + apo
        for j in range(i + 1, n):
            if math.hypot(x[j] - x[i], y[j] - y[i]) > 2.02 * r_p:
                continue
            nj = np.stack([np.cos(th[j] + no), np.sin(th[j] + no)], axis=1)
            bj = nj @ np.array([x[j], y[j]]) + apo
            A = np.vstack([ni, nj])
            b = np.concatenate([bi, bj])
            res = linprog([0, 0, -1], A_ub=np.hstack([A, np.ones((10, 1))]), b_ub=b, bounds=(None, None), method="highs")
            t = -res.fun if res.success else -1e9
            if t > max_ov:
                max_ov = t
    return max_vr, float(max_ov)
