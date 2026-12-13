"""Differentiable 3D geometry, exact 15-axis OBB SAT, ALM polish, and strict certification
for packing n congruent cubes (free SO(3) rotation) into the unit sphere.

State vector z has length 7*n + 1:
  - z[0 : 3*n]    -> cube centers c (n, 3)
  - z[3*n : 7*n]  -> quaternions q (n, 4) in (w, x, y, z) convention (normalized internally)
  - z[7*n]        -> common cube side length s

Metrics for unit cubes:
  - sphere_radius = 1 / s
  - sphere_diameter = 2 / s
  - sphere_volume = (4/3) * pi * (1/s)^3
  - ratio = n / sphere_volume = 3 * n * s^3 / (4 * pi)
"""
import os
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

# The 8 corner sign vectors (+-1, +-1, +-1)
CORNER_SIGNS = jnp.array(
    [
        [-1, -1, -1], [-1, -1,  1], [-1,  1, -1], [-1,  1,  1],
        [ 1, -1, -1], [ 1, -1,  1], [ 1,  1, -1], [ 1,  1,  1],
    ],
    dtype=jnp.float64,
)


def quat_to_rotmat(q):
    """Convert (..., 4) quaternions (w, x, y, z) to orthonormal (..., 3, 3) rotation matrices."""
    qn = q / jnp.sqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-16)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return jnp.stack(
        [
            jnp.stack([r00, r01, r02], axis=-1),
            jnp.stack([r10, r11, r12], axis=-1),
            jnp.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


def unpack(z, n):
    c = z[: 3 * n].reshape((n, 3))
    q = z[3 * n : 7 * n].reshape((n, 4))
    s = z[7 * n]
    return c, q, s


def metrics(n, s):
    """Return dict with s, radius (1/s), diameter (2/s), volume, and packing ratio."""
    s = float(s)
    r = 1.0 / s if s > 0 else float("inf")
    vol = (4.0 / 3.0) * float(np.pi) * (r ** 3)
    ratio = n / vol if vol > 0 and np.isfinite(vol) else 0.0
    return dict(s=s, radius=r, diameter=2.0 * r, volume=vol, ratio=ratio)


def _pair_sat_overlaps(c, R, s, n, eps_cross=1e-7):
    """Exact 15-axis OBB SAT penetration depths for all n*(n-1)/2 pairs.

    Returns array of shape (M,) where positive values = overlap depth, <= 0 = separated.
    """
    i, j = np.triu_indices(n, 1)
    d = c[j] - c[i]  # (M, 3)
    # Columns of R[k] are the 3 local unit axes of cube k: shape (n, 3, 3) -> transpose to (n, 3_axes, 3_xyz)
    Ai = jnp.swapaxes(R[i], -1, -2)  # (M, 3, 3): Ai[:, p, :] is p-th axis of cube i
    Aj = jnp.swapaxes(R[j], -1, -2)  # (M, 3, 3): Aj[:, q, :] is q-th axis of cube j

    # 6 face-normal axes (already unit length)
    faces = jnp.concatenate([Ai, Aj], axis=1)  # (M, 6, 3)
    hi_f = 0.5 * s * jnp.sum(jnp.abs(jnp.einsum("mak,mpk->map", faces, Ai)), axis=-1)  # (M, 6)
    hj_f = 0.5 * s * jnp.sum(jnp.abs(jnp.einsum("mak,mqk->maq", faces, Aj)), axis=-1)  # (M, 6)
    proj_f = jnp.abs(jnp.einsum("mak,mk->ma", faces, d))  # (M, 6)
    ov_f = hi_f + hj_f - proj_f  # (M, 6)

    # 9 edge-edge cross product axes: Ai[:, p, :] x Aj[:, q, :]
    cross = jnp.cross(Ai[:, :, None, :], Aj[:, None, :, :])  # (M, 3, 3, 3)
    cross = cross.reshape((-1, 9, 3))
    norms = jnp.sqrt(jnp.sum(cross * cross, axis=-1) + 1e-30)  # (M, 9)
    hi_e = 0.5 * s * jnp.sum(jnp.abs(jnp.einsum("mak,mpk->map", cross, Ai)), axis=-1)
    hj_e = 0.5 * s * jnp.sum(jnp.abs(jnp.einsum("mak,mqk->maq", cross, Aj)), axis=-1)
    proj_e = jnp.abs(jnp.einsum("mak,mk->ma", cross, d))
    # Degenerate (parallel) cross products are redundant with the 6 face normals -> +inf
    safe_norms = jnp.maximum(norms, eps_cross)
    ov_e = jnp.where(norms > eps_cross, (hi_e + hj_e - proj_e) / safe_norms, 1e6)

    ov_all = jnp.concatenate([ov_f, ov_e], axis=1)  # (M, 15)
    return jnp.min(ov_all, axis=1)


def _constraints(z, n):
    """All inequality constraints c_k(z) <= 0 (8*n sphere corner constraints + M pairwise SAT)."""
    c, q, s = unpack(z, n)
    R = quat_to_rotmat(q)  # (n, 3, 3)
    # 8 corners of each cube: (n, 8, 3)
    corners = c[:, None, :] + 0.5 * s * jnp.einsum("nij,kj->nki", R, CORNER_SIGNS.astype(z.dtype))
    c_sph = (jnp.sqrt(jnp.sum(corners * corners, axis=-1) + 1e-24) - 1.0).ravel()
    if n <= 1:
        return c_sph
    c_ov = _pair_sat_overlaps(c, R, s, n)
    return jnp.concatenate([c_sph, c_ov])


def _violation(z, n):
    return jnp.max(_constraints(z, n))


def _penalty(z, n):
    c, q, s = unpack(z, n)
    cv = _constraints(z, n)
    q_reg = 1e-5 * jnp.sum((jnp.sum(q * q, axis=-1) - 1.0) ** 2)
    return jnp.sum(jnp.maximum(0.0, cv) ** 2) + q_reg


_cache = {}
def _fns(n):
    if n not in _cache:
        def f(z, mu):
            return -z[7 * n] + mu * _penalty(z, n)
        _cache[n] = (jax.jit(jax.value_and_grad(f)), jax.jit(lambda z: _violation(z, n)))
    return _cache[n]


_alm_cache = {}
def _alm_fns(n):
    if n not in _alm_cache:
        c_fn = jax.jit(lambda z: _constraints(z, n))
        def alm_f(z, lam, rho):
            c_v = _constraints(z, n)
            _, q, _ = unpack(z, n)
            q_reg = 1e-5 * jnp.sum((jnp.sum(q * q, axis=-1) - 1.0) ** 2)
            return -z[7 * n] + (0.5 / rho) * jnp.sum(jnp.maximum(0.0, lam + rho * c_v) ** 2) + q_reg
        _alm_cache[n] = (c_fn, jax.jit(jax.value_and_grad(alm_f)))
    return _alm_cache[n]


def violation(z, n):
    _, vfn = _fns(n)
    return float(vfn(jnp.asarray(z, dtype=jnp.float64)))


def normalize_z(z, n):
    """Return copy of z with unit-norm quaternions."""
    z2 = np.array(z, dtype=np.float64, copy=True)
    q = z2[3 * n : 7 * n].reshape((n, 4))
    qn = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(qn > 1e-12, q / np.maximum(qn, 1e-12), np.array([1.0, 0.0, 0.0, 0.0]))
    z2[3 * n : 7 * n] = q.ravel()
    return z2


def certify(z, n):
    """Strictly certify s <= z[7*n] so max_violation <= 0.0 (exact bisection if needed).
    Returns (s_cert, raw_viol).
    """
    _, vfn = _fns(n)
    z0 = normalize_z(z, n)
    raw_v = float(vfn(jnp.asarray(z0, dtype=jnp.float64)))
    s_raw = float(z0[7 * n])
    if s_raw <= 0.0 or not np.isfinite(raw_v):
        return 0.0, float("inf")
    if raw_v <= 0.0:
        return s_raw, raw_v
    # Check if centers themselves are outside the unit sphere
    c = z0[: 3 * n].reshape((n, 3))
    if np.max(np.linalg.norm(c, axis=1)) >= 1.0 - 1e-12:
        return 0.0, raw_v

    # Fast initial shrink + exact bisection to guarantee violation <= 0.0
    hi = s_raw
    lo = max(0.0, s_raw - 2.5 * raw_v)
    zt = z0.copy()
    zt[7 * n] = lo
    if float(vfn(jnp.asarray(zt, dtype=jnp.float64))) > 0.0:
        lo = 0.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        zt[7 * n] = mid
        if float(vfn(jnp.asarray(zt, dtype=jnp.float64))) <= 0.0:
            lo = mid
        else:
            hi = mid
    return float(lo), raw_v


def alm_polish(z0, n, iters=18, rho0=1e4, maxiter=1500):
    """High-precision float64 Augmented Lagrangian polish on CPU."""
    c_fn, vg = _alm_fns(n)
    z = normalize_z(z0, n)
    m = len(c_fn(jnp.asarray(z, dtype=jnp.float64)))
    lam = np.zeros(m, dtype=np.float64)
    rho = float(rho0)
    best_s, _ = certify(z, n)
    best_z = z.copy()
    for it in range(iters):
        lj, rj = jnp.asarray(lam), jnp.float64(rho)
        fun = lambda zz: tuple(np.asarray(o, dtype=np.float64) for o in vg(jnp.asarray(zz, dtype=jnp.float64), lj, rj))
        r = minimize(fun, z, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=40, ftol=1e-16, gtol=1e-12))
        z = normalize_z(r.x, n)
        cv = np.asarray(c_fn(jnp.asarray(z, dtype=jnp.float64)))
        lam = np.maximum(0.0, lam + rho * cv)
        if np.max(cv) > 1e-10 and it % 3 == 2:
            rho = min(rho * 4.0, 1e9)
        sc, _ = certify(z, n)
        if sc > best_s:
            best_s, best_z = sc, z.copy()
    best_z[7 * n] = best_s
    return best_z


def random_init(n, rng, s0=0.05):
    """Sample n cubes uniformly inside a sphere of radius 0.75 with uniform Haar SO(3) rotations."""
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    rad = 0.75 * (rng.random((n, 1)) ** (1.0 / 3.0))
    c = u * rad
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
    return np.concatenate([c.ravel(), q.ravel(), [s0]])
