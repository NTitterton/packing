import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)

# Regular hexagon, side 1 (circumradius 1), apothem sqrt(3)/2, edge normals at 30+60k deg.
APO = np.sqrt(3) / 2
_ang = np.radians(30 + 60 * np.arange(6))
NORMALS = jnp.array(np.stack([np.cos(_ang), np.sin(_ang)], 1))
CORN = jnp.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])


def unpack(z, n):
    return z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n]  # x, y, theta, s


def penalty(z, n):
    x, y, t, s = unpack(z, n)
    c, sn = jnp.cos(t), jnp.sin(t)
    # containment: corner support in each normal direction must be <= APO
    cen = jnp.stack([x, y], 1)
    cd = cen @ NORMALS.T                                   # n x 6
    u = jnp.stack([c, sn], 1); v = jnp.stack([-sn, c], 1)  # n x 2
    ext = 0.5 * s * (jnp.abs(u @ NORMALS.T) + jnp.abs(v @ NORMALS.T))
    pen = jnp.sum(jax.nn.relu(cd + ext - APO) ** 2)
    # pairwise SAT penetration depth
    i, j = np.triu_indices(n, 1)
    d = cen[j] - cen[i]
    axes = jnp.stack([u[i], v[i], u[j], v[j]], 1)          # P x 4 x 2
    def hext(a, k):
        return 0.5 * s * (jnp.abs(jnp.sum(a * u[k][:, None], -1)) + jnp.abs(jnp.sum(a * v[k][:, None], -1)))
    ov = hext(axes, i) + hext(axes, j) - jnp.abs(jnp.sum(axes * d[:, None], -1))
    depth = jnp.min(ov, 1)
    return pen + jnp.sum(jax.nn.relu(depth) ** 2)


def _violation(z, n):
    """Max penetration / containment violation (not squared), as JAX scalar."""
    x, y, t, s = unpack(z, n)
    c, sn = jnp.cos(t), jnp.sin(t)
    cen = jnp.stack([x, y], 1)
    u = jnp.stack([c, sn], 1); v = jnp.stack([-sn, c], 1)
    ext = 0.5 * s * (jnp.abs(u @ NORMALS.T) + jnp.abs(v @ NORMALS.T))
    m = jnp.max(cen @ NORMALS.T + ext - APO)
    if n > 1:
        i, j = np.triu_indices(n, 1)
        d = cen[j] - cen[i]
        axes = jnp.stack([u[i], v[i], u[j], v[j]], 1)
        h = lambda a, k: 0.5 * s * (jnp.abs(jnp.sum(a * u[k][:, None], -1)) + jnp.abs(jnp.sum(a * v[k][:, None], -1)))
        ov = h(axes, i) + h(axes, j) - jnp.abs(jnp.sum(axes * d[:, None], -1))
        m = jnp.maximum(m, jnp.max(jnp.min(ov, 1)))
    return m


def violation(z, n):
    """Max penetration / containment violation (not squared)."""
    _, vfn = _fns(n)
    return float(vfn(jnp.asarray(z)))


HEX_AREA_UNIT = 1.5 * np.sqrt(3)  # area of regular hexagon with side 1


def metrics(n, s):
    """Return dict with s, hex_side (1/s for unit squares), hex_area, and packing_ratio (n/hex_area)."""
    hex_side = 1.0 / s
    hex_area = HEX_AREA_UNIT * (hex_side ** 2)
    ratio = n / hex_area
    return dict(s=s, hex_side=hex_side, hex_area=hex_area, ratio=ratio)


_cache = {}
def _fns(n):
    if n not in _cache:
        def f(z, mu):
            return -z[3 * n] + mu * penalty(z, n)
        _cache[n] = (jax.jit(jax.value_and_grad(f)), jax.jit(lambda z: _violation(z, n)))
    return _cache[n]


def random_init(n, rng):
    r = np.sqrt(rng.random(n)) * 0.8
    a = rng.random(n) * 2 * np.pi
    return np.concatenate([r * np.cos(a), r * np.sin(a), rng.random(n) * np.pi / 2, [0.02]])


def optimize(z0, n, mus=(10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9), maxiter=3000):
    vg, _ = _fns(n)
    z = np.array(z0, float)
    for mu in mus:
        fun = lambda zz: tuple(np.asarray(o, float) for o in vg(jnp.asarray(zz), mu))
        r = minimize(fun, z, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=30, ftol=1e-15, gtol=1e-10))
        z = r.x
    return z


def polish(z0, n, mus=(1e6, 1e7, 1e8, 1e9, 1e10), maxiter=3000):
    return optimize(z0, n, mus=mus, maxiter=maxiter)


def certify(z, n):
    """Shrink s so that the packing is (numerically) strictly feasible. Returns (s_cert, viol)."""
    _, vfn = _fns(n)
    v = float(vfn(jnp.asarray(z)))
    return max(0.0, float(z[3 * n]) - 2 * max(v, 0.0)), v


def solve(n, seed):
    rng = np.random.default_rng(seed)
    z = optimize(random_init(n, rng), n)
    s, v = certify(z, n)
    return s, z
