"""Basin-hopping and structured seeding for packing n squares in a regular hexagon."""
import numpy as np
from .core import APO, NORMALS, optimize, polish, certify

_NORMALS_NP = np.asarray(NORMALS, dtype=float)
_HEX_ANGLES = np.radians([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])


def _clamp_in_hex(pts, margin=0.95):
    """Project points outside the scaled hexagon back inside."""
    pts = np.array(pts, dtype=float, copy=True)
    limit = APO * margin
    for _ in range(3):
        proj = pts @ _NORMALS_NP.T
        over = np.maximum(proj - limit, 0.0)
        if np.max(over) <= 0.0:
            break
        k = np.argmax(proj, axis=1)
        pts -= over[np.arange(len(pts)), k, None] * _NORMALS_NP[k]
    return pts


def sample_hex_points(count, rng, margin=0.96):
    """Uniformly sample points inside the regular hexagon."""
    pts = []
    need = count
    limit = APO * margin
    while need > 0:
        cand = rng.uniform(-1.0, 1.0, size=(max(need * 2, 64), 2))
        ok = np.all(cand @ _NORMALS_NP.T <= limit, axis=1)
        good = cand[ok]
        pts.append(good[:need])
        need -= len(good[:need])
    return np.vstack(pts)


def find_gaps(z, n, rng, num_samples=300, top_k=8):
    """Find candidate empty-gap points inside the hexagon sorted by clearance."""
    x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], float(z[3 * n])
    pts = sample_hex_points(num_samples, rng, margin=0.98)
    hex_clear = APO - np.max(pts @ _NORMALS_NP.T, axis=1)
    if n == 0:
        order = np.argsort(-hex_clear)
        return pts[order[:top_k]]
    # Distance from each sample point to each rotated square (L-inf in square local frame)
    dx = pts[:, None, 0] - x[None, :]
    dy = pts[:, None, 1] - y[None, :]
    c, sn = np.cos(t)[None, :], np.sin(t)[None, :]
    lx = np.abs(dx * c + dy * sn) - 0.5 * s
    ly = np.abs(-dx * sn + dy * c) - 0.5 * s
    sq_dist = np.maximum(lx, ly)
    min_sq = np.min(sq_dist, axis=1)
    clearance = np.minimum(hex_clear, min_sq)
    order = np.argsort(-clearance)
    return pts[order[:top_k]]


def square_stress(z, n, inflate=1.01):
    """Estimate per-square bottleneck stress by inflating s slightly and summing violations."""
    x, y, t = z[:n], z[n:2 * n], z[2 * n:3 * n]
    s = max(float(z[3 * n]), 0.05) * inflate
    c, sn = np.cos(t), np.sin(t)
    cen = np.stack([x, y], axis=1)
    u = np.stack([c, sn], axis=1)
    v = np.stack([-sn, c], axis=1)
    ext = 0.5 * s * (np.abs(u @ _NORMALS_NP.T) + np.abs(v @ _NORMALS_NP.T))
    stress = np.sum(np.maximum(cen @ _NORMALS_NP.T + ext - APO, 0.0), axis=1)
    if n > 1:
        ii, jj = np.triu_indices(n, 1)
        d = cen[jj] - cen[ii]
        axes = np.stack([u[ii], v[ii], u[jj], v[jj]], axis=1)
        hi = 0.5 * s * (np.abs(np.sum(axes * u[ii][:, None, :], axis=-1)) + np.abs(np.sum(axes * v[ii][:, None, :], axis=-1)))
        hj = 0.5 * s * (np.abs(np.sum(axes * u[jj][:, None, :], axis=-1)) + np.abs(np.sum(axes * v[jj][:, None, :], axis=-1)))
        ov = np.maximum(np.min(hi + hj - np.abs(np.sum(axes * d[:, None, :], axis=-1)), axis=1), 0.0)
        np.add.at(stress, ii, ov)
        np.add.at(stress, jj, ov)
    return stress


def _random_hex_isometry(z, n, rng):
    """Apply a random symmetry of the regular hexagon (60*k deg rotation + optional reflection)."""
    z2 = np.array(z, dtype=float, copy=True)
    x, y, t = z2[:n], z2[n:2 * n], z2[2 * n:3 * n]
    if rng.random() < 0.5:
        x = -x
        t = -t
    ang = int(rng.integers(0, 6)) * (np.pi / 3.0)
    c, sn = np.cos(ang), np.sin(ang)
    nx = c * x - sn * y
    ny = sn * x + c * y
    z2[:n] = nx
    z2[n:2 * n] = ny
    z2[2 * n:3 * n] = np.mod(t + ang, np.pi / 2)
    return z2


def crossover(z_a, z_b, n, rng):
    """Geometric half-space cut-and-paste crossover of two packings."""
    a = _random_hex_isometry(z_a, n, rng)
    b = _random_hex_isometry(z_b, n, rng)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    nx, ny = np.cos(phi), np.sin(phi)
    offset = rng.uniform(-0.18, 0.18)

    pa = a[:n] * nx + a[n:2 * n] * ny - offset
    pb = b[:n] * nx + b[n:2 * n] * ny - offset
    ia = np.where(pa >= 0.0)[0]
    ib = np.where(pb < 0.0)[0]

    xs = np.concatenate([a[:n][ia], b[:n][ib]])
    ys = np.concatenate([a[n:2 * n][ia], b[n:2 * n][ib]])
    ts = np.concatenate([a[2 * n:3 * n][ia], b[2 * n:3 * n][ib]])
    s = 0.5 * (float(a[3 * n]) + float(b[3 * n]))

    if len(xs) > n:
        # Keep the n squares farthest from the cut line (least interface clash)
        dist_cut = np.concatenate([pa[ia], -pb[ib]])
        keep = np.argsort(-dist_cut)[:n]
        xs, ys, ts = xs[keep], ys[keep], ts[keep]
    elif len(xs) < n:
        need = n - len(xs)
        cur_n = len(xs)
        z_part = np.concatenate([xs, ys, ts, [s]])
        gaps = find_gaps(z_part, cur_n, rng, num_samples=300, top_k=max(need, 6))
        chosen = gaps[:need]
        xs = np.concatenate([xs, chosen[:, 0]])
        ys = np.concatenate([ys, chosen[:, 1]])
        ts = np.concatenate([ts, rng.uniform(0.0, np.pi / 2, size=need)])

    pts = _clamp_in_hex(np.stack([xs, ys], axis=1))
    return np.concatenate([pts[:, 0], pts[:, 1], np.mod(ts, np.pi / 2), [s * rng.uniform(0.84, 0.93)]])


def perturb(z, n, rng, move=None):
    """Apply a geometric basin-hopping perturbation to packing z. Returns (z_new, soft_start)."""
    z2 = np.array(z, dtype=float, copy=True)
    x, y, t = z2[:n], z2[n:2 * n], z2[2 * n:3 * n]
    s = max(float(z2[3 * n]), 0.05)

    if move is None:
        move = rng.choice(
            ["stress", "cluster", "global", "teleport", "rotate", "swap_shake", "micro"],
            p=[0.24, 0.18, 0.14, 0.18, 0.08, 0.06, 0.12],
        )

    soft_start = False

    if move == "stress" and n >= 2:
        # Target the highest-stress bottleneck square + its nearest neighbors
        st_w = square_stress(z2, n, inflate=1.012) + 1e-6
        st_w /= st_w.sum()
        anchor = int(rng.choice(n, p=st_w))
        if rng.random() < 0.4:
            # Teleport the bottleneck square to the biggest empty gap
            gaps = find_gaps(z2, n, rng, num_samples=300, top_k=8)
            g = gaps[int(rng.integers(0, len(gaps)))]
            x[anchor] = g[0] + rng.normal(0.0, 0.06 * s)
            y[anchor] = g[1] + rng.normal(0.0, 0.06 * s)
            t[anchor] = rng.choice(_HEX_ANGLES) + rng.normal(0.0, 0.1)
            z2[3 * n] = s * rng.uniform(0.84, 0.94)
            soft_start = True
        else:
            # Kick & rotate the bottleneck square and its neighbors
            k = int(rng.integers(2, min(6, n) + 1))
            d2 = (x - x[anchor]) ** 2 + (y - y[anchor]) ** 2
            idx = np.argsort(d2)[:k]
            sp = rng.uniform(0.10, 0.42) * s
            st = rng.uniform(0.10, 0.70)
            x[idx] += rng.normal(0.0, sp, size=k)
            y[idx] += rng.normal(0.0, sp, size=k)
            t[idx] += rng.normal(0.0, st, size=k)
            z2[3 * n] = s * rng.uniform(0.88, 0.97)
            soft_start = sp > 0.28 * s

    elif move == "micro":
        k = int(rng.integers(1, min(4, n) + 1))
        idx = rng.choice(n, size=k, replace=False)
        sp = rng.uniform(0.02, 0.14) * s
        st = rng.uniform(0.02, 0.25)
        x[idx] += rng.normal(0.0, sp, size=k)
        y[idx] += rng.normal(0.0, sp, size=k)
        t[idx] += rng.normal(0.0, st, size=k)
        z2[3 * n] = s * rng.uniform(0.95, 0.995)

    elif move == "cluster" and n >= 2:
        k = int(rng.integers(2, min(6, n) + 1))
        anchor = int(rng.integers(0, n))
        d2 = (x - x[anchor]) ** 2 + (y - y[anchor]) ** 2
        idx = np.argsort(d2)[:k]
        sp = rng.uniform(0.15, 0.55) * s
        st = rng.uniform(0.15, 0.85)
        x[idx] += rng.normal(0.0, sp, size=k)
        y[idx] += rng.normal(0.0, sp, size=k)
        t[idx] += rng.normal(0.0, st, size=k)
        z2[3 * n] = s * rng.uniform(0.86, 0.96)
        soft_start = sp > 0.35 * s

    elif move == "global":
        sp = rng.uniform(0.03, 0.24) * s
        st = rng.uniform(0.03, 0.38)
        x[:] += rng.normal(0.0, sp, size=n)
        y[:] += rng.normal(0.0, sp, size=n)
        t[:] += rng.normal(0.0, st, size=n)
        z2[3 * n] = s * rng.uniform(0.86, 0.97)
        soft_start = sp > 0.16 * s

    elif move == "teleport" and n >= 2:
        k = 1 if (n < 5 or rng.random() < 0.7) else 2
        idx = rng.choice(n, size=k, replace=False)
        gaps = find_gaps(z2, n, rng, num_samples=300, top_k=10)
        chosen = gaps[rng.choice(len(gaps), size=k, replace=False)]
        x[idx] = chosen[:, 0] + rng.normal(0.0, 0.08 * s, size=k)
        y[idx] = chosen[:, 1] + rng.normal(0.0, 0.08 * s, size=k)
        if rng.random() < 0.5:
            t[idx] = rng.choice(_HEX_ANGLES, size=k) + rng.normal(0.0, 0.08, size=k)
        else:
            t[idx] = rng.uniform(0.0, np.pi / 2, size=k)
        # Gentle jitter on remaining squares so they can open space
        x[:] += rng.normal(0.0, 0.04 * s, size=n)
        y[:] += rng.normal(0.0, 0.04 * s, size=n)
        z2[3 * n] = s * rng.uniform(0.82, 0.93)
        soft_start = True

    elif move == "rotate":
        k = int(rng.integers(1, min(5, n) + 1))
        anchor = int(rng.integers(0, n))
        d2 = (x - x[anchor]) ** 2 + (y - y[anchor]) ** 2
        idx = np.argsort(d2)[:k]
        if rng.random() < 0.5:
            t[idx] += rng.choice([-np.pi / 4, -np.pi / 6, np.pi / 6, np.pi / 4], size=k)
        else:
            base = rng.choice(_HEX_ANGLES)
            t[idx] = base + rng.normal(0.0, 0.06, size=k)
        x[idx] += rng.normal(0.0, 0.12 * s, size=k)
        y[idx] += rng.normal(0.0, 0.12 * s, size=k)
        z2[3 * n] = s * rng.uniform(0.88, 0.96)

    else:  # swap_shake
        if n >= 2:
            i, j = rng.choice(n, size=2, replace=False)
            t[i], t[j] = t[j] + rng.normal(0.0, 0.15), t[i] + rng.normal(0.0, 0.15)
            x[i], x[j] = x[j], x[i]
            y[i], y[j] = y[j], y[i]
        sp = rng.uniform(0.06, 0.20) * s
        x[:] += rng.normal(0.0, sp, size=n)
        y[:] += rng.normal(0.0, sp, size=n)
        t[:] += rng.normal(0.0, 0.12, size=n)
        z2[3 * n] = s * rng.uniform(0.88, 0.96)

    pts = _clamp_in_hex(np.stack([x, y], axis=1))
    z2[:n] = pts[:, 0]
    z2[n:2 * n] = pts[:, 1]
    z2[2 * n:3 * n] = np.mod(z2[2 * n:3 * n], np.pi / 2)
    return z2, soft_start


def seed_from_minus_one(z_prev, rng):
    """Insert 1 square into an empty gap of an (n-1)-packing."""
    n_prev = (len(z_prev) - 1) // 3
    gaps = find_gaps(z_prev, n_prev, rng, num_samples=400, top_k=6)
    g = gaps[int(rng.integers(0, len(gaps)))]
    s = float(z_prev[3 * n_prev])
    x = np.append(z_prev[:n_prev], g[0])
    y = np.append(z_prev[n_prev:2 * n_prev], g[1])
    ang = rng.choice(_HEX_ANGLES) if rng.random() < 0.5 else rng.uniform(0.0, np.pi / 2)
    t = np.append(z_prev[2 * n_prev:3 * n_prev], ang)
    return np.concatenate([x, y, t, [s * 0.86]])


def seed_from_plus_one(z_next, drop_idx):
    """Remove square drop_idx from an (n+1)-packing."""
    n_next = (len(z_next) - 1) // 3
    mask = np.arange(n_next) != drop_idx
    x = z_next[:n_next][mask]
    y = z_next[n_next:2 * n_next][mask]
    t = z_next[2 * n_next:3 * n_next][mask]
    s = float(z_next[3 * n_next])
    return np.concatenate([x, y, t, [s]])


def lattice_seed(n, rng):
    """Create a tilted square-grid initialization inside the hexagon."""
    # Estimate grid spacing from area (hex area ~ 2.598)
    s_est = np.sqrt(2.598 / n) * rng.uniform(0.75, 0.98)
    theta = rng.choice([0.0, np.pi / 6, np.pi / 12, np.pi / 4]) + rng.normal(0.0, 0.05)
    if rng.random() < 0.35:
        theta = rng.uniform(0.0, np.pi / 2)
    ox, oy = rng.uniform(-0.5, 0.5, size=2) * s_est
    m = int(np.ceil(1.5 / s_est)) + 2
    gx, gy = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
    ux = gx.ravel() * s_est + ox
    uy = gy.ravel() * s_est + oy
    c, sn = np.cos(theta), np.sin(theta)
    px = c * ux - sn * uy
    py = sn * ux + c * uy
    pts = np.stack([px, py], axis=1)
    clear = APO - np.max(pts @ _NORMALS_NP.T, axis=1)
    idx = np.argsort(-clear)[:n]
    chosen = _clamp_in_hex(pts[idx])
    t = np.full(n, theta) + rng.normal(0.0, 0.05, size=n)
    return np.concatenate([chosen[:, 0], chosen[:, 1], np.mod(t, np.pi / 2), [s_est * 0.75]])


def multidomain_seed(n, rng):
    """Fill 2 or 3 sectors of the hexagon with square grids aligned to hexagon edges (0, 60, 120 deg)."""
    s_est = np.sqrt(2.598 / n) * rng.uniform(0.80, 1.02)
    n_dom = int(rng.choice([2, 3]))
    # Pick distinct hex-edge orientations (mod pi/2, 0/30/60 deg correspond to hexagon edges)
    base_angs = np.radians(rng.choice([0.0, 30.0, 60.0], size=n_dom, replace=False))
    if rng.random() < 0.3:
        base_angs = base_angs + rng.normal(0.0, 0.08, size=n_dom)
    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    m = int(np.ceil(1.4 / s_est)) + 2
    gx, gy = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))

    cand_pts, cand_ang, cand_clear = [], [], []
    for d in range(n_dom):
        th = base_angs[d]
        ox, oy = rng.uniform(-0.5, 0.5, size=2) * s_est
        ux = gx.ravel() * s_est + ox
        uy = gy.ravel() * s_est + oy
        c, sn = np.cos(th), np.sin(th)
        px = c * ux - sn * uy
        py = sn * ux + c * uy
        pts = np.stack([px, py], axis=1)
        # Keep only points in sector d
        ang = np.mod(np.arctan2(py, px) - phi0, 2.0 * np.pi)
        lo = d * (2.0 * np.pi / n_dom)
        hi = (d + 1) * (2.0 * np.pi / n_dom)
        in_sec = (ang >= lo) & (ang < hi)
        pts = pts[in_sec]
        if len(pts) == 0:
            continue
        clr = APO - np.max(pts @ _NORMALS_NP.T, axis=1)
        cand_pts.append(pts)
        cand_ang.append(np.full(len(pts), th))
        cand_clear.append(clr)

    if not cand_pts:
        return lattice_seed(n, rng)
    all_pts = np.vstack(cand_pts)
    all_ang = np.concatenate(cand_ang)
    all_clr = np.concatenate(cand_clear)
    if len(all_pts) < n:
        return lattice_seed(n, rng)
    idx = np.argsort(-all_clr)[:n]
    chosen = _clamp_in_hex(all_pts[idx])
    t = all_ang[idx] + rng.normal(0.0, 0.04, size=n)
    return np.concatenate([chosen[:, 0], chosen[:, 1], np.mod(t, np.pi / 2), [s_est * 0.75]])


def vortex_seed(n, rng):
    """Create a 3-fold (C3) staggered-block vortex seed (generalizing n=12, 27, 48, 60)."""
    if n < 6:
        return lattice_seed(n, rng)
    per = n // 3
    rem = n % 3
    r_mid = max(2, int(round(np.sqrt(per))))
    n_rows = int(rng.choice([max(2, r_mid - 1), r_mid, r_mid + 1]))
    base_c = per // n_rows
    extra = per % n_rows
    rows = [base_c + (1 if r < extra else 0) for r in range(n_rows)]
    if rng.random() < 0.5:
        rows.reverse()

    s0 = np.sqrt(2.598 * 0.88 / n) * rng.uniform(0.86, 1.02)
    shift = 0.0 if rng.random() < 0.65 else rng.uniform(-0.15, 0.25)
    pts = []
    for r, ncols in enumerate(rows):
        y = APO - (r + 0.5) * s0
        x_left = (y + 0.5 * s0) / np.sqrt(3) - 1.0 + 0.5 * s0 + r * shift * s0
        for c in range(ncols):
            pts.append((x_left + c * s0, y, 0.0))

    xs, ys, ts = [], [], []
    for j in range(3):
        a = j * 2.0 * np.pi / 3.0
        ca, sa = np.cos(a), np.sin(a)
        for px, py, pt in pts:
            xs.append(ca * px - sa * py)
            ys.append(sa * px + ca * py)
            ts.append(pt + a)
    for _ in range(rem):
        xs.append(rng.normal(0.0, 0.08 * s0))
        ys.append(rng.normal(0.0, 0.08 * s0))
        ts.append(rng.uniform(0.0, np.pi / 2.0))

    all_pts = _clamp_in_hex(np.stack([xs, ys], axis=1))
    all_pts += rng.normal(0.0, 0.02 * s0, size=all_pts.shape)
    all_pts = _clamp_in_hex(all_pts)
    all_ts = np.mod(np.array(ts) + rng.normal(0.0, 0.02, size=n), np.pi / 2.0)
    return np.concatenate([all_pts[:, 0], all_pts[:, 1], all_ts, [s0 * 0.90]])


def symmetric_seed(n, rng):
    """Create a C2, C3, C6, or mirror-symmetric initial configuration."""
    sym = rng.choice(["c3", "c2", "mirror", "c6"])
    pts, angs = [], []
    if sym == "c6" and n >= 6:
        k = n // 6
        rem = n % 6
        base_pts = sample_hex_points(k, rng, margin=0.85)
        base_ang = rng.uniform(0.0, np.pi / 2, size=k)
        for j in range(6):
            a = j * np.pi / 3
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            pts.append(base_pts @ R.T)
            angs.append(base_ang + a)
        if rem:
            pts.append(sample_hex_points(rem, rng, margin=0.3))
            angs.append(rng.uniform(0.0, np.pi / 2, size=rem))
    elif sym == "c3" and n >= 3:
        k = n // 3
        rem = n % 3
        base_pts = sample_hex_points(k, rng, margin=0.85)
        base_ang = rng.uniform(0.0, np.pi / 2, size=k)
        for j in range(3):
            a = j * 2 * np.pi / 3
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            pts.append(base_pts @ R.T)
            angs.append(base_ang + a)
        if rem:
            pts.append(sample_hex_points(rem, rng, margin=0.25))
            angs.append(rng.uniform(0.0, np.pi / 2, size=rem))
    elif sym == "c2" and n >= 2:
        k = n // 2
        rem = n % 2
        base_pts = sample_hex_points(k, rng, margin=0.88)
        base_ang = rng.uniform(0.0, np.pi / 2, size=k)
        pts.extend([base_pts, -base_pts])
        angs.extend([base_ang, base_ang])
        if rem:
            pts.append(np.zeros((1, 2)))
            angs.append(rng.uniform(0.0, np.pi / 2, size=1))
    else:  # mirror across y-axis
        k = n // 2
        rem = n % 2
        base_pts = sample_hex_points(k, rng, margin=0.88)
        base_pts[:, 0] = np.abs(base_pts[:, 0])
        base_ang = rng.uniform(0.0, np.pi / 2, size=k)
        mir_pts = base_pts.copy()
        mir_pts[:, 0] *= -1
        pts.extend([base_pts, mir_pts])
        angs.extend([base_ang, -base_ang])
        if rem:
            p0 = np.array([[0.0, rng.uniform(-0.7, 0.7)]])
            pts.append(p0)
            angs.append(np.array([0.0]))

    all_pts = _clamp_in_hex(np.vstack(pts))
    all_angs = np.mod(np.concatenate(angs), np.pi / 2)
    return np.concatenate([all_pts[:, 0], all_pts[:, 1], all_angs, [0.05]])


def hop_chain(n, z0, seed, steps=35, temp_frac=0.0025, patience=10, soft_init=False):
    """Run one basin-hopping trajectory starting from z0.

    Returns (s_best, z_best, stats_dict).
    """
    rng = np.random.default_rng(seed)
    mus_fast = (30, 300, 3e3, 3e4, 3e5)
    mus_soft = (10, 100, 1e3, 1e4, 1e5, 1e6)

    # Optimize initial seed
    z_cur = optimize(z0, n, mus=mus_soft if soft_init else mus_fast, maxiter=800)
    z_cur = polish(z_cur, n, mus=(1e6, 1e7, 1e8, 1e9), maxiter=1500)
    s_cur, _ = certify(z_cur, n)

    s_best, z_best = s_cur, z_cur.copy()
    stale = 0
    improvements = 0

    for _ in range(steps):
        z_pert, is_soft = perturb(z_cur, n, rng)
        mus = mus_soft if is_soft else mus_fast
        z_cand = optimize(z_pert, n, mus=mus, maxiter=550)
        s_cand, _ = certify(z_cand, n)

        # Polish promising candidates (near or beating best)
        if s_cand > s_best - 0.0008:
            z_pol = polish(z_cand, n, mus=(1e6, 1e7, 1e8, 1e9), maxiter=1500)
            s_pol, _ = certify(z_pol, n)
            if s_pol > s_cand:
                z_cand, s_cand = z_pol, s_pol

        if s_cand > s_best + 1e-11:
            s_best, z_best = s_cand, z_cand.copy()
            s_cur, z_cur = s_cand, z_cand.copy()
            stale = 0
            improvements += 1
            continue

        # Metropolis acceptance for escaping local basins
        temp = max(temp_frac * s_best, 1e-4)
        if s_cand >= s_cur or rng.random() < np.exp((s_cand - s_cur) / temp):
            s_cur, z_cur = s_cand, z_cand.copy()

        stale += 1
        if stale >= patience:
            s_cur, z_cur = s_best, z_best.copy()
            stale = 0

    # Final high-precision polish on best
    z_fin = polish(z_best, n, mus=(1e8, 1e9, 1e10), maxiter=2500)
    s_fin, v_fin = certify(z_fin, n)
    if s_fin > s_best:
        s_best, z_best = s_fin, z_fin

    return s_best, z_best, dict(seed=seed, improvements=improvements, viol=v_fin)
