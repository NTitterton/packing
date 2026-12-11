"""Dedicated SOTA-hunting GPU evolutionary + Ruin-and-Recreate solver for a single target n.

Combines:
  1. Multi-neighbor drop/insert seeding (n-2, n-1, n+1, n+2, n+3, including C3 triple drops).
  2. Structured wall-flush + inner-core, asymmetric 3-sector vortex, and band/strip seeds.
  3. Full symmetry-subspace exploration + in-subspace symmetry hopping (C3, C2, D1v, D1h, D2).
  4. Circle-to-square homotopy wave.
  5. Large Neighborhood Search (ruin_disk, ruin_wedge, domain_reorient, edge_slide, wedge crossover).
  6. Structural-fingerprint diversity archive (keeps 160 distinct topologies alive).
  7. Periodic float64 GPU ALM checkpoints + final float64 micro-shake cascade + SciPy CPU ALM.

Usage:
  python hunt_sota.py 45 --target 4.52942 --batch 2048 --hop-batch 1536 --gens 36
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.22")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import gc
import json
import time
import numpy as np

# Note: defer hexpack.core / hexpack.hop imports until AFTER JAX initializes GPU,
# because hexpack/core.py calls os.environ.setdefault("JAX_PLATFORMS", "cpu").
APO = float(np.sqrt(3) / 2)
_ANG = np.radians(30 + 60 * np.arange(6))
_NORMALS_NP = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)
_HEX_ANGLES = np.radians([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])
_WALL_ANGLES = np.radians([0.0, 30.0, 60.0])  # mod pi/2: hexagon edge orientations


def _ensure_imports():
    """Import hexpack.core/hop lazily after JAX initializes its GPU backend."""
    global metrics, random_init, _clamp_in_hex, _random_hex_isometry, crossover
    global find_gaps, lattice_seed, multidomain_seed, perturb, sample_hex_points
    global seed_from_minus_one, seed_from_plus_one, square_stress, symmetric_seed, vortex_seed
    if "metrics" in globals():
        return
    from hexpack.core import metrics as _metrics, random_init as _random_init
    from hexpack.hop import (
        _clamp_in_hex as _cih,
        _random_hex_isometry as _rhi,
        crossover as _xo,
        find_gaps as _fg,
        lattice_seed as _ls,
        multidomain_seed as _ms,
        perturb as _pt,
        sample_hex_points as _shp,
        seed_from_minus_one as _sm1,
        seed_from_plus_one as _sp1,
        square_stress as _ss,
        symmetric_seed as _syms,
        vortex_seed as _vs,
    )
    metrics, random_init = _metrics, _random_init
    _clamp_in_hex, _random_hex_isometry, crossover = _cih, _rhi, _xo
    find_gaps, lattice_seed, multidomain_seed, perturb = _fg, _ls, _ms, _pt
    sample_hex_points, seed_from_minus_one, seed_from_plus_one = _shp, _sm1, _sp1
    square_stress, symmetric_seed, vortex_seed = _ss, _syms, _vs


def _load(n):
    path = f"results/{n}.json"
    if os.path.exists(path):
        d = json.load(open(path))
        return float(d["s"]), np.array(d["z"], dtype=np.float64)
    return 0.0, None


def _load_sota(n):
    path = "web/friedman_sota.json"
    if os.path.exists(path):
        d = json.load(open(path))
        if str(n) in d:
            return float(d[str(n)]["val"])
    return None


def _topology_key(z, n, s_val, s_bucket=6e-5):
    """Coarse structural fingerprint: (s_bucket, 6-bin orientation histogram)."""
    t = np.mod(z[2 * n:3 * n], np.pi / 2.0)
    bins = np.floor(t / (np.pi / 12.0)).astype(int)
    bins = np.clip(bins, 0, 5)
    hist = np.bincount(bins, minlength=6)
    # Quantize histogram counts in steps of 2 so minor angle jitter collapses
    hkey = tuple(int(c // 2) for c in hist)
    # Canonicalize under 30-deg / 60-deg cyclic shifts (2-bin shifts mod 6)
    shifts = [hkey[k:] + hkey[:k] for k in (0, 2, 4)]
    rev = hkey[::-1]
    shifts += [rev[k:] + rev[:k] for k in (0, 2, 4)]
    canon = min(shifts)
    return (int(round(s_val / s_bucket)), canon)


def select_diverse_topologies(s_arr, z_arr, n, k=160, max_per_key=2, max_per_s_bucket=8):
    order = np.argsort(-s_arr)
    key_counts = {}
    s_counts = {}
    kept_s, kept_z = [], []
    for idx in order:
        sv = float(s_arr[idx])
        if not np.isfinite(sv) or sv <= 0.0:
            continue
        sb = int(round(sv / 8e-5))
        if s_counts.get(sb, 0) >= max_per_s_bucket:
            continue
        tkey = _topology_key(z_arr[idx], n, sv)
        if key_counts.get(tkey, 0) >= max_per_key:
            continue
        key_counts[tkey] = key_counts.get(tkey, 0) + 1
        s_counts[sb] = s_counts.get(sb, 0) + 1
        kept_s.append(sv)
        kept_z.append(z_arr[idx])
        if len(kept_s) >= k:
            break
    if not kept_s:
        return np.zeros(0), np.zeros((0, z_arr.shape[1]))
    return np.array(kept_s), np.stack(kept_z, axis=0)


# ---------------------------------------------------------------------------
# Brand-new structural seeds
# ---------------------------------------------------------------------------

def seed_drop_k(z_big, k_drop, rng, symmetric_c3=False):
    """Drop k_drop squares from a larger packing z_big."""
    n_big = (len(z_big) - 1) // 3
    x, y, t, s = z_big[:n_big], z_big[n_big:2 * n_big], z_big[2 * n_big:3 * n_big], float(z_big[3 * n_big])
    if symmetric_c3 and k_drop == 3 and n_big >= 6:
        # Pick 1 square and its two nearest 120-deg rotated images
        i0 = int(rng.integers(0, n_big))
        drop = [i0]
        for rot in (2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
            ca, sa = np.cos(rot), np.sin(rot)
            tx = ca * x[i0] - sa * y[i0]
            ty = sa * x[i0] + ca * y[i0]
            d2 = (x - tx) ** 2 + (y - ty) ** 2
            for cand in np.argsort(d2):
                if int(cand) not in drop:
                    drop.append(int(cand))
                    break
        drop = np.array(drop[:3])
    elif rng.random() < 0.45:
        # Drop high-stress bottleneck squares
        st = square_stress(z_big, n_big, inflate=1.015) + 1e-6
        st /= st.sum()
        drop = rng.choice(n_big, size=k_drop, replace=False, p=st)
    elif rng.random() < 0.5:
        # Drop a small local cluster
        anchor = int(rng.integers(0, n_big))
        d2 = (x - x[anchor]) ** 2 + (y - y[anchor]) ** 2
        drop = np.argsort(d2)[:k_drop]
    else:
        drop = rng.choice(n_big, size=k_drop, replace=False)

    mask = np.ones(n_big, dtype=bool)
    mask[drop] = False
    nx, ny, nt = x[mask].copy(), y[mask].copy(), t[mask].copy()
    if rng.random() < 0.65:
        sp = rng.uniform(0.02, 0.14) * s
        nx += rng.normal(0.0, sp, size=len(nx))
        ny += rng.normal(0.0, sp, size=len(ny))
        nt += rng.normal(0.0, rng.uniform(0.01, 0.12), size=len(nt))
    pts = _clamp_in_hex(np.stack([nx, ny], axis=1))
    return np.concatenate([pts[:, 0], pts[:, 1], np.mod(nt, np.pi / 2), [s * rng.uniform(0.95, 1.02)]])


def seed_insert_k(z_small, k_add, rng):
    """Insert k_add squares into empty gaps of a smaller packing."""
    z = z_small.copy()
    for _ in range(k_add):
        z = seed_from_minus_one(z, rng)
    return z


def wall_frame_core_seed(n, rng):
    """Pack squares flush along 3..6 hexagon edges (1 or 2 layers), then fill interior core."""
    s0 = np.sqrt(2.598 * 0.86 / n) * rng.uniform(0.88, 1.04)
    n_walls = int(rng.choice([3, 4, 5, 6]))
    if n_walls == 3 and rng.random() < 0.6:
        walls = [0, 2, 4] if rng.random() < 0.5 else [1, 3, 5]
    else:
        walls = sorted(rng.choice(6, size=n_walls, replace=False).tolist())

    layers = int(rng.choice([1, 2], p=[0.65, 0.35]))
    pts, angs = [], []

    for w in walls:
        # Edge w has outward normal at 30 + 60*w deg, tangent at 120 + 60*w deg
        norm_ang = np.radians(30.0 + 60.0 * w)
        tang_ang = norm_ang + np.pi / 2.0
        nx, ny = np.cos(norm_ang), np.sin(norm_ang)
        tx, ty = np.cos(tang_ang), np.sin(tang_ang)
        sq_ang = float(np.mod(tang_ang, np.pi / 2.0))
        for lay in range(layers):
            depth = APO - (lay + 0.5) * s0
            if depth < 0.15:
                continue
            # Available edge width at this depth shrinks slightly inward
            half_len = max(0.0, (1.0 - (lay + 1) * s0 / np.sqrt(3)) * 0.52)
            cnt = max(1, int(np.floor((2.0 * half_len) / s0)))
            cnt = min(cnt, max(2, int(round(1.0 / s0)) - lay))
            offset = rng.uniform(-0.15, 0.15) * s0
            for j in range(cnt):
                u = (j - 0.5 * (cnt - 1)) * s0 + offset
                px = depth * nx + u * tx
                py = depth * ny + u * ty
                pts.append((px, py))
                angs.append(sq_ang)

    # Deduplicate wall points that clash near vertices
    kept_pts, kept_angs = [], []
    min_d2 = (0.85 * s0) ** 2
    for (px, py), pa in zip(pts, angs):
        if np.max(np.array([px, py]) @ _NORMALS_NP.T) > APO - 0.45 * s0:
            continue
        ok = True
        for qx, qy in kept_pts:
            if (px - qx) ** 2 + (py - qy) ** 2 < min_d2:
                ok = False
                break
        if ok:
            kept_pts.append((px, py))
            kept_angs.append(pa)

    # Trim if wall frame already exceeded n
    if len(kept_pts) > n:
        idx = rng.choice(len(kept_pts), size=n, replace=False)
        kept_pts = [kept_pts[i] for i in idx]
        kept_angs = [kept_angs[i] for i in idx]

    # Fill remaining squares in inner core using an angled square grid
    need = n - len(kept_pts)
    if need > 0:
        core_ang = float(rng.choice(_HEX_ANGLES)) if rng.random() < 0.7 else float(rng.uniform(0.0, np.pi / 2))
        m = int(np.ceil(1.2 / s0)) + 2
        gx, gy = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
        ox, oy = rng.uniform(-0.5, 0.5, size=2) * s0
        c, sn = np.cos(core_ang), np.sin(core_ang)
        ux = gx.ravel() * s0 + ox
        uy = gy.ravel() * s0 + oy
        cand = np.stack([c * ux - sn * uy, sn * ux + c * uy], axis=1)
        # Rank by clearance from walls AND existing wall-frame squares
        clr = APO - np.max(cand @ _NORMALS_NP.T, axis=1)
        if kept_pts:
            kp = np.array(kept_pts)
            d_existing = np.sqrt(np.min(np.sum((cand[:, None, :] - kp[None, :, :]) ** 2, axis=-1), axis=1))
            score = np.minimum(clr, d_existing - 0.5 * s0)
        else:
            score = clr
        best_idx = np.argsort(-score)[:need]
        for i in best_idx:
            kept_pts.append((float(cand[i, 0]), float(cand[i, 1])))
            kept_angs.append(core_ang)

    arr = _clamp_in_hex(np.array(kept_pts, dtype=float))
    arr += rng.normal(0.0, 0.025 * s0, size=arr.shape)
    arr = _clamp_in_hex(arr)
    ang_arr = np.mod(np.array(kept_angs, dtype=float) + rng.normal(0.0, 0.03, size=n), np.pi / 2.0)
    return np.concatenate([arr[:, 0], arr[:, 1], ang_arr, [s0 * 0.84]])


def asym_vortex_seed(n, rng):
    """3-sector vortex with symmetric OR asymmetric sector counts (e.g., 16+15+14, 15+15+15)."""
    base = n // 3
    rem = n % 3
    counts = [base + (1 if i < rem else 0) for i in range(3)]
    if rng.random() < 0.65:
        # Perturb sector counts while preserving sum = n
        i, j = rng.choice(3, size=2, replace=False)
        delta = int(rng.choice([1, 2]))
        if counts[j] - delta >= 3:
            counts[i] += delta
            counts[j] -= delta

    s0 = np.sqrt(2.598 * 0.87 / n) * rng.uniform(0.86, 1.02)
    xs, ys, ts = [], [], []
    base_shift = 0.0 if rng.random() < 0.5 else rng.uniform(-0.18, 0.28)
    for sec in range(3):
        cnt = counts[sec]
        r_mid = max(2, int(round(np.sqrt(cnt))))
        n_rows = int(rng.choice([max(2, r_mid - 1), r_mid, r_mid + 1]))
        bc = cnt // n_rows
        ex = cnt % n_rows
        rows = [bc + (1 if r < ex else 0) for r in range(n_rows)]
        if rng.random() < 0.5:
            rows.reverse()
        shift = base_shift + rng.normal(0.0, 0.04)
        a = sec * 2.0 * np.pi / 3.0
        ca, sa = np.cos(a), np.sin(a)
        for r, ncols in enumerate(rows):
            y = APO - (r + 0.5) * s0
            x_left = (y + 0.5 * s0) / np.sqrt(3) - 1.0 + 0.5 * s0 + r * shift * s0
            for c_idx in range(ncols):
                px = x_left + c_idx * s0
                py = y
                xs.append(ca * px - sa * py)
                ys.append(sa * px + ca * py)
                ts.append(a)

    all_pts = _clamp_in_hex(np.stack([xs, ys], axis=1))
    all_pts += rng.normal(0.0, 0.025 * s0, size=all_pts.shape)
    all_pts = _clamp_in_hex(all_pts)
    all_ts = np.mod(np.array(ts) + rng.normal(0.0, 0.03, size=n), np.pi / 2.0)
    return np.concatenate([all_pts[:, 0], all_pts[:, 1], all_ts, [s0 * 0.88]])


def band_strip_seed(n, rng):
    """Horizontal grid core + angled side strips flush against the 4 diagonal walls."""
    s0 = np.sqrt(2.598 * 0.86 / n) * rng.uniform(0.88, 1.02)
    # Decide how many squares go in the central 0-deg band vs left/right 60/120-deg strips
    side_frac = rng.uniform(0.22, 0.48)
    n_side_target = int(round(n * side_frac))
    pts, angs = [], []

    # Diagonal walls: w=0 (30 deg), w=2 (150 deg), w=3 (210 deg), w=5 (330 deg)
    diag_walls = [0, 2, 3, 5]
    per_wall = max(1, n_side_target // 4)
    for w in diag_walls:
        norm_ang = np.radians(30.0 + 60.0 * w)
        tang_ang = norm_ang + np.pi / 2.0
        nx, ny = np.cos(norm_ang), np.sin(norm_ang)
        tx, ty = np.cos(tang_ang), np.sin(tang_ang)
        sq_ang = float(np.mod(tang_ang, np.pi / 2.0))
        depth = APO - 0.5 * s0
        for j in range(per_wall):
            u = (j - 0.5 * (per_wall - 1)) * s0
            pts.append((depth * nx + u * tx, depth * ny + u * ty))
            angs.append(sq_ang)

    # Fill remainder in central 0-deg rectangular/hexagonal grid
    need = max(0, n - len(pts))
    if need > 0:
        m = int(np.ceil(1.2 / s0)) + 2
        gx, gy = np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1))
        ox, oy = rng.uniform(-0.5, 0.5, size=2) * s0
        cand = np.stack([gx.ravel() * s0 + ox, gy.ravel() * s0 + oy], axis=1)
        clr = APO - np.max(cand @ _NORMALS_NP.T, axis=1)
        if pts:
            kp = np.array(pts)
            d_ex = np.sqrt(np.min(np.sum((cand[:, None, :] - kp[None, :, :]) ** 2, axis=-1), axis=1))
            score = np.minimum(clr, d_ex - 0.5 * s0)
        else:
            score = clr
        idx = np.argsort(-score)[:need]
        for i in idx:
            pts.append((float(cand[i, 0]), float(cand[i, 1])))
            angs.append(0.0)

    pts = pts[:n]
    angs = angs[:n]
    arr = _clamp_in_hex(np.array(pts, dtype=float))
    arr += rng.normal(0.0, 0.025 * s0, size=arr.shape)
    arr = _clamp_in_hex(arr)
    ang_arr = np.mod(np.array(angs, dtype=float) + rng.normal(0.0, 0.03, size=n), np.pi / 2.0)
    z = np.concatenate([arr[:, 0], arr[:, 1], ang_arr, [s0 * 0.85]])
    return _random_hex_isometry(z, n, rng)


# ---------------------------------------------------------------------------
# Next-level LNS / Ruin-and-Recreate & Crossover moves
# ---------------------------------------------------------------------------

def sota_perturb(z, n, rng):
    """Enhanced basin-hopping move set including Large Neighborhood Search (ruin-and-recreate)."""
    move = rng.choice(
        [
            "ruin_disk",
            "ruin_wedge",
            "domain_reorient",
            "edge_slide",
            "stress",
            "teleport",
            "cluster",
            "micro",
            "global",
            "rotate",
        ],
        p=[0.18, 0.12, 0.10, 0.08, 0.16, 0.11, 0.09, 0.07, 0.05, 0.04],
    )
    if move in ("stress", "teleport", "cluster", "micro", "global", "rotate"):
        zp, _ = perturb(z, n, rng, move=move)
        return zp

    z2 = np.array(z, dtype=float, copy=True)
    x, y, t = z2[:n], z2[n:2 * n], z2[2 * n:3 * n]
    s = max(float(z2[3 * n]), 0.05)

    if move == "ruin_disk":
        # Rip out k = 6..14 nearest squares around a bottleneck or random point and re-pack them
        if rng.random() < 0.55:
            st_w = square_stress(z2, n, inflate=1.015) + 1e-6
            st_w /= st_w.sum()
            anchor = int(rng.choice(n, p=st_w))
            cx, cy = x[anchor], y[anchor]
        else:
            pt = sample_hex_points(1, rng, margin=0.82)[0]
            cx, cy = pt[0], pt[1]
        k = int(rng.integers(6, min(15, n // 2) + 1))
        d2 = (x - cx) ** 2 + (y - cy) ** 2
        idx = np.argsort(d2)[:k]
        # Re-seed those k squares in the cleared pocket with a coherent new angle or random spread
        rad = np.sqrt(float(d2[idx[-1]])) + 0.35 * s
        new_ang = float(rng.choice(_WALL_ANGLES)) if rng.random() < 0.65 else float(rng.uniform(0.0, np.pi / 2))
        if rng.random() < 0.5:
            # Mini-grid inside the pocket
            side = int(np.ceil(np.sqrt(k)))
            gx, gy = np.meshgrid(np.arange(side), np.arange(side))
            ux = (gx.ravel() - 0.5 * (side - 1)) * s * 0.96
            uy = (gy.ravel() - 0.5 * (side - 1)) * s * 0.96
            c, sn = np.cos(new_ang), np.sin(new_ang)
            px = cx + c * ux - sn * uy
            py = cy + sn * ux + c * uy
            # Sort by closeness to pocket center
            pick = np.argsort((px - cx) ** 2 + (py - cy) ** 2)[:k]
            x[idx] = px[pick] + rng.normal(0.0, 0.08 * s, size=k)
            y[idx] = py[pick] + rng.normal(0.0, 0.08 * s, size=k)
            t[idx] = new_ang + rng.normal(0.0, 0.08, size=k)
        else:
            ang_p = rng.uniform(0.0, 2.0 * np.pi, size=k)
            rad_p = np.sqrt(rng.random(k)) * rad
            x[idx] = cx + rad_p * np.cos(ang_p)
            y[idx] = cy + rad_p * np.sin(ang_p)
            t[idx] = new_ang + rng.normal(0.0, 0.35, size=k)
        # Gentle relaxation on all other squares
        x[:] += rng.normal(0.0, 0.03 * s, size=n)
        y[:] += rng.normal(0.0, 0.03 * s, size=n)
        z2[3 * n] = s * rng.uniform(0.84, 0.93)

    elif move == "ruin_wedge":
        # Rip out all squares along one random hexagon wall or 90-120 deg wedge
        w = int(rng.integers(0, 6))
        norm_ang = np.radians(30.0 + 60.0 * w)
        nx, ny = np.cos(norm_ang), np.sin(norm_ang)
        proj = x * nx + y * ny
        k = int(rng.integers(6, min(14, n // 2) + 1))
        idx = np.argsort(-proj)[:k]
        # Re-align to that wall's tangent angle + slight jitter
        tang_ang = float(np.mod(norm_ang + np.pi / 2.0, np.pi / 2.0))
        tx, ty = -ny, nx
        # Place in 1-2 rows flush against the wall
        row1 = min(k, max(3, int(round(1.0 / s))))
        for pos, sq_i in enumerate(idx):
            lay = 0 if pos < row1 else 1
            j = pos if lay == 0 else (pos - row1)
            cnt = row1 if lay == 0 else (k - row1)
            depth = APO - (lay + 0.5) * s * 0.95
            u = (j - 0.5 * (cnt - 1)) * s * 0.96
            x[sq_i] = depth * nx + u * tx + rng.normal(0.0, 0.06 * s)
            y[sq_i] = depth * ny + u * ty + rng.normal(0.0, 0.06 * s)
            t[sq_i] = tang_ang + rng.normal(0.0, 0.05)
        z2[3 * n] = s * rng.uniform(0.85, 0.94)

    elif move == "domain_reorient":
        # Coherently rotate a spatial patch of 5..12 squares to a new hex-aligned orientation
        anchor = int(rng.integers(0, n))
        k = int(rng.integers(5, min(13, n // 2) + 1))
        d2 = (x - x[anchor]) ** 2 + (y - y[anchor]) ** 2
        idx = np.argsort(d2)[:k]
        new_ang = float(rng.choice(_HEX_ANGLES))
        t[idx] = new_ang + rng.normal(0.0, 0.06, size=k)
        x[idx] += rng.normal(0.0, 0.14 * s, size=k)
        y[idx] += rng.normal(0.0, 0.14 * s, size=k)
        z2[3 * n] = s * rng.uniform(0.86, 0.95)

    elif move == "edge_slide":
        # Pick a square and slide all squares roughly collinear along its axis
        anchor = int(rng.integers(0, n))
        ang = t[anchor] + (0.0 if rng.random() < 0.5 else np.pi / 2.0)
        ux, uy = np.cos(ang), np.sin(ang)
        vx, vy = -uy, ux
        perp = np.abs((x - x[anchor]) * vx + (y - y[anchor]) * vy)
        idx = np.where(perp < 0.65 * s)[0]
        if len(idx) >= 2:
            shift = rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.75) * s
            x[idx] += shift * ux
            y[idx] += shift * uy
            # Teleport the square pushed closest to the boundary to the biggest gap
            proj = np.max(np.stack([x[idx], y[idx]], axis=1) @ _NORMALS_NP.T, axis=1)
            pushed = idx[int(np.argmax(proj))]
            gaps = find_gaps(z2, n, rng, num_samples=250, top_k=5)
            g = gaps[int(rng.integers(0, len(gaps)))]
            x[pushed], y[pushed] = g[0], g[1]
            t[pushed] = float(rng.choice(_WALL_ANGLES)) + rng.normal(0.0, 0.08)
        z2[3 * n] = s * rng.uniform(0.88, 0.96)

    pts = _clamp_in_hex(np.stack([x, y], axis=1))
    z2[:n] = pts[:, 0]
    z2[n:2 * n] = pts[:, 1]
    z2[2 * n:3 * n] = np.mod(z2[2 * n:3 * n], np.pi / 2.0)
    return z2


def wedge_crossover(z_a, z_b, n, rng):
    """Splice a 120-deg sector from packing A into packing B (great for 3-sector motifs)."""
    if rng.random() < 0.55:
        return crossover(z_a, z_b, n, rng)
    a = _random_hex_isometry(z_a, n, rng)
    b = _random_hex_isometry(z_b, n, rng)
    phi0 = rng.uniform(0.0, 2.0 * np.pi)
    width = rng.uniform(np.pi / 2.0, 2.0 * np.pi / 3.0)
    ang_a = np.mod(np.arctan2(a[n:2 * n], a[:n]) - phi0, 2.0 * np.pi)
    ang_b = np.mod(np.arctan2(b[n:2 * n], b[:n]) - phi0, 2.0 * np.pi)
    ia = np.where(ang_a < width)[0]
    ib = np.where(ang_b >= width)[0]
    xs = np.concatenate([a[:n][ia], b[:n][ib]])
    ys = np.concatenate([a[n:2 * n][ia], b[n:2 * n][ib]])
    ts = np.concatenate([a[2 * n:3 * n][ia], b[2 * n:3 * n][ib]])
    s = 0.5 * (float(a[3 * n]) + float(b[3 * n]))
    if len(xs) > n:
        # Drop squares closest to wedge boundaries
        da = np.minimum(ang_a[ia], width - ang_a[ia])
        db = np.minimum(ang_b[ib] - width, 2.0 * np.pi - ang_b[ib])
        keep = np.argsort(-np.concatenate([da, db]))[:n]
        xs, ys, ts = xs[keep], ys[keep], ts[keep]
    elif len(xs) < n:
        need = n - len(xs)
        z_part = np.concatenate([xs, ys, ts, [s]])
        gaps = find_gaps(z_part, len(xs), rng, num_samples=250, top_k=max(need, 6))
        xs = np.concatenate([xs, gaps[:need, 0]])
        ys = np.concatenate([ys, gaps[:need, 1]])
        ts = np.concatenate([ts, rng.uniform(0.0, np.pi / 2.0, size=need)])
    pts = _clamp_in_hex(np.stack([xs, ys], axis=1))
    return np.concatenate([pts[:, 0], pts[:, 1], np.mod(ts, np.pi / 2.0), [s * rng.uniform(0.85, 0.93)]])


def micro_shake_f64_batch(elites_z, n, batch_size, rng):
    """Generate targeted fine-scale perturbations + wall-angle snaps for float64 GPU polish."""
    seeds = [z.copy() for z in elites_z]
    while len(seeds) < batch_size:
        base = elites_z[int(rng.integers(0, len(elites_z)))].copy()
        x, y, t = base[:n], base[n:2 * n], base[2 * n:3 * n]
        s = float(base[3 * n])
        mode = int(rng.integers(0, 4))
        if mode == 0:
            # Tiny global jitter
            sp = rng.uniform(0.005, 0.045) * s
            st = rng.uniform(0.005, 0.06)
            x[:] += rng.normal(0.0, sp, size=n)
            y[:] += rng.normal(0.0, sp, size=n)
            t[:] += rng.normal(0.0, st, size=n)
            base[3 * n] = s * rng.uniform(0.985, 1.002)
        elif mode == 1:
            # Snap near-wall angles to exact 0/30/60 deg + micro jitter
            tm = np.mod(t, np.pi / 2.0)
            for target_a in _WALL_ANGLES:
                near = np.abs(tm - target_a) < np.radians(4.5)
                t[near] = target_a
            x[:] += rng.normal(0.0, 0.015 * s, size=n)
            y[:] += rng.normal(0.0, 0.015 * s, size=n)
            base[3 * n] = s * rng.uniform(0.985, 1.001)
        elif mode == 2:
            # Bottleneck stress kick (2..5 squares)
            st_w = square_stress(base, n, inflate=1.008) + 1e-6
            st_w /= st_w.sum()
            anchor = int(rng.choice(n, p=st_w))
            k = int(rng.integers(2, 6))
            d2 = (x - x[anchor]) ** 2 + (y - y[anchor]) ** 2
            idx = np.argsort(d2)[:k]
            x[idx] += rng.normal(0.0, rng.uniform(0.03, 0.16) * s, size=k)
            y[idx] += rng.normal(0.0, rng.uniform(0.03, 0.16) * s, size=k)
            t[idx] += rng.normal(0.0, rng.uniform(0.03, 0.22), size=k)
            base[3 * n] = s * rng.uniform(0.96, 0.998)
        else:
            # 1-square stress teleport
            zp, _ = perturb(base, n, rng, move="stress")
            base = zp
        pts = _clamp_in_hex(np.stack([base[:n], base[n:2 * n]], axis=1))
        base[:n] = pts[:, 0]
        base[n:2 * n] = pts[:, 1]
        base[2 * n:3 * n] = np.mod(base[2 * n:3 * n], np.pi / 2.0)
        seeds.append(base)
    return np.stack(seeds[:batch_size], axis=0)


# ---------------------------------------------------------------------------
# In-subspace Symmetry Basin-Hopping (C3, D1v, D1h, C2)
# ---------------------------------------------------------------------------

def deep_sym_search(n, batch_per_spec, sym_gens, rng):
    """Run symmetry-constrained search PLUS in-subspace basin-hopping before lifting."""
    import jax
    import jax.numpy as jnp
    from hexpack.gpu import _gpu_device, _kernel_cache, _make_kernels
    from hexpack.sym import _make_sym_kernels, _sym_kernel_cache

    dev = _gpu_device()
    start_m = n % 2
    specs = []
    if n % 6 in (0, 1) and n >= 6:
        specs.append(("c6", 0, False))
    if n % 3 in (0, 1) and n >= 3:
        specs.append(("c3", 0, False))
    specs.append(("c2", 0, False))
    for grp in ("d1v", "d1h"):
        for m in (start_m, start_m + 2, start_m + 4, start_m + 6):
            if m <= n:
                specs.append((grp, m, False))
        for m in (start_m, start_m + 2):
            if 0 < m <= n:
                specs.append((grp, m, True))
    ctr = n % 2
    for mx in range(0, 3):
        for my in range(0, 3):
            rem = n - 2 * mx - 2 * my - ctr
            if rem >= 0 and rem % 4 == 0:
                specs.append(("d2", (mx, my, ctr), False))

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

        u_np = np.asarray(u, dtype=np.float64)
        sc_np = np.asarray(sc32, dtype=np.float64)
        z_np = np.asarray(z32, dtype=np.float64)

        # In-subspace basin-hopping on the strongest symmetry families
        do_hop = sym_gens > 0 and (spec[0] in ("c3", "c2") or (spec[0] in ("d1v", "d1h") and spec[1] <= start_m + 4 and not spec[2]))
        if do_hop:
            best_u_list = [u_np]
            best_sc_list = [sc_np]
            best_z_list = [z_np]
            for _ in range(sym_gens):
                all_sc = np.concatenate(best_sc_list)
                all_u = np.vstack(best_u_list)
                valid = np.where(np.isfinite(all_sc) & (all_sc > 0.0))[0]
                if len(valid) == 0:
                    break
                top = valid[np.argsort(-all_sc[valid])[:32]]
                hop_B = max(batch_per_spec // 2, 128)
                u_hop = np.empty((hop_B, all_u.shape[1]), dtype=np.float64)
                for j in range(hop_B):
                    p = all_u[top[j % len(top)]].copy()
                    # Perturb reduced coordinates (leave s at p[-1] slightly shrunk)
                    dim = len(p) - 1
                    scale = rng.uniform(0.02, 0.14)
                    if rng.random() < 0.5:
                        k_sub = int(rng.integers(1, max(2, dim // 3)))
                        sub = rng.choice(dim, size=k_sub, replace=False)
                        p[sub] += rng.normal(0.0, scale, size=k_sub)
                    else:
                        p[:dim] += rng.normal(0.0, scale * 0.5, size=dim)
                    p[-1] = max(0.02, p[-1] * rng.uniform(0.86, 0.96))
                    u_hop[j] = p
                uh = jax.device_put(jnp.asarray(u_hop, dtype=jnp.float32), dev)
                uh = adam32(uh, jax.device_put(jnp.float32(25.0), dev), jax.device_put(jnp.float32(1.2e-2), dev))
                for mu in (150.0, 1.5e3, 1.5e4):
                    uh = lbfgs32(uh, jax.device_put(jnp.float32(mu), dev))
                sch, _, zh = eval32(uh)
                jax.block_until_ready(sch)
                best_u_list.append(np.asarray(uh, dtype=np.float64))
                best_sc_list.append(np.asarray(sch, dtype=np.float64))
                best_z_list.append(np.asarray(zh, dtype=np.float64))
            sc_np = np.concatenate(best_sc_list)
            z_np = np.vstack(best_z_list)

        score = np.where(np.isfinite(sc_np), sc_np, -1.0)
        order = np.argsort(-score)[:16]
        tag = f"{spec[0]}:{spec[1]}{'d' if spec[2] else ''}"
        for j in order:
            if np.isfinite(sc_np[j]) and sc_np[j] > 0.0:
                lifted_z.append(z_np[j])
                lifted_tags.append(tag)

    if not lifted_z:
        return np.zeros(0), np.zeros((0, 3 * n + 1)), []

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


# ---------------------------------------------------------------------------
# Main SOTA Hunter
# ---------------------------------------------------------------------------

def build_wave0_seeds(n, batch_size, rng):
    _, z_cur = _load(n)
    neighbors_big = [(k, _load(n + k)[1]) for k in (1, 2, 3) if _load(n + k)[1] is not None]
    neighbors_small = [(k, _load(n - k)[1]) for k in (1, 2) if n - k >= 1 and _load(n - k)[1] is not None]

    seeds = []
    if z_cur is not None:
        seeds.append(z_cur.copy())
        for _ in range(batch_size // 8):
            seeds.append(sota_perturb(z_cur, n, rng))

    # Multi-drop from n+1, n+2, n+3 (huge for n=45 using 46, 47, 48!)
    for k_drop, zb in neighbors_big:
        cnt = batch_size // 10
        for i in range(cnt):
            if k_drop == 1 and i < (n + 1):
                seeds.append(seed_from_plus_one(zb, i))
            elif k_drop == 3 and i < cnt // 2:
                seeds.append(seed_drop_k(zb, 3, rng, symmetric_c3=True))
            else:
                seeds.append(seed_drop_k(zb, k_drop, rng, symmetric_c3=False))

    # Multi-insert from n-1, n-2
    for k_add, zs in neighbors_small:
        for _ in range(batch_size // 14):
            seeds.append(seed_insert_k(zs, k_add, rng))

    rem = max(0, batch_size - len(seeds))
    buckets = [
        ("wall_frame", int(rem * 0.20)),
        ("asym_vortex", int(rem * 0.18)),
        ("band_strip", int(rem * 0.16)),
        ("vortex", int(rem * 0.12)),
        ("multidomain", int(rem * 0.12)),
        ("lattice", int(rem * 0.08)),
        ("sym", int(rem * 0.07)),
    ]
    used = sum(c for _, c in buckets)
    buckets.append(("random", max(0, rem - used)))

    for kind, cnt in buckets:
        for _ in range(cnt):
            if kind == "wall_frame":
                seeds.append(wall_frame_core_seed(n, rng))
            elif kind == "asym_vortex":
                seeds.append(asym_vortex_seed(n, rng))
            elif kind == "band_strip":
                seeds.append(band_strip_seed(n, rng))
            elif kind == "vortex":
                seeds.append(vortex_seed(n, rng))
            elif kind == "multidomain":
                seeds.append(multidomain_seed(n, rng))
            elif kind == "lattice":
                seeds.append(lattice_seed(n, rng))
            elif kind == "sym":
                seeds.append(symmetric_seed(n, rng))
            else:
                seeds.append(random_init(n, rng))

    return np.stack(seeds[:batch_size], axis=0)


def build_hop_batch(n, elite_s, elite_z, batch_size, rng, neighbors_big, neighbors_small, bold=True):
    k = len(elite_s)
    ranks = np.arange(k, dtype=np.float64)
    temp = max(k / 2.5, 4.0) if bold else max(k / 4.5, 3.0)
    probs = np.exp(-ranks / temp)
    probs /= probs.sum()

    n_fresh = max(batch_size // 9, 16)
    n_xover = (batch_size // 5) if (bold and k >= 2) else 0
    n_child = batch_size - n_fresh - n_xover
    seeds = []

    for _ in range(n_child):
        p_idx = int(rng.choice(k, p=probs))
        if bold:
            seeds.append(sota_perturb(elite_z[p_idx], n, rng))
        else:
            # Gentle/local refinement moves
            mv = rng.choice(["stress", "micro", "cluster", "edge_slide", "rotate"], p=[0.32, 0.26, 0.18, 0.12, 0.12])
            if mv == "edge_slide":
                seeds.append(sota_perturb(elite_z[p_idx], n, rng))
            else:
                zp, _ = perturb(elite_z[p_idx], n, rng, move=mv)
                seeds.append(zp)

    for _ in range(n_xover):
        ia, ib = rng.choice(k, size=2, replace=False, p=probs)
        seeds.append(wedge_crossover(elite_z[ia], elite_z[ib], n, rng))

    for i in range(n_fresh):
        r = i % 9
        if r == 0 and neighbors_big:
            kd, zb = neighbors_big[int(rng.integers(0, len(neighbors_big)))]
            seeds.append(seed_drop_k(zb, kd, rng, symmetric_c3=(kd == 3 and rng.random() < 0.4)))
        elif r == 1 and neighbors_small:
            ka, zs = neighbors_small[int(rng.integers(0, len(neighbors_small)))]
            seeds.append(seed_insert_k(zs, ka, rng))
        elif r == 2:
            seeds.append(wall_frame_core_seed(n, rng))
        elif r == 3:
            seeds.append(asym_vortex_seed(n, rng))
        elif r == 4:
            seeds.append(band_strip_seed(n, rng))
        elif r == 5:
            seeds.append(vortex_seed(n, rng))
        elif r == 6:
            seeds.append(multidomain_seed(n, rng))
        elif r == 7:
            seeds.append(lattice_seed(n, rng))
        else:
            seeds.append(random_init(n, rng))

    return np.stack(seeds[:batch_size], axis=0)


def save_if_improved(n, best_s, best_v, best_z, old_s, target_invs, seed, tag="hunt_sota"):
    from hexpack.plot import draw

    if best_s <= old_s + 1e-11:
        return old_s, False
    os.makedirs("results", exist_ok=True)
    json.dump(
        dict(n=n, s=float(best_s), seed=int(seed), method=tag, z=[float(v) for v in best_z]),
        open(f"results/{n}.json", "w"),
    )
    draw(np.array(best_z, dtype=np.float64), n, f"results/{n}.png", s=float(best_s))
    m = metrics(n, best_s)
    sota_str = ""
    if target_invs is not None:
        gap = (m["hex_side"] - target_invs) / target_invs * 100.0
        sota_str = f"  *** NEW SOTA! ({gap:+.4f}%) ***" if m["hex_side"] < target_invs else f"  (vs SOTA {target_invs:.5f}: {gap:+.4f}%)"
    print(
        f"  >>> SAVED n={n} s={best_s:.8f} 1/s={m['hex_side']:.6f} ratio={m['ratio']:.2%} "
        f"viol={best_v:.1e} (+{best_s - old_s:.6f}){sota_str}",
        flush=True,
    )
    return float(best_s), True


def hunt(n, batch_size, hop_batch_size, sym_batch, sym_gens, gens, polish_k, cpu_top, f64_shake_batch, target_invs, seed, use_homotopy=True):
    _ensure_imports()
    from hexpack.gpu import (
        alm_polish_cpu_batch,
        batch_optimize,
        gpu_alm_batch,
        homotopy_optimize,
    )

    t0 = time.time()
    rng = np.random.default_rng(seed)
    old_s, old_z = _load(n)
    if target_invs is None:
        target_invs = _load_sota(n)
    target_s = (1.0 / target_invs) if target_invs else None

    neighbors_big = [(k, _load(n + k)[1]) for k in (1, 2, 3) if _load(n + k)[1] is not None]
    neighbors_small = [(k, _load(n - k)[1]) for k in (1, 2) if n - k >= 1 and _load(n - k)[1] is not None]

    print(
        f"=== SOTA HUNT n={n} | cur 1/s={1/old_s if old_s else 0:.6f} (s={old_s:.8f}) "
        f"| target SOTA 1/s={target_invs} (s>{target_s:.8f}) ===",
        flush=True,
    )

    s_pool, z_pool = [], []
    if old_z is not None:
        s_pool.append(np.array([old_s]))
        z_pool.append(old_z[None, :])

    # Phase 0: Deep Symmetry Exploration + in-subspace basin-hopping
    if sym_batch > 0:
        ts0 = time.time()
        s_sym, z_sym, tags = deep_sym_search(n, batch_per_spec=sym_batch, sym_gens=sym_gens, rng=rng)
        if len(s_sym):
            bi = int(np.argmax(s_sym))
            print(
                f"  [Phase 0: sym] {time.time()-ts0:.1f}s ({len(s_sym)} lifted), "
                f"best={s_sym[bi]:.6f} (1/s={1/s_sym[bi]:.6f} via {tags[bi]})",
                flush=True,
            )
            s_pool.append(s_sym)
            z_pool.append(z_sym)

    # Phase 1: Circle-to-square homotopy wave
    if use_homotopy:
        th0 = time.time()
        z_hom0 = np.stack([random_init(n, rng) for _ in range(batch_size)], axis=0)
        s_hom, _, z_hom = homotopy_optimize(z_hom0, n, refine_top_k=128, refine_mus=(1e5, 1e6))
        if len(s_hom):
            bh = float(np.max(s_hom))
            print(
                f"  [Phase 1: homotopy] {time.time()-th0:.1f}s, best={bh:.6f} (1/s={1/bh:.6f})",
                flush=True,
            )
            s_pool.append(s_hom)
            z_pool.append(z_hom)

    # Phase 2: Wave 0 broad structural + multi-neighbor exploration
    tw0 = time.time()
    z0 = build_wave0_seeds(n, batch_size, rng)
    s_w0, _, z_w0 = batch_optimize(
        z0,
        n,
        adam_schedule=((10.0, 2e-2), (60.0, 8e-3)),
        lbfgs_mus=(150.0, 1.5e3, 1.5e4),
        adam_steps=200,
        lbfgs_steps=200,
        memory_size=12,
        refine_top_k=192,
        refine_mus=(1e5, 1e6),
        use_f64=False,
    )
    s_pool.append(s_w0)
    z_pool.append(z_w0)

    elite_s, elite_z = select_diverse_topologies(np.concatenate(s_pool), np.vstack(z_pool), n, k=160)
    print(
        f"  [Phase 2: wave0] {time.time()-tw0:.1f}s | archive={len(elite_s)} | "
        f"top5 1/s={[round(1/float(x), 6) for x in elite_s[:5]]}",
        flush=True,
    )

    cur_saved_s = old_s
    # Phase 3: Deep evolutionary Ruin-and-Recreate generations
    for g in range(1, gens + 1):
        tg0 = time.time()
        half = hop_batch_size // 2
        zb_gentle = build_hop_batch(n, elite_s, elite_z, half, rng, neighbors_big, neighbors_small, bold=False)
        sg1, _, zg1 = batch_optimize(
            zb_gentle,
            n,
            adam_schedule=(),
            lbfgs_mus=(80.0, 800.0, 1e4),
            adam_steps=200,
            lbfgs_steps=220,
            memory_size=12,
            refine_top_k=128,
            refine_mus=(1e5, 1e6),
            use_f64=False,
        )
        zb_bold = build_hop_batch(n, elite_s, elite_z, hop_batch_size - half, rng, neighbors_big, neighbors_small, bold=True)
        sg2, _, zg2 = batch_optimize(
            zb_bold,
            n,
            adam_schedule=((20.0, 1.2e-2),),
            lbfgs_mus=(150.0, 1.5e3, 1.5e4),
            adam_steps=200,
            lbfgs_steps=220,
            memory_size=12,
            refine_top_k=128,
            refine_mus=(1e5, 1e6),
            use_f64=False,
        )
        elite_s, elite_z = select_diverse_topologies(
            np.concatenate([elite_s, sg1, sg2]),
            np.vstack([elite_z, zg1, zg2]),
            n,
            k=160,
        )
        top_invs = 1.0 / float(elite_s[0])
        gap_str = f" ({(top_invs - target_invs)/target_invs*100:+.4f}% vs SOTA)" if target_invs else ""
        print(
            f"  [gen {g:2d}/{gens}] {time.time()-tg0:.1f}s (tot {time.time()-t0:.0f}s) | "
            f"best_gpu 1/s={top_invs:.6f}{gap_str} | top5={[round(1/float(x), 6) for x in elite_s[:5]]}",
            flush=True,
        )

        # Checkpoint float64 GPU ALM every 8 gens (or immediately if beating target)
        if g % 8 == 0 or (target_s is not None and float(elite_s[0]) > target_s - 2e-5):
            cand_z = elite_z[: min(polish_k, len(elite_z))]
            gpu_pol = gpu_alm_batch(cand_z, n, outer_iters=12, inner_steps=160, rho0=1e4)
            # Feed polished winners back into elite pool
            pol_s = np.array([r[0] for r in gpu_pol])
            pol_z = np.stack([np.array(r[2], dtype=np.float64) for r in gpu_pol], axis=0)
            elite_s, elite_z = select_diverse_topologies(
                np.concatenate([elite_s, pol_s]),
                np.vstack([elite_z, pol_z]),
                n,
                k=160,
            )
            if gpu_pol[0][0] > cur_saved_s + 1e-11:
                # Certify top 2 with SciPy CPU ALM before saving
                cpu_pol = alm_polish_cpu_batch(
                    [r[2] for r in gpu_pol[: min(2, len(gpu_pol))]],
                    n,
                    iters=14,
                    rho0=5e4,
                    maxiter=1200,
                    max_workers=2,
                )
                bs, bv, bz = cpu_pol[0] if cpu_pol[0][0] >= gpu_pol[0][0] else gpu_pol[0]
                cur_saved_s, _ = save_if_improved(n, bs, bv, bz, cur_saved_s, target_invs, seed)

    # Phase 4: Final float64 GPU ALM on top polish_k + float64 micro-shake cascade + SciPy CPU ALM
    print(f"  [Phase 4: final f64 ALM + micro-shake cascade]...", flush=True)
    cand_z = elite_z[: min(max(polish_k, 32), len(elite_z))]
    gpu_pol = gpu_alm_batch(cand_z, n, outer_iters=14, inner_steps=180, rho0=1e4)

    if f64_shake_batch > 0 and len(gpu_pol) > 0:
        top_elites_f64 = [np.array(r[2], dtype=np.float64) for r in gpu_pol[: min(16, len(gpu_pol))]]
        z_shake = micro_shake_f64_batch(top_elites_f64, n, f64_shake_batch, rng)
        s_sh, _, z_sh = batch_optimize(
            z_shake,
            n,
            adam_schedule=(),
            lbfgs_mus=(2e3, 2e4, 2e5, 2e6),
            adam_steps=100,
            lbfgs_steps=200,
            memory_size=14,
            refine_top_k=min(64, f64_shake_batch),
            refine_mus=(1e7,),
            use_f64=True,
        )
        ord_sh = np.argsort(-s_sh)[: min(32, len(s_sh))]
        gpu_pol2 = gpu_alm_batch(z_sh[ord_sh], n, outer_iters=14, inner_steps=180, rho0=2e4)
        gpu_pol = sorted(gpu_pol + gpu_pol2, key=lambda r: -r[0])

    # Deduplicate top winners before heavy SciPy CPU ALM
    uniq = []
    seen_b = set()
    for r in gpu_pol:
        b = int(round(r[0] / 1e-6))
        if b not in seen_b:
            seen_b.add(b)
            uniq.append(r)
        if len(uniq) >= cpu_top:
            break

    cpu_pol = alm_polish_cpu_batch(
        [r[2] for r in uniq], n, iters=18, rho0=5e4, maxiter=1800, max_workers=min(cpu_top, 8)
    )
    all_fin = sorted(cpu_pol + uniq[:2], key=lambda r: -r[0])
    best_s, best_v, best_z = all_fin[0]
    cur_saved_s, _ = save_if_improved(n, best_s, best_v, best_z, cur_saved_s, target_invs, seed)

    m = metrics(n, max(best_s, cur_saved_s))
    print(
        f"=== HUNT COMPLETE n={n} in {time.time()-t0:.1f}s | best 1/s={m['hex_side']:.6f} "
        f"(s={max(best_s, cur_saved_s):.8f}, ratio={m['ratio']:.2%}) | SOTA={target_invs} ===",
        flush=True,
    )
    gc.collect()


def _build_island_wave0(kind, n, batch_size, rng, sym_by_tag, neighbors_big, neighbors_small, old_z):
    seeds = []
    if kind == "cold_random":
        for _ in range(batch_size):
            seeds.append(random_init(n, rng))
    elif kind == "cold_c3_vortex":
        for tag, zs in sym_by_tag.items():
            if tag.startswith("c3:") or tag.startswith("c6:"):
                for z in zs:
                    seeds.append(z.copy())
                    for _ in range(8):
                        seeds.append(sota_perturb(z, n, rng))
        # Also include C3 triple drops from n+3 (e.g. 48 -> 45)
        for kd, zb in neighbors_big:
            if kd == 3:
                for _ in range(batch_size // 5):
                    seeds.append(seed_drop_k(zb, 3, rng, symmetric_c3=True))
        while len(seeds) < batch_size:
            if rng.random() < 0.65:
                seeds.append(asym_vortex_seed(n, rng))
            else:
                seeds.append(vortex_seed(n, rng))
    elif kind == "cold_mirror_band":
        for tag, zs in sym_by_tag.items():
            if tag.startswith("d1") or tag.startswith("d2"):
                for z in zs:
                    seeds.append(z.copy())
                    for _ in range(4):
                        seeds.append(sota_perturb(z, n, rng))
        while len(seeds) < batch_size:
            if rng.random() < 0.65:
                seeds.append(band_strip_seed(n, rng))
            else:
                seeds.append(symmetric_seed(n, rng))
    elif kind == "cold_2dom_lattice":
        for tag, zs in sym_by_tag.items():
            if tag.startswith("c2:"):
                for z in zs:
                    seeds.append(z.copy())
                    for _ in range(10):
                        seeds.append(sota_perturb(z, n, rng))
        while len(seeds) < batch_size:
            r = rng.random()
            if r < 0.55:
                seeds.append(multidomain_seed(n, rng))
            elif r < 0.85:
                seeds.append(lattice_seed(n, rng))
            else:
                seeds.append(random_init(n, rng))
    elif kind == "cold_wall_frame":
        while len(seeds) < batch_size:
            if rng.random() < 0.78:
                seeds.append(wall_frame_core_seed(n, rng))
            else:
                seeds.append(band_strip_seed(n, rng))
    elif kind == "cold_neighbors":
        for kd, zb in neighbors_big:
            for i in range(batch_size // max(1, len(neighbors_big) + len(neighbors_small))):
                if kd == 1 and i < (n + 1):
                    seeds.append(seed_from_plus_one(zb, i))
                else:
                    seeds.append(seed_drop_k(zb, kd, rng, symmetric_c3=(kd == 3 and i % 3 == 0)))
        for ka, zs in neighbors_small:
            for _ in range(batch_size // max(1, len(neighbors_big) + len(neighbors_small))):
                seeds.append(seed_insert_k(zs, ka, rng))
        while len(seeds) < batch_size:
            seeds.append(random_init(n, rng))
    elif kind == "push_current" and old_z is not None:
        seeds.append(old_z.copy())
        while len(seeds) < batch_size:
            seeds.append(sota_perturb(old_z, n, rng))
    else:
        for _ in range(batch_size):
            seeds.append(random_init(n, rng))
    return np.stack(seeds[:batch_size], axis=0)


def hunt_islands(n, batch_size, hop_batch_size, sym_batch, island_gens, merge_gens, polish_k, cpu_top, f64_shake_batch, target_invs, seed):
    """Run 7 isolated cold-start islands to prevent premature convergence to old_z, then merge & polish."""
    _ensure_imports()
    from hexpack.gpu import alm_polish_cpu_batch, batch_optimize, gpu_alm_batch

    t0 = time.time()
    rng = np.random.default_rng(seed)
    old_s, old_z = _load(n)
    if target_invs is None:
        target_invs = _load_sota(n)
    target_s = (1.0 / target_invs) if target_invs else None

    neighbors_big = [(k, _load(n + k)[1]) for k in (1, 2, 3) if _load(n + k)[1] is not None]
    neighbors_small = [(k, _load(n - k)[1]) for k in (1, 2) if n - k >= 1 and _load(n - k)[1] is not None]

    print(
        f"=== MULTI-ISLAND COLD SOTA HUNT n={n} | cur 1/s={1/old_s if old_s else 0:.6f} "
        f"| target SOTA 1/s={target_invs} ===",
        flush=True,
    )

    # Quick symmetry screening (sym_gens=1) to seed symmetry islands
    sym_by_tag = {}
    if sym_batch > 0:
        ts0 = time.time()
        s_sym, z_sym, tags = deep_sym_search(n, batch_per_spec=sym_batch, sym_gens=1, rng=rng)
        for sv, zv, tg in zip(s_sym, z_sym, tags):
            sym_by_tag.setdefault(tg, []).append(zv)
        if len(s_sym):
            bi = int(np.argmax(s_sym))
            print(
                f"  [Sym screen] {time.time()-ts0:.1f}s ({len(s_sym)} lifted), "
                f"best={1/s_sym[bi]:.6f} via {tags[bi]}",
                flush=True,
            )

    island_names = [
        "cold_random",
        "cold_c3_vortex",
        "cold_mirror_band",
        "cold_2dom_lattice",
        "cold_wall_frame",
        "cold_neighbors",
        "push_current",
    ]

    cur_saved_s = old_s
    merged_s, merged_z = [], []

    for isl_idx, kind in enumerate(island_names):
        ti0 = time.time()
        z0 = _build_island_wave0(kind, n, batch_size, rng, sym_by_tag, neighbors_big, neighbors_small, old_z)
        s0, _, zw0 = batch_optimize(
            z0,
            n,
            adam_schedule=((10.0, 2e-2), (60.0, 8e-3)),
            lbfgs_mus=(150.0, 1.5e3, 1.5e4),
            adam_steps=200,
            lbfgs_steps=200,
            memory_size=12,
            refine_top_k=128,
            refine_mus=(1e5, 1e6),
            use_f64=False,
        )
        es, ez = select_diverse_topologies(s0, zw0, n, k=64, max_per_key=2, max_per_s_bucket=5)
        n_gens = max(6, island_gens // 2) if kind == "push_current" else island_gens

        for g in range(1, n_gens + 1):
            half = hop_batch_size // 2
            zb1 = build_hop_batch(n, es, ez, half, rng, neighbors_big, neighbors_small, bold=False)
            sg1, _, zg1 = batch_optimize(
                zb1,
                n,
                adam_schedule=(),
                lbfgs_mus=(80.0, 800.0, 1e4),
                adam_steps=200,
                lbfgs_steps=200,
                memory_size=12,
                refine_top_k=96,
                refine_mus=(1e5, 1e6),
                use_f64=False,
            )
            zb2 = build_hop_batch(n, es, ez, hop_batch_size - half, rng, neighbors_big, neighbors_small, bold=True)
            sg2, _, zg2 = batch_optimize(
                zb2,
                n,
                adam_schedule=((20.0, 1.2e-2),),
                lbfgs_mus=(150.0, 1.5e3, 1.5e4),
                adam_steps=200,
                lbfgs_steps=200,
                memory_size=12,
                refine_top_k=96,
                refine_mus=(1e5, 1e6),
                use_f64=False,
            )
            es, ez = select_diverse_topologies(
                np.concatenate([es, sg1, sg2]),
                np.vstack([ez, zg1, zg2]),
                n,
                k=64,
                max_per_key=2,
                max_per_s_bucket=5,
            )

        # Float64 GPU ALM polish on this island's top 16 elites
        pol = gpu_alm_batch(ez[: min(16, len(ez))], n, outer_iters=12, inner_steps=160, rho0=1e4)
        bs, bv, bz = pol[0]
        gap_str = f" ({(1/bs - target_invs)/target_invs*100:+.4f}% vs SOTA)" if target_invs else ""
        print(
            f"  [Island {isl_idx+1}/{len(island_names)} {kind:17s}] {time.time()-ti0:.1f}s (tot {time.time()-t0:.0f}s) | "
            f"best 1/s={1/bs:.6f}{gap_str} | top4={[round(1/r[0], 6) for r in pol[:4]]}",
            flush=True,
        )
        merged_s.append(np.array([r[0] for r in pol]))
        merged_z.append(np.stack([np.array(r[2], dtype=np.float64) for r in pol], axis=0))
        if bs > cur_saved_s + 1e-11:
            cpu_pol = alm_polish_cpu_batch([bz], n, iters=16, rho0=5e4, maxiter=1400, max_workers=1)
            cb = cpu_pol[0] if cpu_pol[0][0] >= bs else (bs, bv, bz)
            cur_saved_s, _ = save_if_improved(n, cb[0], cb[1], cb[2], cur_saved_s, target_invs, seed, tag=f"island_{kind}")

    # Cross-island merge + crossover evolution
    print(f"  [Cross-Island Merge] Combining top elites from all {len(island_names)} islands ({merge_gens} gens)...", flush=True)
    elite_s, elite_z = select_diverse_topologies(
        np.concatenate(merged_s), np.vstack(merged_z), n, k=160, max_per_key=2, max_per_s_bucket=6
    )
    for g in range(1, merge_gens + 1):
        tg0 = time.time()
        half = hop_batch_size // 2
        zb1 = build_hop_batch(n, elite_s, elite_z, half, rng, neighbors_big, neighbors_small, bold=False)
        sg1, _, zg1 = batch_optimize(
            zb1,
            n,
            adam_schedule=(),
            lbfgs_mus=(80.0, 800.0, 1e4),
            adam_steps=200,
            lbfgs_steps=220,
            memory_size=12,
            refine_top_k=128,
            refine_mus=(1e5, 1e6),
            use_f64=False,
        )
        zb2 = build_hop_batch(n, elite_s, elite_z, hop_batch_size - half, rng, neighbors_big, neighbors_small, bold=True)
        sg2, _, zg2 = batch_optimize(
            zb2,
            n,
            adam_schedule=((20.0, 1.2e-2),),
            lbfgs_mus=(150.0, 1.5e3, 1.5e4),
            adam_steps=200,
            lbfgs_steps=220,
            memory_size=12,
            refine_top_k=128,
            refine_mus=(1e5, 1e6),
            use_f64=False,
        )
        elite_s, elite_z = select_diverse_topologies(
            np.concatenate([elite_s, sg1, sg2]),
            np.vstack([elite_z, zg1, zg2]),
            n,
            k=160,
            max_per_key=2,
            max_per_s_bucket=6,
        )
        print(
            f"  [merge {g:2d}/{merge_gens}] {time.time()-tg0:.1f}s (tot {time.time()-t0:.0f}s) | "
            f"best 1/s={1/float(elite_s[0]):.6f} | top5={[round(1/float(x), 6) for x in elite_s[:5]]}",
            flush=True,
        )

    # Final heavy float64 ALM + micro-shake cascade + SciPy CPU ALM
    print("  [Final f64 ALM + 512 micro-shake cascade]...", flush=True)
    gpu_pol = gpu_alm_batch(elite_z[: min(polish_k, len(elite_z))], n, outer_iters=14, inner_steps=180, rho0=1e4)
    if f64_shake_batch > 0 and len(gpu_pol) > 0:
        top_elites_f64 = [np.array(r[2], dtype=np.float64) for r in gpu_pol[: min(20, len(gpu_pol))]]
        z_shake = micro_shake_f64_batch(top_elites_f64, n, f64_shake_batch, rng)
        s_sh, _, z_sh = batch_optimize(
            z_shake,
            n,
            adam_schedule=(),
            lbfgs_mus=(2e3, 2e4, 2e5, 2e6),
            adam_steps=100,
            lbfgs_steps=200,
            memory_size=14,
            refine_top_k=min(96, f64_shake_batch),
            refine_mus=(1e7,),
            use_f64=True,
        )
        ord_sh = np.argsort(-s_sh)[: min(40, len(s_sh))]
        gpu_pol2 = gpu_alm_batch(z_sh[ord_sh], n, outer_iters=14, inner_steps=180, rho0=2e4)
        gpu_pol = sorted(gpu_pol + gpu_pol2, key=lambda r: -r[0])

    uniq, seen_b = [], set()
    for r in gpu_pol:
        b = int(round(r[0] / 1e-6))
        if b not in seen_b:
            seen_b.add(b)
            uniq.append(r)
        if len(uniq) >= cpu_top:
            break

    cpu_pol = alm_polish_cpu_batch(
        [r[2] for r in uniq], n, iters=18, rho0=5e4, maxiter=1800, max_workers=min(cpu_top, 8)
    )
    all_fin = sorted(cpu_pol + uniq[:2], key=lambda r: -r[0])
    best_s, best_v, best_z = all_fin[0]
    cur_saved_s, _ = save_if_improved(n, best_s, best_v, best_z, cur_saved_s, target_invs, seed, tag="hunt_islands")

    m = metrics(n, max(best_s, cur_saved_s))
    print(
        f"=== ISLANDS HUNT COMPLETE n={n} in {time.time()-t0:.1f}s | best 1/s={m['hex_side']:.6f} "
        f"(s={max(best_s, cur_saved_s):.8f}, ratio={m['ratio']:.2%}) | SOTA={target_invs} ===",
        flush=True,
    )
    gc.collect()


if __name__ == "__main__":
    import jax
    print("JAX devices:", jax.devices(), flush=True)

    p = argparse.ArgumentParser()
    p.add_argument("n", type=int, help="Target n")
    p.add_argument("--target", type=float, default=None, help="Target SOTA 1/s to beat")
    p.add_argument("--islands", action="store_true", help="Run 7 isolated cold-start islands + merge")
    p.add_argument("--island-gens", type=int, default=14, help="Generations per isolated island")
    p.add_argument("--merge-gens", type=int, default=10, help="Cross-island merge generations")
    p.add_argument("--batch", type=int, default=2048, help="Wave-0 batch size")
    p.add_argument("--hop-batch", type=int, default=1536, help="Per-gen hop batch size")
    p.add_argument("--sym-batch", type=int, default=1536, help="Batch per symmetry spec")
    p.add_argument("--sym-gens", type=int, default=3, help="In-subspace symmetry hop gens")
    p.add_argument("--gens", type=int, default=36, help="Main LNS evolutionary generations")
    p.add_argument("--polish", type=int, default=48, help="Elites for GPU float64 ALM")
    p.add_argument("--cpu-top", type=int, default=8, help="Winners for final SciPy CPU ALM")
    p.add_argument("--f64-shake", type=int, default=256, help="Final float64 GPU micro-shake batch")
    p.add_argument("--no-homotopy", action="store_true")
    p.add_argument("--seed", type=int, default=450001)
    args = p.parse_args()

    if args.islands:
        hunt_islands(
            n=args.n,
            batch_size=args.batch,
            hop_batch_size=args.hop_batch,
            sym_batch=args.sym_batch,
            island_gens=args.island_gens,
            merge_gens=args.merge_gens,
            polish_k=args.polish,
            cpu_top=args.cpu_top,
            f64_shake_batch=args.f64_shake,
            target_invs=args.target,
            seed=args.seed,
        )
    else:
        hunt(
            n=args.n,
            batch_size=args.batch,
            hop_batch_size=args.hop_batch,
            sym_batch=args.sym_batch,
            sym_gens=args.sym_gens,
            gens=args.gens,
            polish_k=args.polish,
            cpu_top=args.cpu_top,
            f64_shake_batch=args.f64_shake,
            target_invs=args.target,
            seed=args.seed,
            use_homotopy=not args.no_homotopy,
        )
