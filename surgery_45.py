"""Targeted surgical optimization on results/45.json guided by active bottleneck stress & empty pockets.

Tests 1,024 surgical edits directly around the active force chain (sq 27, 32, 14, 13, 44, 9, 28, 3, 12)
and blue slack pockets (top row 1, top-left corner, bottom-left corner, right vertex plug),
optimizes in GPU float64 + GPU ALM, and certifies the top 12 distinct winners with SciPy CPU ALM.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.22")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import time
import numpy as np

APO = float(np.sqrt(3) / 2)
_ANG = np.radians(30 + 60 * np.arange(6))
_NORMALS_NP = np.stack([np.cos(_ANG), np.sin(_ANG)], axis=1)
_WALL_ANGLES = np.radians([0.0, 30.0, 60.0])
SOTA_45 = 4.52942


def _clamp(pts, margin=0.96):
    pts = np.array(pts, dtype=float, copy=True)
    lim = APO * margin
    for _ in range(3):
        proj = pts @ _NORMALS_NP.T
        over = np.maximum(proj - lim, 0.0)
        if np.max(over) <= 0.0:
            break
        k = np.argmax(proj, axis=1)
        pts -= over[np.arange(len(pts)), k, None] * _NORMALS_NP[k]
    return pts


def build_surgical_batch(z_base, n, rng):
    from hexpack.hop import find_gaps, square_stress

    s = float(z_base[3 * n])
    st = square_stress(z_base, n, inflate=1.003)
    hot = np.argsort(-st)  # sorted hottest bottleneck first
    gaps = find_gaps(z_base, n, rng, num_samples=5000, top_k=14)

    # Named structural groups from our diagnostic X-ray of results/45.json (4.529842)
    core_idx = [4, 5, 6, 10, 2, 3, 44, 11, 1, 0, 27, 32, 9, 26, 28, 33, 15, 30, 29, 31]
    right_zone = [25, 42, 41, 39, 37, 40, 38, 32, 44, 27, 33]
    left_zone = [17, 24, 19, 14, 13, 16, 23, 18, 22, 12]
    top_zone = [20, 21, 7, 8, 4, 5, 6, 14, 10, 2, 3]
    bot_zone = [43, 36, 35, 34, 15, 30, 29, 31, 12, 9]

    cands = [z_base.copy()]
    tags = ["base"]

    def add(z_new, tag, shrink=0.985):
        pts = _clamp(np.stack([z_new[:n], z_new[n:2 * n]], axis=1))
        z_new[:n] = pts[:, 0]
        z_new[n:2 * n] = pts[:, 1]
        z_new[2 * n:3 * n] = np.mod(z_new[2 * n:3 * n], np.pi / 2.0)
        z_new[3 * n] = s * shrink
        cands.append(z_new)
        tags.append(tag)

    # 1. Systematic 1-square surgical transplants: top 20 bottleneck squares -> top 12 empty pockets
    for bi in range(20):
        sq = int(hot[bi])
        for gi in range(12):
            g = gaps[gi]
            z2 = z_base.copy()
            z2[sq] = g[0] + rng.normal(0.0, 0.03 * s)
            z2[n + sq] = g[1] + rng.normal(0.0, 0.03 * s)
            z2[2 * n + sq] = float(_WALL_ANGLES[(bi + gi) % 3]) + rng.normal(0.0, 0.04)
            # Small relaxation jitter on neighbors of vacated spot
            d2 = (z2[:n] - z_base[sq]) ** 2 + (z2[n:2 * n] - z_base[n + sq]) ** 2
            nb = np.argsort(d2)[1:6]
            z2[nb] += rng.normal(0.0, 0.06 * s, size=len(nb))
            z2[n + nb] += rng.normal(0.0, 0.06 * s, size=len(nb))
            add(z2, f"tx_sq{sq}_g{gi}", shrink=rng.uniform(0.95, 0.985))

    # 2. Central core global tilt sweep (-12 deg to +12 deg) + row-1/bottom slides
    cx_c = float(np.mean(z_base[core_idx]))
    cy_c = float(np.mean(z_base[n + np.array(core_idx)]))
    for deg in np.linspace(-10.0, 12.0, 45):
        rad = np.radians(deg)
        ca, sa = np.cos(rad), np.sin(rad)
        for j in range(2):
            z2 = z_base.copy()
            ci = np.array(core_idx)
            dx = z2[ci] - cx_c
            dy = z2[n + ci] - cy_c
            z2[ci] = cx_c + ca * dx - sa * dy + (rng.normal(0.0, 0.02 * s, size=len(ci)) if j else 0.0)
            z2[n + ci] = cy_c + sa * dx + ca * dy + (rng.normal(0.0, 0.02 * s, size=len(ci)) if j else 0.0)
            z2[2 * n + ci] = z2[2 * n + ci] + rad
            add(z2, f"core_tilt_{deg:+.1f}", shrink=0.965)

    # 3. Right corner surgery (sq 39 plug + 25,42,41 + 37,40,38 + 32,44,27)
    for k in range(140):
        z2 = z_base.copy()
        rz = np.array(right_zone)
        mode = k % 5
        if mode == 0:
            # Flip sq 39 orientation by 30/45/60 deg + kick right corner
            z2[2 * n + 39] += np.radians([15, 30, 45, 60, -30][(k // 5) % 5])
            sub = np.array([39, 41, 37, 32, 44, 27, 33])
            z2[sub] += rng.normal(0.0, 0.14 * s, size=len(sub))
            z2[n + sub] += rng.normal(0.0, 0.14 * s, size=len(sub))
            z2[2 * n + sub] += rng.normal(0.0, 0.18, size=len(sub))
        elif mode == 1:
            # Push 39 into top-right or bottom-right strip and let 32 move right
            z2[32] += 0.25 * s
            z2[27] += 0.15 * s
            g = gaps[int(rng.integers(0, 8))]
            z2[39], z2[n + 39] = g[0], g[1]
            z2[2 * n + 39] = float(rng.choice(_WALL_ANGLES))
        elif mode == 2:
            # Re-pack 4-6 squares in right zone with coherent wall angle
            sub = rng.choice(rz, size=int(rng.integers(4, 8)), replace=False)
            ang = float(rng.choice(_WALL_ANGLES))
            z2[sub] += rng.normal(0.0, 0.20 * s, size=len(sub))
            z2[n + sub] += rng.normal(0.0, 0.20 * s, size=len(sub))
            z2[2 * n + sub] = ang + rng.normal(0.0, 0.12, size=len(sub))
        elif mode == 3:
            # Slide [25,42,41] down-right and shift [4,5,6] right
            for sq in [25, 42, 41]:
                z2[sq] += 0.12 * s
                z2[n + sq] -= 0.18 * s
            for sq in [4, 5, 6]:
                z2[sq] += 0.18 * s
            z2[39], z2[n + 39] = gaps[0][0], gaps[0][1]
        else:
            # Subtle targeted jitter on right + middle belt
            sub = np.array([27, 32, 44, 3, 28, 33, 39, 41, 37])
            z2[sub] += rng.normal(0.0, rng.uniform(0.04, 0.18) * s, size=len(sub))
            z2[n + sub] += rng.normal(0.0, rng.uniform(0.04, 0.18) * s, size=len(sub))
            z2[2 * n + sub] += rng.normal(0.0, rng.uniform(0.05, 0.30), size=len(sub))
        add(z2, f"right_surg_{mode}", shrink=rng.uniform(0.93, 0.985))

    # 4. Left double-strip + top/bottom pocket surgery
    for k in range(180):
        z2 = z_base.copy()
        mode = k % 4
        if mode == 0:
            # Flip sq 16 or sq 12 orientation to align with bottom-left vs top-left strip
            sq = 16 if (k // 4) % 2 == 0 else 12
            z2[2 * n + sq] = float(rng.choice(_WALL_ANGLES)) + rng.normal(0.0, 0.05)
            sub = np.array([14, 13, 16, 12, 23, 18, 19, 24, 11, 9])
            z2[sub] += rng.normal(0.0, 0.14 * s, size=len(sub))
            z2[n + sub] += rng.normal(0.0, 0.14 * s, size=len(sub))
            z2[2 * n + sub] += rng.normal(0.0, 0.12, size=len(sub))
        elif mode == 1:
            # Re-pack top pocket [20, 21, 7, 8, 4, 5, 6, 14, 10, 2, 3]
            sub = rng.choice(top_zone, size=int(rng.integers(4, 9)), replace=False)
            z2[sub] += rng.normal(0.0, 0.18 * s, size=len(sub))
            z2[n + sub] += rng.normal(0.0, 0.18 * s, size=len(sub))
            z2[2 * n + sub] += rng.normal(0.0, 0.25, size=len(sub))
        elif mode == 2:
            # Re-pack bottom pocket [43, 36, 35, 34, 15, 30, 29, 31, 12, 9]
            sub = rng.choice(bot_zone, size=int(rng.integers(4, 9)), replace=False)
            z2[sub] += rng.normal(0.0, 0.18 * s, size=len(sub))
            z2[n + sub] += rng.normal(0.0, 0.18 * s, size=len(sub))
            z2[2 * n + sub] += rng.normal(0.0, 0.25, size=len(sub))
        else:
            # Double transplant: pull 2 hot belt squares -> 2 gaps
            b2 = rng.choice(hot[:14], size=2, replace=False)
            g2 = gaps[rng.choice(len(gaps), size=2, replace=False)]
            for idx_p, sq in enumerate(b2):
                z2[sq] = g2[idx_p, 0] + rng.normal(0.0, 0.05 * s)
                z2[n + sq] = g2[idx_p, 1] + rng.normal(0.0, 0.05 * s)
                z2[2 * n + sq] = float(rng.choice(_WALL_ANGLES)) + rng.normal(0.0, 0.08)
        add(z2, f"left_tb_surg_{mode}", shrink=rng.uniform(0.92, 0.98))

    # 5. Fill to 1,024 with fine-to-medium targeted stress-chain kicks & angle-snaps
    while len(cands) < 1024:
        z2 = z_base.copy()
        r = rng.random()
        if r < 0.35:
            # Fine micro-shake on top 15 red squares
            k_sub = int(rng.integers(2, 10))
            sub = rng.choice(hot[:18], size=k_sub, replace=False)
            sp = rng.uniform(0.01, 0.12) * s
            st_a = rng.uniform(0.01, 0.18)
            z2[sub] += rng.normal(0.0, sp, size=k_sub)
            z2[n + sub] += rng.normal(0.0, sp, size=k_sub)
            z2[2 * n + sub] += rng.normal(0.0, st_a, size=k_sub)
            add(z2, "hot_micro", shrink=rng.uniform(0.985, 1.001))
        elif r < 0.65:
            # Local pocket around a red square (3..8 nearest neighbors)
            anchor = int(hot[int(rng.integers(0, 12))])
            k_sub = int(rng.integers(3, 9))
            d2 = (z2[:n] - z2[anchor]) ** 2 + (z2[n:2 * n] - z2[n + anchor]) ** 2
            sub = np.argsort(d2)[:k_sub]
            z2[sub] += rng.normal(0.0, rng.uniform(0.06, 0.28) * s, size=k_sub)
            z2[n + sub] += rng.normal(0.0, rng.uniform(0.06, 0.28) * s, size=k_sub)
            z2[2 * n + sub] += rng.normal(0.0, rng.uniform(0.08, 0.45), size=k_sub)
            add(z2, f"pocket_sq{anchor}", shrink=rng.uniform(0.93, 0.985))
        else:
            # Wall-angle snap + global tiny jitter
            tm = np.mod(z2[2 * n:3 * n], np.pi / 2.0)
            for ta in _WALL_ANGLES:
                near = np.abs(tm - ta) < np.radians(5.0)
                z2[2 * n:3 * n][near] = ta
            sp = rng.uniform(0.008, 0.05) * s
            z2[:n] += rng.normal(0.0, sp, size=n)
            z2[n:2 * n] += rng.normal(0.0, sp, size=n)
            z2[2 * n:3 * n] += rng.normal(0.0, rng.uniform(0.008, 0.06), size=n)
            add(z2, "snap_jitter", shrink=rng.uniform(0.985, 1.001))

    return np.stack(cands[:1024], axis=0), tags[:1024]


def main():
    import jax
    print("JAX devices:", jax.devices(), flush=True)
    from hexpack.core import metrics
    from hexpack.gpu import alm_polish_cpu_batch, batch_optimize, gpu_alm_batch
    from hexpack.plot import draw

    t0 = time.time()
    d = json.load(open("results/45.json"))
    n = 45
    old_s = float(d["s"])
    z_base = np.array(d["z"], dtype=np.float64)
    z_base[3 * n] = old_s

    rng = np.random.default_rng(454545)
    z0, tags = build_surgical_batch(z_base, n, rng)
    print(
        f"=== SURGICAL SWEEP n=45 ({len(z0)} edits) | cur 1/s={1/old_s:.6f} | SOTA={SOTA_45} ===",
        flush=True,
    )

    # Stage 1: fast GPU L-BFGS (no Adam melt for fine edits, soft mu=100 -> 1e6)
    s1, _, z1 = batch_optimize(
        z0,
        n,
        adam_schedule=(),
        lbfgs_mus=(80.0, 800.0, 8e3, 8e4),
        adam_steps=100,
        lbfgs_steps=220,
        memory_size=14,
        refine_top_k=128,
        refine_mus=(5e5, 5e6),
        use_f64=False,
    )
    ord1 = np.argsort(-s1)
    print(f"  [Stage 1 GPU f32+f64] {time.time()-t0:.1f}s | top 10 surgical hits:", flush=True)
    picked_z, picked_tags, seen = [], [], set()
    for idx in ord1:
        sv = float(s1[idx])
        if not np.isfinite(sv) or sv <= 0.0:
            continue
        bk = int(round(sv / 2e-6))
        if bk not in seen:
            seen.add(bk)
            picked_z.append(z1[idx])
            picked_tags.append(tags[idx])
            if len(picked_z) <= 10:
                print(f"    #{len(picked_z):2d}: 1/s={1/sv:.6f} ({tags[idx]})", flush=True)
        if len(picked_z) >= 64:
            break

    # Stage 2: GPU float64 ALM on top 64 distinct surgical hits
    gpu_pol = gpu_alm_batch(np.stack(picked_z, axis=0), n, outer_iters=16, inner_steps=200, rho0=2e4)
    print(
        f"  [Stage 2 GPU f64 ALM] {time.time()-t0:.1f}s | top 6 1/s={[round(1/r[0], 6) for r in gpu_pol[:6]]}",
        flush=True,
    )

    # Stage 3: Heavy SciPy CPU ALM on top 12 distinct winners
    uniq, seen2 = [], set()
    for r in gpu_pol:
        bk = int(round(r[0] / 1e-6))
        if bk not in seen2:
            seen2.add(bk)
            uniq.append(r)
        if len(uniq) >= 12:
            break

    cpu_pol = alm_polish_cpu_batch(
        [r[2] for r in uniq], n, iters=22, rho0=5e4, maxiter=2400, max_workers=min(len(uniq), 8)
    )
    all_fin = sorted(cpu_pol + uniq[:2], key=lambda r: -r[0])
    print(f"  [Stage 3 SciPy CPU ALM] {time.time()-t0:.1f}s | top 6 1/s={[round(1/r[0], 6) for r in all_fin[:6]]}", flush=True)

    best_s, best_v, best_z = all_fin[0]
    m = metrics(n, max(best_s, old_s))
    gap = (m["hex_side"] - SOTA_45) / SOTA_45 * 100.0
    if best_s > old_s + 1e-11:
        json.dump(
            dict(n=n, s=float(best_s), seed=454545, method="surgical_alm", z=[float(v) for v in best_z]),
            open("results/45.json", "w"),
        )
        draw(np.array(best_z, dtype=np.float64), n, "results/45.png", s=float(best_s))
        flag = " *** NEW WORLD RECORD SOTA!! ***" if m["hex_side"] < SOTA_45 else f" (IMPROVED! {gap:+.4f}% vs SOTA)"
        print(
            f"  >>> SAVED n=45 s={best_s:.8f} 1/s={m['hex_side']:.6f} ratio={m['ratio']:.2%} viol={best_v:.1e}{flag}",
            flush=True,
        )
    else:
        print(
            f"  --- No improvement over {1/old_s:.6f} (best surgical {1/best_s:.6f}, gap {gap:+.4f}% vs SOTA) ---",
            flush=True,
        )


if __name__ == "__main__":
    main()
