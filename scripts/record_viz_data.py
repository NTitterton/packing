"""Record real JAX optimization trajectories for the n=27 visualization video."""
import json, os, time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hexpack.core import APO, NORMALS, penalty, violation, certify, _constraints, random_init
from hexpack.hop import find_gaps, square_stress

N = 27
OUT_DIR = "video_work"
os.makedirs(OUT_DIR, exist_ok=True)

_vg_pen = jax.jit(jax.value_and_grad(lambda z, mu: -z[3 * N] + mu * penalty(z, N)))
_c_fn = jax.jit(lambda z: _constraints(z, N))
_vg_alm = jax.jit(
    jax.value_and_grad(
        lambda z, lam, rho: -z[3 * N] + (0.5 / rho) * jnp.sum(jnp.maximum(0.0, lam + rho * _constraints(z, N)) ** 2)
    )
)


def _subsample(frames, target_len):
    if len(frames) <= target_len:
        return list(frames)
    idx = np.linspace(0, len(frames) - 1, target_len).round().astype(int)
    return [frames[i] for i in idx]


def record_inflation(seed=17):
    """Act 1-2: Real soft Adam inflation -> 1/mu-scaled L-BFGS hardening into a local optimum."""
    rng = np.random.default_rng(seed)
    z = random_init(N, rng)
    z[-1] = 0.025

    frames = []  # (z, mu, phase_code)  phase: 0=adam, 1=lbfgs
    frames.append((z.copy(), 10.0, 0))

    # Manual Adam in float64 so we capture every clean step
    for mu, lr, steps in [(10.0, 0.018, 90), (60.0, 0.008, 70)]:
        m = np.zeros_like(z)
        v = np.zeros_like(z)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, steps + 1):
            _, g = _vg_pen(jnp.asarray(z), jnp.float64(mu))
            g = np.asarray(g, float)
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * (g * g)
            mh = m / (1 - b1 ** t)
            vh = v / (1 - b2 ** t)
            z = z - lr * mh / (np.sqrt(vh) + eps)
            z[-1] = np.clip(z[-1], 0.01, 0.6)
            if t % 2 == 0 or t == steps:
                frames.append((z.copy(), mu, 0))

    # L-BFGS ramp
    for mu, maxit in [(200.0, 250), (1.5e3, 300), (1.5e4, 350), (1.5e5, 400), (1.5e6, 400)]:
        stage_f = []
        def cb(xk):
            stage_f.append(xk.copy())
        def fun(w):
            val, grad = _vg_pen(jnp.asarray(w), jnp.float64(mu))
            return float(val), np.asarray(grad, float)
        r = minimize(fun, z, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=maxit, maxcor=25, ftol=1e-15, gtol=1e-10))
        z = r.x
        for xk in _subsample(stage_f, 18):
            frames.append((xk, mu, 1))
        frames.append((z.copy(), mu, 1))

    sc, vc = certify(z, N)
    print(f"Act 2 inflation finished: s={sc:.6f} (1/s={1/sc:.5f}), v={vc:.2e}, frames={len(frames)}")
    return frames, z


def record_parallel_walkers(n_walkers=9):
    """9 parallel walkers from different seeds for the Act 3 GPU parallelism visual."""
    walkers = []
    for k in range(n_walkers):
        rng = np.random.default_rng(1000 + k)
        z = random_init(N, rng)
        z[-1] = 0.03
        traj = [z.copy()]
        for mu, maxit in [(15.0, 60), (150.0, 80), (1.5e3, 100), (2e4, 120), (2e5, 120)]:
            def fun(w):
                val, grad = _vg_pen(jnp.asarray(w), jnp.float64(mu))
                return float(val), np.asarray(grad, float)
            r = minimize(fun, z, jac=True, method="L-BFGS-B", options=dict(maxiter=maxit, maxcor=20, ftol=1e-15, gtol=1e-10))
            z = r.x
            traj.append(z.copy())
        walkers.append(np.stack(traj, axis=0))
    return np.stack(walkers, axis=0)  # (9, 6, 3n+1)


def record_basin_hop(z_start):
    """Act 3: Find a clear stress-directed teleport + cluster kick that escapes to a better basin."""
    s_start, _ = certify(z_start, N)
    best_gain = -1.0
    best_pack = None
    for trial in range(18):
        rng = np.random.default_rng(500 + trial)
        z2 = z_start.copy()
        st = square_stress(z2, N, inflate=1.015)
        anchor = int(np.argmax(st)) if trial % 2 == 0 else int(rng.choice(N, p=(st + 1e-6) / (st + 1e-6).sum()))
        gaps = find_gaps(z2, N, rng, num_samples=400, top_k=6)
        gap_pt = gaps[trial % len(gaps)]
        # Move anchor to gap + shake 3 neighbors
        src_pt = np.array([z2[anchor], z2[N + anchor]])
        d2 = (z2[:N] - src_pt[0]) ** 2 + (z2[N:2 * N] - src_pt[1]) ** 2
        nbrs = np.argsort(d2)[1:5]
        s0 = float(z2[-1])
        z2[anchor] = gap_pt[0]
        z2[N + anchor] = gap_pt[1]
        z2[2 * N + anchor] = rng.uniform(0, np.pi / 2)
        z2[nbrs] += rng.normal(0, 0.25 * s0, size=len(nbrs))
        z2[N + nbrs] += rng.normal(0, 0.25 * s0, size=len(nbrs))
        z2[2 * N + nbrs] += rng.normal(0, 0.4, size=len(nbrs))
        z2[-1] = s0 * 0.88

        z_kick = z2.copy()
        traj = [z_kick.copy()]
        z = z_kick.copy()
        for mu, maxit in [(30.0, 90), (300.0, 100), (3e3, 120), (3e4, 140), (3e5, 160), (2e6, 160)]:
            sf = []
            def cb(xk): sf.append(xk.copy())
            def fun(w):
                val, grad = _vg_pen(jnp.asarray(w), jnp.float64(mu))
                return float(val), np.asarray(grad, float)
            r = minimize(fun, z, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=300, maxcor=25, ftol=1e-15, gtol=1e-10))
            z = r.x
            traj.extend(_subsample(sf, 14))
            traj.append(z.copy())
        sc, _ = certify(z, N)
        gain = sc - s_start
        if gain > best_gain:
            best_gain = gain
            best_pack = (anchor, src_pt, gap_pt, z_kick, traj, sc)
    anchor, src_pt, gap_pt, z_kick, traj, sc = best_pack
    print(f"Act 3 basin hop: {s_start:.6f} -> {sc:.6f} (1/s: {1/s_start:.5f} -> {1/sc:.5f}), anchor={anchor}, frames={len(traj)}")
    return anchor, src_pt, gap_pt, z_kick, traj


def record_c3_symmetry():
    """Act 4: Exact C3 symmetry-subspace optimization (28 vars -> 82 vars) finding the 3x(3x3) vortex!"""
    k = N // 3  # 9 base squares
    angles = [0.0, 2 * np.pi / 3, 4 * np.pi / 3]
    cs = [np.cos(a) for a in angles]
    ss = [np.sin(a) for a in angles]

    def expand_c3(u):
        bx, by, bt = u[:k], u[k:2 * k], u[2 * k:3 * k]
        xs = [cs[j] * bx - ss[j] * by for j in range(3)]
        ys = [ss[j] * bx + cs[j] * by for j in range(3)]
        ts = [bt + angles[j] for j in range(3)]
        return jnp.concatenate([jnp.concatenate(xs), jnp.concatenate(ys), jnp.concatenate(ts), u[-1:]])

    vg_c3 = jax.jit(jax.value_and_grad(lambda u, mu: -u[-1] + mu * penalty(expand_c3(u), N)))
    exp_jit = jax.jit(expand_c3)

    # Search seeds to get a real C3 trajectory that crystallizes straight into the 3x(3x3) vortex (>0.2835)
    best_sc = 0.0
    best_u0 = None
    for seed in range(120):
        rng = np.random.default_rng(7000 + seed)
        r = np.sqrt(rng.random(k)) * 0.78
        a = rng.random(k) * (2 * np.pi / 3)
        u = np.concatenate([r * np.cos(a), r * np.sin(a), rng.random(k) * (np.pi / 2), [0.03]])
        u0 = u.copy()
        for mu, maxit in [(15.0, 200), (150.0, 250), (1.5e3, 300), (2e4, 350), (2e5, 400)]:
            def fun(w):
                val, grad = vg_c3(jnp.asarray(w), jnp.float64(mu))
                return float(val), np.asarray(grad, float)
            res = minimize(fun, u, jac=True, method="L-BFGS-B", options=dict(maxiter=maxit, maxcor=25, ftol=1e-15, gtol=1e-10))
            u = res.x
        z_end = np.asarray(exp_jit(jnp.asarray(u)), float)
        sc, _ = certify(z_end, N)
        if sc > best_sc:
            best_sc = sc
            best_u0 = u0
        if sc > 0.2835:
            print(f"  Found great C3 vortex seed={seed}: s={sc:.6f} (1/s={1/sc:.5f})")
            break

    # Now replay best_u0 recording every smooth frame!
    u = best_u0.copy()
    frames = [(np.asarray(exp_jit(jnp.asarray(u)), float), 10.0)]
    for mu, maxit in [(15.0, 200), (150.0, 250), (1.5e3, 300), (2e4, 350), (2e5, 400)]:
        sf = []
        def cb(xk): sf.append(xk.copy())
        def fun(w):
            val, grad = vg_c3(jnp.asarray(w), jnp.float64(mu))
            return float(val), np.asarray(grad, float)
        res = minimize(fun, u, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=maxit, maxcor=25, ftol=1e-15, gtol=1e-10))
        u = res.x
        for xk in _subsample(sf, 24):
            frames.append((np.asarray(exp_jit(jnp.asarray(xk)), float), mu))
        frames.append((np.asarray(exp_jit(jnp.asarray(u)), float), mu))

    z_end = np.asarray(exp_jit(jnp.asarray(u)), float)
    sc, _ = certify(z_end, N)
    print(f"Act 4 C3 replay finished: s={sc:.6f} (1/s={1/sc:.5f}), frames={len(frames)}")
    return frames, z_end


def record_alm_polish(z_start):
    """Act 5: Lift C3 vortex to full 82D unconstrained space and glide to exact SOTA via ALM."""
    z = z_start.copy()
    # Slight perturbation of angle/s if already super close, or start right from z_start (1/s ~ 3.524 -> 3.520726)
    s0, _ = certify(z, N)
    if 1.0 / s0 < 3.5212:
        # Take a slightly earlier frame from C3 so the ALM glide is clearly visible
        pass
    m_con = len(_c_fn(jnp.asarray(z)))
    lam = np.zeros(m_con)
    rho = 1e4
    frames_z = [z.copy()]
    frames_lam = [lam.copy()]
    frames_rho = [rho]

    for it in range(18):
        lj, rj = jnp.asarray(lam), jnp.float64(rho)
        sf = []
        def cb(xk): sf.append(xk.copy())
        def fun(w):
            val, grad = _vg_alm(jnp.asarray(w), lj, rj)
            return float(val), np.asarray(grad, float)
        r = minimize(fun, z, jac=True, method="L-BFGS-B", callback=cb, options=dict(maxiter=800, maxcor=35, ftol=1e-16, gtol=1e-12))
        z = r.x
        cv = np.asarray(_c_fn(jnp.asarray(z)), float)
        lam = np.maximum(0.0, lam + rho * cv)
        if np.max(cv) > 1e-9 and it % 3 == 2:
            rho = min(rho * 3.5, 1e8)
        for xk in _subsample(sf, 4):
            frames_z.append(xk)
            frames_lam.append(lam.copy())
            frames_rho.append(rho)
        frames_z.append(z.copy())
        frames_lam.append(lam.copy())
        frames_rho.append(rho)

    # Also append our exact certified results/27.json as final lock-in frame
    d27 = json.load(open("results/27.json"))
    z_exact = np.array(d27["z"], float)
    z_exact[-1] = d27["s"]
    sc, vc = certify(frames_z[-1], N)
    print(f"Act 5 ALM finished: s={sc:.8f} (1/s={1/sc:.6f}), exact={1/d27['s']:.6f}, frames={len(frames_z)}")
    return frames_z, frames_lam, frames_rho, z_exact


if __name__ == "__main__":
    t0 = time.time()
    inf_frames, z_inf = record_inflation(seed=17)
    walkers = record_parallel_walkers(9)
    anchor, src_pt, gap_pt, z_kick, hop_frames = record_basin_hop(z_inf)
    c3_frames, z_c3 = record_c3_symmetry()
    # Start ALM from a frame in c3_frames where mu=1e4 (slightly unpolished ~3.523-3.528) so the glide to 3.520726 shines!
    z_alm_start = z_c3
    for zf, mf in c3_frames:
        if mf >= 1e4:
            sc_t, _ = certify(zf, N)
            if 0.2825 < sc_t < 0.2839:
                z_alm_start = zf
                break
    alm_z, alm_lam, alm_rho, z_exact = record_alm_polish(z_alm_start)

    np.savez_compressed(
        os.path.join(OUT_DIR, "n27_traces.npz"),
        inf_z=np.stack([f[0] for f in inf_frames]),
        inf_mu=np.array([f[1] for f in inf_frames]),
        inf_phase=np.array([f[2] for f in inf_frames]),
        walkers=walkers,
        hop_anchor=np.array(anchor),
        hop_src=src_pt,
        hop_gap=gap_pt,
        hop_z=np.stack(hop_frames),
        c3_z=np.stack([f[0] for f in c3_frames]),
        c3_mu=np.array([f[1] for f in c3_frames]),
        alm_z=np.stack(alm_z),
        alm_lam=np.stack(alm_lam),
        alm_rho=np.array(alm_rho),
        z_exact=z_exact,
    )
    print(f"Saved {OUT_DIR}/n27_traces.npz in {time.time()-t0:.1f}s")
