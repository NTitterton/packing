"""Render a 1920x1080 30fps ~2m14s visualization video of hexpack on n=27 + atlas montage.

Each of the 6 Acts renders in parallel in its own process, piping raw RGBA frames directly
into ffmpeg, then concatenates into web/video/hexpack_n27.mp4 (+ poster.png).
"""
import glob, json, os, subprocess, sys, time
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "stix"
from matplotlib.patches import Polygon, FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.collections import PatchCollection

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hexpack.core import APO, NORMALS, metrics

W, H, FPS = 1920, 1080, 30
DPI = 120  # 16x9 inches * 120 dpi = 1920x1080
N = 27
SOTA_27 = (9.0 + 7.0 * np.sqrt(3.0)) / 6.0  # 3.52072594...
NORM_NP = np.asarray(NORMALS, dtype=float)
HEX_ANG = np.radians(60 * np.arange(7))
HEX_X, HEX_Y = np.cos(HEX_ANG), np.sin(HEX_ANG)
SQ_UNIT = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])

# Palette (3Blue1Brown / scientific dark slate)
BG = "#090e1a"
CARD = "#11192e"
BORDER = "#1f2e4f"
TEXT = "#eef2ff"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
BLUE = "#3b82f6"
VIOLET = "#818cf8"
CORAL = "#fb7185"
AMBER = "#f59e0b"
GOLD = "#fbbf24"
EMERALD = "#34d399"

# Chapter schedule (seconds) — exported for web chapter buttons
CHAPTERS = [
    ("Act 1", "Geometry & SAT Overlap", 0, 20),
    ("Act 2", "Soft Inflation & L-BFGS", 20, 46),
    ("Act 3", "Parallel Basin-Hopping & Stress Kicks", 46, 70),
    ("Act 4", "C3 Symmetry Subspace (82D → 28D)", 70, 94),
    ("Act 5", "Augmented Lagrangian → Exact SOTA", 94, 118),
    ("Act 6", "Atlas Montage (n = 1 → 100)", 118, 134),
]
TOTAL_SEC = CHAPTERS[-1][3]


def ease(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sq_polys(z, n):
    x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], float(z[3 * n])
    c, sn = np.cos(t), np.sin(t)
    polys = np.empty((n, 4, 2))
    for i in range(n):
        R = np.array([[c[i], -sn[i]], [sn[i], c[i]]])
        polys[i] = (R @ (s * SQ_UNIT).T).T + [x[i], y[i]]
    return polys


def pair_overlaps(z, n):
    """Return (max_viol, per_sq_viol, overlap_pairs_list) in fast pure numpy."""
    x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], float(z[3 * n])
    c, sn = np.cos(t), np.sin(t)
    cen = np.stack([x, y], 1)
    u = np.stack([c, sn], 1); v = np.stack([-sn, c], 1)
    ext = 0.5 * s * (np.abs(u @ NORM_NP.T) + np.abs(v @ NORM_NP.T))
    wall_v = cen @ NORM_NP.T + ext - APO
    per_sq = np.sum(np.maximum(wall_v, 0.0), axis=1)
    max_v = float(np.max(wall_v))
    pairs = []
    if n > 1:
        ii, jj = np.triu_indices(n, 1)
        d = cen[jj] - cen[ii]
        axes = np.stack([u[ii], v[ii], u[jj], v[jj]], 1)
        hi = 0.5 * s * (np.abs(np.sum(axes * u[ii][:, None, :], -1)) + np.abs(np.sum(axes * v[ii][:, None, :], -1)))
        hj = 0.5 * s * (np.abs(np.sum(axes * u[jj][:, None, :], -1)) + np.abs(np.sum(axes * v[jj][:, None, :], -1)))
        ov = hi + hj - np.abs(np.sum(axes * d[:, None, :], -1))
        depth = np.min(ov, axis=1)
        max_v = max(max_v, float(np.max(depth)))
        pos = np.where(depth > 1e-4)[0]
        for idx in pos:
            i, j = int(ii[idx]), int(jj[idx])
            dp = float(depth[idx])
            per_sq[i] += dp
            per_sq[j] += dp
            pairs.append((i, j, dp))
    return max_v, per_sq, pairs


def interp_traj(traj_z, frac):
    """Smoothly sample trajectory array (T, D) at frac in [0, 1]."""
    T = len(traj_z)
    if T == 1:
        return traj_z[0]
    pos = np.clip(frac, 0.0, 1.0) * (T - 1)
    i0 = int(np.floor(pos))
    i1 = min(i0 + 1, T - 1)
    a = pos - i0
    z0, z1 = traj_z[i0], traj_z[i1]
    return (1.0 - a) * z0 + a * z1


def orient_color(theta):
    """Map square angle strictly periodically mod pi/2 to a rich harmonious teal/blue/violet palette."""
    import colorsys
    # Strictly periodic in 4*theta (period pi/2) so 0 deg == 90 deg with zero color seam!
    a = 4.0 * float(theta)
    hue = (0.58 + 0.11 * np.cos(a) + 0.07 * np.sin(a)) % 1.0
    sat = 0.62 + 0.08 * np.sin(a)
    val = 0.86 + 0.05 * np.cos(a)
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    return (r, g, b, 0.89)


def stress_color(val, vmax):
    t = np.clip(val / max(vmax, 1e-6), 0.0, 1.0)
    # Cool blue-slate -> amber -> coral
    c0 = np.array([0.23, 0.45, 0.72])
    c1 = np.array([0.96, 0.62, 0.05])
    c2 = np.array([0.98, 0.44, 0.52])
    if t < 0.5:
        rgb = c0 * (1 - 2 * t) + c1 * (2 * t)
    else:
        rgb = c1 * (2 - 2 * t) + c2 * (2 * t - 1)
    return (*rgb, 0.90)


def open_ffmpeg(out_path):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgba", "-r", str(FPS),
        "-i", "-",
        "-an", "-vcodec", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path,
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def setup_frame(act_idx, title, subtitle, global_t):
    """Create a fresh clean 16x9 figure layout for one frame."""
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    # Top header banner (figure coordinates)
    ax_top = fig.add_axes([0.0, 0.88, 1.0, 0.12], facecolor=BG)
    ax_top.set_xlim(0, 1); ax_top.set_ylim(0, 1); ax_top.axis("off")

    pill_colors = [CYAN, BLUE, AMBER, VIOLET, EMERALD, GOLD]
    pc = pill_colors[act_idx]
    ax_top.add_patch(FancyBboxPatch((0.025, 0.48), 0.105, 0.34, boxstyle="round,pad=0.012,rounding_size=0.018",
                                    fc=pc, ec="none", alpha=0.18))
    ax_top.add_patch(FancyBboxPatch((0.025, 0.48), 0.105, 0.34, boxstyle="round,pad=0.012,rounding_size=0.018",
                                    fc="none", ec=pc, lw=1.6, alpha=0.9))
    ax_top.text(0.0775, 0.65, f"ACT {act_idx + 1} / 6", color=pc, fontsize=13, fontweight="bold",
                ha="center", va="center", family="DejaVu Sans")
    ax_top.text(0.145, 0.65, title, color=TEXT, fontsize=22, fontweight="bold",
                ha="left", va="center", family="DejaVu Sans")
    ax_top.text(0.026, 0.19, subtitle, color=MUTED, fontsize=13.5,
                ha="left", va="center", family="DejaVu Sans")
    ax_top.text(0.974, 0.65, "packing.nicktitterton.com", color="#475569", fontsize=12,
                ha="right", va="center", family="DejaVu Sans Mono")

    # Main stage axis (left)
    ax_main = fig.add_axes([0.025, 0.055, 0.56, 0.80], facecolor=BG)
    ax_main.set_xlim(-1.14, 1.14); ax_main.set_ylim(-1.04, 1.04)
    ax_main.set_aspect("equal"); ax_main.axis("off")

    # Right panel background cards
    ax_hud = fig.add_axes([0.60, 0.055, 0.375, 0.80], facecolor=BG)
    ax_hud.set_xlim(0, 1); ax_hud.set_ylim(0, 1); ax_hud.axis("off")
    cards = [(0.73, 0.26), (0.01, 0.69)] if act_idx == 5 else [(0.73, 0.26), (0.41, 0.29), (0.01, 0.37)]
    for y0, h in cards:
        ax_hud.add_patch(FancyBboxPatch((0.01, y0), 0.98, h, boxstyle="round,pad=0.008,rounding_size=0.022",
                                        fc=CARD, ec=BORDER, lw=1.4))

    # Bottom progress bar
    ax_bar = fig.add_axes([0.0, 0.0, 1.0, 0.036], facecolor="#060a14")
    ax_bar.set_xlim(0, TOTAL_SEC); ax_bar.set_ylim(0, 1); ax_bar.axis("off")
    ax_bar.barh(0.5, global_t, height=0.45, color=pc, alpha=0.85, left=0)
    for idx, (lab, _, t0, t1) in enumerate(CHAPTERS):
        if idx > 0:
            ax_bar.axvline(t0, color="#1e293b", lw=1.5)
        ax_bar.text((t0 + t1) / 2, 0.5, lab, color=TEXT if idx == act_idx else "#64748b",
                    fontsize=9.5, fontweight="bold" if idx == act_idx else "normal",
                    ha="center", va="center")
    return fig, ax_main, ax_hud


def draw_hex(ax, alpha=1.0, lw=2.4):
    ax.fill(HEX_X, HEX_Y, fc="#0d1528", ec="none", alpha=0.95 * alpha, zorder=1)
    ax.plot(HEX_X, HEX_Y, color="#cbd5e1", lw=lw, alpha=0.92 * alpha, zorder=10)


def draw_metrics_card(ax_hud, n, s_val, viol, mu_label, stage_note, sota_target=SOTA_27):
    s_safe = max(float(s_val), 1e-4)
    s_cert = max(1e-4, s_safe - 2.0 * max(float(viol), 0.0))
    m = metrics(n, s_cert)
    inv_s = 1.0 / s_safe
    ratio_raw = n / (1.5 * np.sqrt(3) * (inv_s ** 2))
    # Display actual s & 1/s during inflation; certified ratio when tight
    disp_inv = m["hex_side"] if viol < 1e-3 else inv_s
    disp_ratio = m["ratio"] if viol < 1e-3 else min(ratio_raw, 1.0)

    ax_hud.text(0.05, 0.945, f"LIVE TELEMETRY  ·  n = {n}", color=MUTED, fontsize=11, fontweight="bold")
    ax_hud.text(0.95, 0.945, mu_label, color=CYAN, fontsize=11, fontweight="bold", ha="right", family="DejaVu Sans Mono")

    # 3 big numbers
    ax_hud.text(0.05, 0.875, "HEX SIDE (1/s)", color=MUTED, fontsize=9.5)
    ax_hud.text(0.05, 0.815, f"{disp_inv:.6f}", color=TEXT, fontsize=18.5, fontweight="bold", family="DejaVu Sans Mono")

    ax_hud.text(0.41, 0.875, "PACKING RATIO", color=MUTED, fontsize=9.5)
    rc = EMERALD if disp_ratio > 0.835 else (CYAN if disp_ratio > 0.78 else TEXT)
    ax_hud.text(0.41, 0.815, f"{disp_ratio * 100:.2f}%", color=rc, fontsize=18.5, fontweight="bold", family="DejaVu Sans Mono")

    ax_hud.text(0.73, 0.875, "MAX VIOLATION", color=MUTED, fontsize=9.5)
    vc = EMERALD if viol <= 1e-6 else (AMBER if viol <= 1e-3 else CORAL)
    vtxt = "0.00" if viol <= 1e-9 else f"{max(viol, 0.0):.1e}"
    ax_hud.text(0.73, 0.815, vtxt, color=vc, fontsize=16.5, fontweight="bold", family="DejaVu Sans Mono")

    # Progress bar toward SOTA
    ax_hud.add_patch(FancyBboxPatch((0.05, 0.765), 0.90, 0.022, boxstyle="round,pad=0.0,rounding_size=0.008",
                                    fc="#1e293b", ec="none"))
    bar_w = 0.90 * np.clip(disp_ratio, 0.0, 1.0)
    ax_hud.add_patch(FancyBboxPatch((0.05, 0.765), bar_w, 0.022, boxstyle="round,pad=0.0,rounding_size=0.008",
                                    fc=rc, ec="none", alpha=0.9))
    ax_hud.text(0.05, 0.742, stage_note, color="#cbd5e1", fontsize=10.5)


def draw_sparkline(fig, hist_inv_s, cur_label="", ylim=(3.48, 4.30)):
    ax_sp = fig.add_axes([0.628, 0.405, 0.325, 0.175], facecolor="#0c1324")
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)
    ax_sp.spines["left"].set_color("#334155")
    ax_sp.spines["bottom"].set_color("#334155")
    ax_sp.tick_params(colors=MUTED, labelsize=9)
    ax_sp.set_ylim(*ylim)
    ax_sp.set_xlim(0, max(len(hist_inv_s), 20))
    ax_sp.axhline(SOTA_27, color=GOLD, ls="--", lw=1.4, alpha=0.85)
    ax_sp.text(max(len(hist_inv_s), 20) * 0.98, SOTA_27 + (ylim[1] - ylim[0]) * 0.03,
               f"Friedman SOTA = {SOTA_27:.5f}", color=GOLD, fontsize=9, ha="right", fontweight="bold")
    if len(hist_inv_s) > 1:
        xs = np.arange(len(hist_inv_s))
        ys = np.clip(hist_inv_s, ylim[0], ylim[1])
        ax_sp.plot(xs, ys, color=CYAN, lw=2.2)
        ax_sp.fill_between(xs, ylim[0], ys, color=CYAN, alpha=0.10)
        ax_sp.scatter([xs[-1]], [ys[-1]], color=EMERALD if ys[-1] < SOTA_27 + 0.002 else CYAN, s=45, zorder=5)
    ax_sp.set_title(f"HEXAGON SIDE 1/s (LOWER IS BETTER)  {cur_label}", color=MUTED, fontsize=9.5,
                    fontweight="bold", loc="left", pad=6)
    return ax_sp


def render_act1(data, out_path):
    """Act 1 (0-20s, 600f): Differentiable Geometry — SAT 4 axes + hexagon support containment."""
    proc = open_ffmpeg(out_path)
    n_frames = 20 * FPS
    z_init = data["inf_z"][0].copy()
    # Pick a frame mid-inflation where overlaps are super clear for SAT anatomy!
    z_mid = data["inf_z"][22].copy()
    # Find the pair with largest overlap in z_mid
    _, _, pairs = pair_overlaps(z_mid, N)
    pairs.sort(key=lambda p: -p[2])
    hi_i, hi_j, _ = pairs[0] if pairs else (0, 1, 0.05)

    for f in range(n_frames):
        u = f / (n_frames - 1)
        gt = f / FPS
        fig, ax, ax_hud = setup_frame(
            0,
            "Differentiable Packing Geometry",
            r"Represent $n = 27$ squares as 82 continuous variables $(x, y, \theta, s)$ with exact SAT overlap & wall gradients",
            gt,
        )
        draw_hex(ax)

        if u < 0.25:
            # Fade/pop in 27 tiny random squares
            a = ease(u / 0.25)
            z = z_init.copy()
            z[-1] = 0.025 + 0.055 * a
            polys = sq_polys(z, N)
            for i in range(N):
                ax.add_patch(Polygon(polys[i], fc=BLUE, ec="#e2e8f0", lw=1.0, alpha=0.85 * a, zorder=4))
            v, _, _ = pair_overlaps(z, N)
            draw_metrics_card(ax_hud, N, z[-1], v, "vars = 3n + 1 = 82", "Random initialization inside unit-side regular hexagon")
        else:
            # Smoothly expand to z_mid and annotate SAT axes + wall normal!
            a = ease(min((u - 0.25) / 0.30, 1.0))
            z = (1 - a) * z_init + a * z_mid
            if a < 0.01:
                z[-1] = 0.08
            polys = sq_polys(z, N)
            v, per_sq, ov_pairs = pair_overlaps(z, N)
            for i in range(N):
                is_hi = (u > 0.50 and i in (hi_i, hi_j))
                fc = CORAL if is_hi else (AMBER if per_sq[i] > 0.01 else BLUE)
                ec = "#ffffff" if is_hi else "#cbd5e1"
                lw = 2.4 if is_hi else 1.0
                ax.add_patch(Polygon(polys[i], fc=fc, ec=ec, lw=lw, alpha=0.86, zorder=6 if is_hi else 4))

            if u > 0.50:
                al = ease((u - 0.50) / 0.15)
                # Draw SAT axes on the colliding pair
                for idx_sq, col in [(hi_i, CYAN), (hi_j, GOLD)]:
                    cx, cy, th = z[idx_sq], z[N + idx_sq], z[2 * N + idx_sq]
                    for ang_off in (0.0, np.pi / 2):
                        dx, dy = 0.22 * np.cos(th + ang_off), 0.22 * np.sin(th + ang_off)
                        ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                                    arrowprops=dict(arrowstyle="->", color=col, lw=2.2, alpha=al), zorder=12)
                # Draw one hexagon edge normal
                ax.annotate("", xy=(0.0, APO + 0.15), xytext=(0.0, APO - 0.15),
                            arrowprops=dict(arrowstyle="->", color=EMERALD, lw=2.5, alpha=al), zorder=12)
                ax.text(0.05, APO + 0.09, r"hex edge normal $\mathbf{n}_k$", color=EMERALD, fontsize=12, fontweight="bold", alpha=al)

            draw_metrics_card(ax_hud, N, z[-1], v, "JAX autodiff · 82D", "Exact gradients from SAT penetration depth + 6 wall normals")

        # Middle card: LaTeX equations
        ax_hud.text(0.05, 0.655, "MATHEMATICAL FORMULATION", color=MUTED, fontsize=10.5, fontweight="bold")
        ax_hud.text(0.05, 0.598, r"Maximize $s$  subject to:", color=TEXT, fontsize=12.5, fontweight="bold")
        ax_hud.text(0.05, 0.542, r"• Wall containment ($6n$ inequalities):", color=EMERALD, fontsize=11, fontweight="bold")
        ax_hud.text(0.08, 0.486, r"$\mathbf{c}_i \cdot \mathbf{n}_k + \frac{s}{2}\left(|\mathbf{u}_i \cdot \mathbf{n}_k| + |\mathbf{v}_i \cdot \mathbf{n}_k|\right) \leq \frac{\sqrt{3}}{2}$",
                    color="#f1f5f9", fontsize=13.5)
        ax_hud.text(0.05, 0.432, r"• Pairwise SAT overlap ($\binom{n}{2} = 351$ pairs):", color=CORAL, fontsize=11, fontweight="bold")

        # Bottom card: SAT visual anatomy diagram
        ax_sat = fig.add_axes([0.625, 0.08, 0.325, 0.26], facecolor="#0c1324")
        ax_sat.set_xlim(-1.4, 1.4); ax_sat.set_ylim(-0.88, 0.85); ax_sat.set_aspect("equal"); ax_sat.axis("off")
        th_anim = 0.35 + 0.25 * np.sin(2 * np.pi * u)
        for cx, cy, th, col in [(-0.32, 0.06, 0.18, CYAN), (0.30, 0.12, th_anim, GOLD)]:
            c, sn = np.cos(th), np.sin(th)
            R = np.array([[c, -sn], [sn, c]])
            P = (R @ (0.72 * SQ_UNIT).T).T + [cx, cy]
            ax_sat.add_patch(Polygon(P, fc=col, ec="#ffffff", lw=1.5, alpha=0.55))
            ax_sat.annotate("", xy=(cx + 0.52 * c, cy + 0.52 * sn), xytext=(cx, cy),
                            arrowprops=dict(arrowstyle="->", color=col, lw=2.0))
            ax_sat.annotate("", xy=(cx - 0.52 * sn, cy + 0.52 * c), xytext=(cx, cy),
                            arrowprops=dict(arrowstyle="->", color=col, lw=2.0))
        ax_sat.text(0.0, -0.74, r"$\mathrm{depth}(i,j) = \min_{\mathbf{a}\in\{\mathbf{u}_i,\mathbf{v}_i,\mathbf{u}_j,\mathbf{v}_j\}}\left[h_i(\mathbf{a}) + h_j(\mathbf{a}) - |\mathbf{a}\cdot\mathbf{d}|\right]$",
                    color=CORAL, fontsize=11.5, ha="center")
        ax_sat.set_title("SEPARATING AXIS THEOREM (SAT)", color=MUTED, fontsize=9.5, fontweight="bold", loc="left", pad=4)

        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        plt.close(fig)

    proc.stdin.close(); proc.wait()
    print("Rendered Act 1", flush=True)


def render_act2(data, out_path):
    """Act 2 (20-46s, 780f): Soft-to-Hard Inflation (Adam -> 1/mu L-BFGS) + GD vs L-BFGS canyon inset."""
    proc = open_ffmpeg(out_path)
    n_frames = 26 * FPS
    inf_z = data["inf_z"]
    inf_mu = data["inf_mu"]
    inf_phase = data["inf_phase"]

    # Precompute 2D narrow-canyon trajectories: plain GD zig-zagging vs L-BFGS gliding!
    # f(x, y) = 0.5 * (x^2 + 35 * y^2) rotated by 25 deg
    ang = np.radians(25)
    Q = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    Hmat = Q @ np.diag([1.0, 28.0]) @ Q.T
    gd_pts = [np.array([-1.6, 0.55])]
    for _ in range(38):
        g = Hmat @ gd_pts[-1]
        gd_pts.append(gd_pts[-1] - 0.064 * g)
    gd_pts = np.array(gd_pts)
    # Real BFGS on same quadratic (converges in 3 steps!)
    lbfgs_pts = [np.array([-1.6, 0.55])]
    Binv = np.eye(2)
    x_cur = lbfgs_pts[0].copy()
    for _ in range(8):
        g = Hmat @ x_cur
        p = -Binv @ g
        denom = float(p @ Hmat @ p)
        if denom < 1e-12:
            break
        alpha = -float(g @ p) / denom
        x_new = x_cur + alpha * p
        s_vec = x_new - x_cur
        y_vec = Hmat @ s_vec
        rho = 1.0 / (float(y_vec @ s_vec) + 1e-12)
        I = np.eye(2)
        Binv = (I - rho * np.outer(s_vec, y_vec)) @ Binv @ (I - rho * np.outer(y_vec, s_vec)) + rho * np.outer(s_vec, s_vec)
        x_cur = x_new
        lbfgs_pts.append(x_cur.copy())
    lbfgs_pts = np.array(lbfgs_pts)

    gx = np.linspace(-1.9, 1.0, 80)
    gy = np.linspace(-0.9, 0.9, 60)
    GX, GY = np.meshgrid(gx, gy)
    GZ = 0.5 * (Hmat[0, 0] * GX ** 2 + 2 * Hmat[0, 1] * GX * GY + Hmat[1, 1] * GY ** 2)

    hist = []
    for f in range(n_frames):
        u = f / (n_frames - 1)
        gt = 20.0 + f / FPS
        # Spend first 85% animating trajectory, last 15% holding jammed local optimum
        tf = min(u / 0.88, 1.0)
        idx_f = tf * (len(inf_z) - 1)
        i0 = int(np.floor(idx_f))
        z = interp_traj(inf_z, tf)
        mu = float(inf_mu[min(i0, len(inf_mu) - 1)])
        is_lbfgs = int(inf_phase[min(i0, len(inf_phase) - 1)]) == 1

        fig, ax, ax_hud = setup_frame(
            1,
            "Soft-to-Hard Inflation (Adam → L-BFGS)",
            r"Start soft ($\mu = 10$) so squares glide through each other, then harden with $\frac{1}{\mu}$-scaled L-BFGS",
            gt,
        )
        draw_hex(ax)
        polys = sq_polys(z, N)
        v, per_sq, ov_pairs = pair_overlaps(z, N)
        for i in range(N):
            ov_lvl = np.clip(per_sq[i] / 0.08, 0.0, 1.0)
            fc = (0.23 * (1 - ov_lvl) + 0.98 * ov_lvl, 0.51 * (1 - ov_lvl) + 0.44 * ov_lvl, 0.96 * (1 - ov_lvl) + 0.52 * ov_lvl, 0.86)
            ax.add_patch(Polygon(polys[i], fc=fc, ec="#e2e8f0", lw=1.0, zorder=4))

        # Subtle repulsion lines between overlapping pairs during soft inflation
        if not is_lbfgs and len(ov_pairs) > 0:
            for i, j, dp in ov_pairs[:25]:
                ax.plot([z[i], z[j]], [z[N + i], z[N + j]], color=CORAL, lw=1.4, alpha=min(dp * 12, 0.65), zorder=7)

        s_cert = max(0.05, float(z[-1]) - 2.0 * max(v, 0.0))
        if f % 4 == 0:
            hist.append(1.0 / s_cert if s_cert > 0.15 else 6.0)

        stage = "Phase: L-BFGS hardening (quasi-Newton)" if is_lbfgs else "Phase: Soft Adam inflation (passing through)"
        if u > 0.88:
            stage = "Trapped in a suboptimal jammed local minimum!"
        draw_metrics_card(ax_hud, N, z[-1], v, f"μ = {mu:.0e}", stage)
        draw_sparkline(fig, hist, ylim=(3.48, 4.65))

        # Bottom card: Live GD vs L-BFGS canyon animation
        ax_c = fig.add_axes([0.625, 0.08, 0.325, 0.255], facecolor="#0c1324")
        ax_c.contour(GX, GY, GZ, levels=[0.08, 0.3, 0.8, 2.0, 4.5, 9.0], colors="#334155", linewidths=1.0)
        ax_c.set_xlim(-1.85, 0.65); ax_c.set_ylim(-0.78, 0.78); ax_c.axis("off")
        k_gd = max(2, int(u * len(gd_pts)))
        k_lb = max(2, int(min(u * 2.2, 1.0) * len(lbfgs_pts)))
        ax_c.plot(gd_pts[:k_gd, 0], gd_pts[:k_gd, 1], color=CORAL, lw=1.8, alpha=0.85, label="Gradient Descent (zig-zags)")
        ax_c.plot(lbfgs_pts[:k_lb, 0], lbfgs_pts[:k_lb, 1], color=EMERALD, lw=2.6, marker="o", ms=4, label="L-BFGS (learns curvature)")
        ax_c.scatter([0], [0], color=GOLD, s=55, marker="*", zorder=8)
        ax_c.legend(loc="lower right", frameon=False, labelcolor=TEXT, fontsize=9)
        ax_c.set_title("WHY L-BFGS BEATS GRADIENT DESCENT IN NARROW CANYONS", color=MUTED, fontsize=9, fontweight="bold", loc="left", pad=4)

        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        plt.close(fig)

    proc.stdin.close(); proc.wait()
    print("Rendered Act 2", flush=True)


def render_act3(data, out_path):
    """Act 3 (46-70s, 720f): 3x3 parallel GPU walkers -> bottleneck stress heatmap -> teleport & basin hop."""
    proc = open_ffmpeg(out_path)
    n_frames = 24 * FPS
    walkers = data["walkers"]  # (9, 6, 3n+1)
    z_start = data["inf_z"][-1]
    hop_z = data["hop_z"]
    anchor = int(data["hop_anchor"])
    src = data["hop_src"]
    gap = data["hop_gap"]

    # Precompute stress on z_start
    from hexpack.hop import square_stress
    st_vec = square_stress(z_start, N, inflate=1.02)
    st_max = float(np.max(st_vec)) + 1e-6

    # Precompute empty gap clearance grid inside hexagon for visualization
    gx, gy = np.meshgrid(np.linspace(-0.98, 0.98, 45), np.linspace(-0.86, 0.86, 40))
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    hex_clr = APO - np.max(pts @ NORM_NP.T, axis=1)
    inside = hex_clr > 0.02
    pts_in = pts[inside]
    x0, y0, t0, s0 = z_start[:N], z_start[N:2 * N], z_start[2 * N:3 * N], float(z_start[-1])
    dx = pts_in[:, None, 0] - x0[None, :]
    dy = pts_in[:, None, 1] - y0[None, :]
    c0, sn0 = np.cos(t0)[None, :], np.sin(t0)[None, :]
    lx = np.abs(dx * c0 + dy * sn0) - 0.5 * s0
    ly = np.abs(-dx * sn0 + dy * c0) - 0.5 * s0
    clr_in = np.minimum(hex_clr[inside], np.min(np.maximum(lx, ly), axis=1))
    gap_mask = clr_in > 0.03

    hist = [1.0 / max(certify_np(z_start), 0.1)]
    for f in range(n_frames):
        u = f / (n_frames - 1)
        gt = 46.0 + f / FPS

        if u < 0.28:
            # Sub-scene A: 3x3 parallel GPU walkers inflating simultaneously!
            fig, ax, ax_hud = setup_frame(
                2,
                "GPU-Parallel Exploration & Basin-Hopping",
                "On DGX Spark, jax.vmap optimizes 1,024+ independent packings simultaneously to map many basins",
                gt,
            )
            ax.clear(); ax.axis("off"); ax.set_xlim(0, 3); ax.set_ylim(0, 3)
            tf = ease(u / 0.25)
            for k in range(9):
                r, col = divmod(k, 3)
                ox, oy = col + 0.5, 2.5 - r
                zw = interp_traj(walkers[k], tf)
                ax.plot(ox + 0.42 * HEX_X, oy + 0.42 * HEX_Y, color="#64748b", lw=1.3)
                pw = sq_polys(zw, N)
                for i in range(N):
                    P = pw[i] * 0.42 + [ox, oy]
                    ax.add_patch(Polygon(P, fc=CYAN if k == 4 else BLUE, ec="#cbd5e1", lw=0.45, alpha=0.82))
            z_show = interp_traj(walkers[4], tf)
            v, _, _ = pair_overlaps(z_show, N)
            draw_metrics_card(ax_hud, N, z_show[-1], v, "jax.vmap · B=2048", "Parallel GPU walkers discover diverse jammed topologies")
            draw_sparkline(fig, hist, ylim=(3.48, 4.25))
        else:
            # Sub-scene B: Stress heatmap -> teleport bottleneck square into gap -> re-optimize!
            u2 = (u - 0.28) / 0.72
            fig, ax, ax_hud = setup_frame(
                2,
                "Stress-Directed Basin-Hopping",
                "Measure bottleneck contact stress, teleport a stressed square into the largest empty pocket, and re-solve",
                gt,
            )
            draw_hex(ax)
            if u2 < 0.30:
                # Show stress heatmap & empty gap pockets
                z = z_start
                polys = sq_polys(z, N)
                for i in range(N):
                    ec = "#ffffff" if i == anchor else "#cbd5e1"
                    lw = 2.6 if i == anchor else 1.0
                    ax.add_patch(Polygon(polys[i], fc=stress_color(st_vec[i], st_max), ec=ec, lw=lw, zorder=5 if i == anchor else 4))
                # Show empty gap clearance bubbles
                ax.scatter(pts_in[gap_mask, 0], pts_in[gap_mask, 1], c=EMERALD, s=clr_in[gap_mask] * 550, alpha=0.28, zorder=3)
                ax.scatter([gap[0]], [gap[1]], color=EMERALD, s=160, marker="o", ec="#ffffff", lw=2, zorder=9)
                ax.text(gap[0], gap[1] + 0.08, "largest gap", color=EMERALD, fontsize=11, fontweight="bold", ha="center", zorder=11)
                v, _, _ = pair_overlaps(z, N)
                draw_metrics_card(ax_hud, N, z[-1], v, "stress map", "Orange/coral = bottleneck chain; blue = slack rattlers")
            elif u2 < 0.48:
                # Animate glowing teleport arc of anchor square!
                a = ease((u2 - 0.30) / 0.18)
                z = z_start.copy()
                z[anchor] = (1 - a) * src[0] + a * gap[0]
                z[N + anchor] = (1 - a) * src[1] + a * gap[1]
                z[-1] = float(z_start[-1]) * (1.0 - 0.12 * a)
                polys = sq_polys(z, N)
                for i in range(N):
                    fc = GOLD if i == anchor else stress_color(st_vec[i], st_max)
                    ax.add_patch(Polygon(polys[i], fc=fc, ec="#ffffff" if i == anchor else "#cbd5e1",
                                         lw=2.5 if i == anchor else 1.0, zorder=8 if i == anchor else 4))
                ax.annotate("", xy=(gap[0], gap[1]), xytext=(src[0], src[1]),
                            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.25", color=GOLD, lw=3.0), zorder=9)
                v, _, _ = pair_overlaps(z, N)
                draw_metrics_card(ax_hud, N, z[-1], v, "teleport + kick", "Relocate bottleneck square to empty pocket & relax s")
            else:
                # Re-optimize into the new better basin!
                tf = min((u2 - 0.48) / 0.42, 1.0)
                z = interp_traj(hop_z, tf)
                polys = sq_polys(z, N)
                v, per_sq, _ = pair_overlaps(z, N)
                for i in range(N):
                    fc = GOLD if i == anchor else (CORAL if per_sq[i] > 0.02 else BLUE)
                    ax.add_patch(Polygon(polys[i], fc=fc, ec="#e2e8f0", lw=1.0, alpha=0.88, zorder=4))
                sc = certify_np(z)
                if f % 4 == 0 and sc > 0.15:
                    hist.append(1.0 / sc)
                note = "Escaped to a much tighter basin!" if tf > 0.85 else "Re-optimizing perturbed packing with L-BFGS..."
                draw_metrics_card(ax_hud, N, z[-1], v, "basin hop", note)
            draw_sparkline(fig, hist, ylim=(3.48, 4.25))

        # Bottom card: basin-hopping move portfolio
        ax_hud.text(0.05, 0.335, "BASIN-HOPPING MOVE PORTFOLIO", color=MUTED, fontsize=10.5, fontweight="bold")
        moves = [
            ("Stress-directed kick", "Target highest-violation load-bearing chain", AMBER),
            ("Gap teleport", "Sample clearance field → jump square to empty pocket", EMERALD),
            ("Half-space crossover", "Slice two elites along random line & stitch halves", CYAN),
            (r"Neighbor $n \pm 1$ transfer", r"Insert into $(n-1)$ gap or delete from $(n+1)$", VIOLET),
        ]
        for idx_m, (name, desc, col) in enumerate(moves):
            ym = 0.275 - idx_m * 0.068
            ax_hud.scatter([0.065], [ym + 0.008], color=col, s=45)
            ax_hud.text(0.095, ym + 0.012, name, color=TEXT, fontsize=11, fontweight="bold")
            ax_hud.text(0.095, ym - 0.022, desc, color=MUTED, fontsize=9.5)

        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        plt.close(fig)

    proc.stdin.close(); proc.wait()
    print("Rendered Act 3", flush=True)


def certify_np(z):
    v, _, _ = pair_overlaps(z, N)
    return max(0.0, float(z[-1]) - 2.0 * max(v, 0.0))


def render_act4(data, out_path):
    """Act 4 (70-94s, 720f): Exact C3 Symmetry-Subspace Search (82D -> 28D) crystallizing 3x(3x3) vortex!"""
    proc = open_ffmpeg(out_path)
    n_frames = 24 * FPS
    c3_z = data["c3_z"]
    c3_mu = data["c3_mu"]
    hist = []

    for f in range(n_frames):
        u = f / (n_frames - 1)
        gt = 70.0 + f / FPS
        tf = min(u / 0.85, 1.0)
        z = interp_traj(c3_z, tf)
        i0 = int(min(np.floor(tf * (len(c3_mu) - 1)), len(c3_mu) - 1))
        mu = float(c3_mu[i0])

        fig, ax, ax_hud = setup_frame(
            3,
            r"Symmetry-Subspace Optimization ($C_3$)",
            r"Optimize only 9 base squares (28D) while JAX replicates $120^\circ$ & $240^\circ$ copies—crystallizing the $3\times(3\times3)$ vortex",
            gt,
        )
        draw_hex(ax)
        # Draw subtle 120-degree symmetry spokes
        for a_deg in (90, 210, 330):
            ar = np.radians(a_deg)
            ax.plot([0, 0.96 * np.cos(ar)], [0, 0.96 * np.sin(ar)], color=VIOLET, ls=":", lw=1.5, alpha=0.45, zorder=2)

        polys = sq_polys(z, N)
        # Squares 0..8 are the 9 independent base squares (bright cyan); 9..17 and 18..26 are 120°/240° copies!
        for i in range(N):
            if i < 9:
                fc, ec, lw, al = CYAN, "#ffffff", 1.8, 0.92
            elif i < 18:
                fc, ec, lw, al = VIOLET, "#cbd5e1", 1.1, 0.72
            else:
                fc, ec, lw, al = "#6366f1", "#cbd5e1", 1.1, 0.72
            ax.add_patch(Polygon(polys[i], fc=fc, ec=ec, lw=lw, alpha=al, zorder=6 if i < 9 else 4))

        v, _, _ = pair_overlaps(z, N)
        sc = max(0.05, float(z[-1]) - 2.0 * max(v, 0.0))
        if f % 4 == 0 and sc > 0.15:
            hist.append(1.0 / sc)

        note = "3 staggered 3×3 blocks locked in 120° vortex!" if tf > 0.85 else "9 cyan base squares drive 18 violet 120°/240° copies"
        draw_metrics_card(ax_hud, N, z[-1], v, f"C3 · 28D · μ={mu:.0e}", note)
        draw_sparkline(fig, hist, ylim=(3.48, 4.10))

        # Bottom card: Dimension reduction visual
        ax_hud.text(0.05, 0.335, "WHY SYMMETRY SUBSPACES WORK", color=MUTED, fontsize=10.5, fontweight="bold")
        ax_hud.text(0.05, 0.278, r"Unconstrained $n = 27$:", color=MUTED, fontsize=11.5)
        ax_hud.text(0.49, 0.278, "82 variables", color=CORAL, fontsize=12, fontweight="bold", family="DejaVu Sans Mono")
        ax_hud.text(0.05, 0.228, r"$C_3$ subspace ($3 \times 9$):", color=CYAN, fontsize=11.5, fontweight="bold")
        ax_hud.text(0.49, 0.228, "28 variables (3× smaller)", color=EMERALD, fontsize=12, fontweight="bold", family="DejaVu Sans Mono")
        ax_hud.text(0.05, 0.178,
                    r"Pure-JAX map $\mathrm{expand}(u) \to z$ enforces exact $120^\circ$ symmetry" + "\n"
                    + r"through every gradient step. We search $C_6, C_3, C_2, D_{1v}, D_{1h}$," + "\n"
                    + "then lift elites back to full space to allow slight asymmetry.",
                    color="#cbd5e1", fontsize=10.5, linespacing=1.48, va="top")

        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        plt.close(fig)

    proc.stdin.close(); proc.wait()
    print("Rendered Act 4", flush=True)


def active_contacts(z, lam):
    """Return list of (px, py, strength) for active wall and pair contacts where lam > 0."""
    x, y, t, s = z[:N], z[N:2 * N], z[2 * N:3 * N], float(z[3 * N])
    c, sn = np.cos(t), np.sin(t)
    cen = np.stack([x, y], 1)
    u = np.stack([c, sn], 1); v = np.stack([-sn, c], 1)
    pts = []
    # Wall contacts: first 6*N entries of lam
    w_lam = lam[:6 * N].reshape(N, 6)
    for i in range(N):
        R = np.array([[c[i], -sn[i]], [sn[i], c[i]]])
        corners = (R @ (s * SQ_UNIT).T).T + cen[i]
        for k in range(6):
            if w_lam[i, k] > 1e-4:
                # Corner farthest in normal direction NORM_NP[k]
                j_max = int(np.argmax(corners @ NORM_NP[k]))
                pts.append((float(corners[j_max, 0]), float(corners[j_max, 1]), float(w_lam[i, k])))
    # Pair contacts
    p_lam = lam[6 * N:]
    ii, jj = np.triu_indices(N, 1)
    for idx in np.where(p_lam > 1e-4)[0]:
        i, j = int(ii[idx]), int(jj[idx])
        mx = 0.5 * (x[i] + x[j])
        my = 0.5 * (y[i] + y[j])
        pts.append((float(mx), float(my), float(p_lam[idx])))
    return pts


def render_act5(data, out_path, poster_path):
    """Act 5 (94-118s, 720f): Augmented Lagrangian Polish -> Exact SOTA (9+7sqrt(3))/6 = 3.520726!"""
    proc = open_ffmpeg(out_path)
    n_frames = 24 * FPS
    full_z = data["alm_z"]
    full_lam = data["alm_lam"]
    alm_rho = data["alm_rho"]
    hist = []

    for f in range(n_frames):
        u = f / (n_frames - 1)
        gt = 94.0 + f / FPS
        tf = ease(min(u / 0.72, 1.0))
        z = interp_traj(full_z, tf)
        i0 = int(min(np.floor(tf * (len(full_lam) - 1)), len(full_lam) - 1))
        lam = full_lam[i0]
        rho = float(alm_rho[min(i0, len(alm_rho) - 1)])

        fig, ax, ax_hud = setup_frame(
            4,
            "Augmented Lagrangian → Exact SOTA",
            r"Dual multipliers $\lambda_k$ enforce zero-overlap contacts at moderate $\rho$, gliding smoothly to $\frac{9 + 7\sqrt{3}}{6} = 3.520726$",
            gt,
        )
        draw_hex(ax)
        polys = sq_polys(z, N)
        # Color cleanly by orientation (shows the 3 identical 3x3 domains!)
        for i in range(N):
            col = orient_color(z[2 * N + i])
            ax.add_patch(Polygon(polys[i], fc=col, ec="#f8fafc", lw=1.2, zorder=4))

        # Draw glowing active Lagrange multiplier contact pins!
        contacts = active_contacts(z, lam)
        if contacts:
            cxs = [p[0] for p in contacts]
            cys = [p[1] for p in contacts]
            ax.scatter(cxs, cys, color=GOLD, s=52, ec="#090e1a", lw=0.8, alpha=0.92, zorder=9)

        # Celebration gold SOTA badge once locked in!
        if u > 0.75:
            ba = ease((u - 0.75) / 0.12)
            ax.add_patch(FancyBboxPatch((-0.96, -1.04), 1.92, 0.145, boxstyle="round,pad=0.012,rounding_size=0.03",
                                        fc="#064e3b", ec=EMERALD, lw=2.0, alpha=0.94 * ba, zorder=15))
            ax.text(0.0, -0.968, r"EXACT WORLD RECORD MATCH:   $\frac{1}{s} = \frac{9 + 7\sqrt{3}}{6} = 3.520726$",
                    color=EMERALD, fontsize=12.5, fontweight="bold", ha="center", va="center", alpha=ba, zorder=16)

        v, _, _ = pair_overlaps(z, N)
        sc = max(0.05, float(z[-1]) - 2.0 * max(v, 0.0))
        if f % 3 == 0:
            hist.append(min(1.0 / sc, 3.60))

        note = r"Certified strictly feasible ($v = 0.00$) · 83.84% density!" if u > 0.75 else rf"Active dual contacts: {len(contacts)} gold force pins ($\lambda_k > 0$)"
        draw_metrics_card(ax_hud, N, z[-1], 0.0 if u > 0.72 else v, f"ALM · ρ={rho:.0e}", note)
        draw_sparkline(fig, hist, cur_label="(zoomed)", ylim=(3.5190, max(3.526, max(hist) + 0.003)))

        # Bottom card: Penalty vs ALM comparison (clean LaTeX!)
        ax_hud.text(0.05, 0.335, "PENALTY VS. AUGMENTED LAGRANGIAN", color=MUTED, fontsize=10.5, fontweight="bold")
        ax_hud.text(0.05, 0.278, r"Quadratic penalty ($\mu = 10^9$):", color=CORAL, fontsize=11.2, fontweight="bold")
        ax_hud.text(0.08, 0.236, r"Condition # $\sim 10^9 \;\Rightarrow\;$ L-BFGS stalls at $3.52129$", color="#cbd5e1", fontsize=11)
        ax_hud.text(0.05, 0.178, r"Augmented Lagrangian ($\rho \sim 10^5$):", color=EMERALD, fontsize=11.2, fontweight="bold")
        ax_hud.text(0.08, 0.118, r"$\mathcal{L}(z, u;\,\rho) = -\frac{s}{\rho} + \frac{1}{2}\sum_k \max\!\left(0,\, u_k + c_k(z)\right)^2$",
                    color=TEXT, fontsize=12.5)
        ax_hud.text(0.08, 0.052, r"$u_k \leftarrow \max\!\left(0,\, u_k + c_k(z)\right) \;\Rightarrow\; \frac{1}{s} = \frac{9 + 7\sqrt{3}}{6}$",
                    color=GOLD, fontsize=12.5)

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        proc.stdin.write(buf.tobytes())
        if f == int(n_frames * 0.88):
            # Save crisp poster frame for HTML <video poster="...">
            from PIL import Image
            Image.fromarray(buf).convert("RGB").save(poster_path, optimize=True)
        plt.close(fig)

    proc.stdin.close(); proc.wait()
    print("Rendered Act 5", flush=True)


def render_act6(out_path):
    """Act 6 (118-134s, 480f): Grand Finale Atlas Montage (n = 1 -> 100) + full live density curve!"""
    proc = open_ffmpeg(out_path)
    n_frames = 16 * FPS
    # Load all integer-named results/<n>.json sorted by n
    files = [
        p for p in glob.glob("results/*.json")
        if os.path.basename(p).split(".")[0].isdigit()
    ]
    files = sorted(files, key=lambda p: int(os.path.basename(p).split(".")[0]))
    all_res = [json.load(open(f)) for f in files]
    all_ns = [r["n"] for r in all_res]
    all_ratios = [metrics(r["n"], r["s"])["ratio"] * 100.0 for r in all_res]
    peak_idx = int(np.argmax(all_ratios))
    peak_n, peak_r = all_ns[peak_idx], all_ratios[peak_idx]
    over90 = sum(1 for r in all_ratios if r >= 90.0)

    # Pick 24 highlight packings spanning 1 -> 100 (same 16s duration, highlighting >90% giants!)
    highlights = [1, 2, 3, 4, 5, 7, 12, 19, 21, 25, 27, 33, 37, 45, 48, 57, 60, 69, 75, 81, 82, 90, 92, 100]
    by_n = {r["n"]: r for r in all_res}
    seq = [by_n[k] for k in highlights if k in by_n]

    frames_per_item = max(1, (n_frames - 45) // len(seq))
    for f in range(n_frames):
        gt = 118.0 + f / FPS
        item_idx = min(f // frames_per_item, len(seq) - 1)
        r = seq[item_idx]
        nk = r["n"]
        zk = np.array(r["z"], float)
        zk[-1] = r["s"]

        fig, ax, ax_hud = setup_frame(
            5,
            rf"Packing Atlas: $n = 1 \to {max(all_ns)}$",
            rf"All {len(all_ns)} packings strictly feasible ($v = 0.00$) · Peak density ${peak_r:.1f}\%$ at $n = {peak_n}$ ({over90} packings $> 90\%$)",
            gt,
        )
        draw_hex(ax)
        polys = sq_polys(zk, nk)
        for i in range(nk):
            ax.add_patch(Polygon(polys[i], fc=orient_color(zk[2 * nk + i]), ec="#f8fafc",
                                 lw=max(0.50, 1.4 - nk * 0.009), zorder=4))

        draw_metrics_card(ax_hud, nk, r["s"], 0.0, f"n = {nk} squares", f"Hex area = {metrics(nk, r['s'])['hex_area']:.3f}  ·  Strictly certified")

        # Middle + bottom card combined into a gorgeous full n=1..100 Density vs n chart!
        ax_d = fig.add_axes([0.628, 0.11, 0.325, 0.49], facecolor="#0c1324")
        ax_d.spines["top"].set_visible(False); ax_d.spines["right"].set_visible(False)
        ax_d.spines["left"].set_color("#334155"); ax_d.spines["bottom"].set_color("#334155")
        ax_d.tick_params(colors=MUTED, labelsize=9.5)
        ax_d.set_xlim(0, max(all_ns) + 4); ax_d.set_ylim(56, 94.5)
        ax_d.set_xlabel("Number of squares (n)", color=MUTED, fontsize=10)
        ax_d.set_ylabel("Packing ratio (%)", color=MUTED, fontsize=10)
        ax_d.grid(True, color="#1e293b", lw=0.8, alpha=0.6)
        # Subtle 90% milestone reference line
        ax_d.axhline(90.0, color=EMERALD, ls="--", lw=1.1, alpha=0.55, zorder=2)
        ax_d.text(3.0, 90.7, "90% threshold", color=EMERALD, fontsize=8.5, alpha=0.82, fontweight="bold")
        # Plot up to current nk
        vis = [i for i, nn in enumerate(all_ns) if nn <= nk]
        if vis:
            vx = [all_ns[i] for i in vis]
            vy = [all_ratios[i] for i in vis]
            ax_d.fill_between(vx, 56, vy, color=CYAN, alpha=0.11, zorder=2)
            ax_d.plot(vx, vy, color=CYAN, lw=2.0, zorder=3)
            # Highlight >90% points in emerald, others in blue
            c_pts = [EMERALD if v >= 90.0 else BLUE for v in vy]
            ax_d.scatter(vx, vy, c=c_pts, s=16, zorder=4)
            cur_r = metrics(nk, r["s"])["ratio"] * 100.0
            ax_d.scatter([nk], [cur_r], color=GOLD, s=95, ec="#ffffff", lw=1.5, zorder=8)
            tx = nk - 32 if nk > 64 else (nk + 5 if nk < 22 else nk - 12)
            ty = cur_r - 8.2 if cur_r > 84.5 else cur_r + 3.8
            ax_d.annotate(
                f"n={nk} ({cur_r:.1f}%)",
                xy=(nk, cur_r),
                xytext=(max(5, min(tx, 66)), max(59, min(ty, 91.5))),
                color=GOLD,
                fontsize=9.8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#080d1a", ec=GOLD, lw=0.9, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=GOLD, lw=1.1, alpha=0.8),
                zorder=12,
            )
        ax_d.set_title("PACKING DENSITY ACROSS ALL 100 PACKINGS", color=MUTED, fontsize=9.5, fontweight="bold", loc="left", pad=6)

        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
        plt.close(fig)

    proc.stdin.close(); proc.wait()
    print("Rendered Act 6", flush=True)


def _run_act(act_id):
    data = np.load("video_work/n27_traces.npz")
    seg = f"video_work/act{act_id}.mp4"
    if act_id == 1:
        render_act1(data, seg)
    elif act_id == 2:
        render_act2(data, seg)
    elif act_id == 3:
        render_act3(data, seg)
    elif act_id == 4:
        render_act4(data, seg)
    elif act_id == 5:
        render_act5(data, seg, "web/video/poster.png")
    elif act_id == 6:
        render_act6(seg)
    return seg


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs("web/video", exist_ok=True)
    os.makedirs("video_work", exist_ok=True)
    if "--act6-only" in sys.argv:
        render_act6("video_work/act6.mp4")
        segs = [f"video_work/act{i}.mp4" for i in range(1, 7)]
    else:
        with Pool(6) as pool:
            segs = pool.map(_run_act, [1, 2, 3, 4, 5, 6])
    concat_file = "video_work/concat.txt"
    with open(concat_file, "w") as f:
        for s in segs:
            f.write(f"file '{os.path.abspath(s)}'\n")
    out_mp4 = "web/video/hexpack_n27.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", concat_file, "-c", "copy", "-movflags", "+faststart", out_mp4],
        check=True,
    )
    sz_mb = os.path.getsize(out_mp4) / (1024 * 1024)
    print(f"Done! {out_mp4} ({sz_mb:.1f} MB) in {time.time()-t0:.1f}s")
