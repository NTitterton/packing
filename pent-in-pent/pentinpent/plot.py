"""Render crisp, high-contrast PNGs of regular pentagon packings in a unit regular pentagon."""
import math
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

from pentinpent.core import KAPPA, OUTER_VERT_ANGLES_NP, THETA_UPRIGHT, TWO_PI_5, metrics


def draw(z, n, out_path, a=None):
    z = np.asarray(z, dtype=np.float64)
    x, y, th = z[:n], z[n : 2 * n], z[2 * n : 3 * n]
    a_val = float(a if a is not None else z[3 * n])
    m = metrics(n, a_val)
    r_p = KAPPA * a_val
    vo = np.array([2.0 * math.pi * k / 5.0 for k in range(5)])

    fig, ax = plt.subplots(figsize=(5.4, 5.8), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    # Color pentagons by orientation relative to upright (THETA_UPRIGHT) so upright vs inverted
    # interlocking pairs stand out crisply!
    ang_rel = np.mod(th - THETA_UPRIGHT, TWO_PI_5) / TWO_PI_5
    # Fold [0, 1] -> [0, 1] peaking at 0.5 (inverted) so upright=cool blue, inverted=warm coral
    inv_dist = 1.0 - np.abs(2.0 * ang_rel - 1.0)
    cmap = plt.get_cmap("coolwarm")

    for i in range(n):
        angs = th[i] + vo
        pts = np.stack([x[i] + r_p * np.cos(angs), y[i] + r_p * np.sin(angs)], axis=1)
        col = cmap(0.12 + 0.76 * float(inv_dist[i]))
        poly = Polygon(pts, closed=True, facecolor=col, edgecolor="#111827", linewidth=1.1, alpha=0.92)
        ax.add_patch(poly)

    outer_pts = np.stack(
        [KAPPA * np.cos(OUTER_VERT_ANGLES_NP), KAPPA * np.sin(OUTER_VERT_ANGLES_NP)],
        axis=1,
    )
    outer = Polygon(outer_pts, closed=True, fill=False, edgecolor="#111827", linewidth=2.2)
    ax.add_patch(outer)

    lim = KAPPA * 1.08
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        f"n={n}   side a={m['a']:.6f}   outer s=1/a={m['side']:.6f}\n"
        f"density=n/s²={m['ratio']:.6f} ({m['ratio']*100:.2f}%)",
        fontsize=10.5,
        pad=8,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
