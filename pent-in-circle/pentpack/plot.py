"""Render crisp, high-contrast PNGs of regular pentagon packings in the unit circle."""
import math
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from pentpack.core import KAPPA, metrics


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

    # Color pentagons subtly by orientation mod 72 deg (so interlocking 36-deg pairs contrast cleanly!)
    ang_mod = np.mod(th, 2.0 * math.pi / 5.0) / (2.0 * math.pi / 5.0)
    cmap = plt.get_cmap("coolwarm")

    for i in range(n):
        angs = th[i] + vo
        pts = np.stack([x[i] + r_p * np.cos(angs), y[i] + r_p * np.sin(angs)], axis=1)
        col = cmap(0.12 + 0.76 * float(ang_mod[i]))
        poly = Polygon(pts, closed=True, facecolor=col, edgecolor="#111827", linewidth=1.1, alpha=0.92)
        ax.add_patch(poly)

    circ = Circle((0.0, 0.0), 1.0, fill=False, edgecolor="#111827", linewidth=2.0)
    ax.add_patch(circ)

    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(
        f"n={n}   side a={m['a']:.6f}   circle r=1/a={m['radius']:.6f}\n"
        f"circle area={m['circle_area']:.4f}   ratio={m['ratio']:.6f} ({m['ratio']*100:.2f}%)",
        fontsize=10.5,
        pad=8,
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
