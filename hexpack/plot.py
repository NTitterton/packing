import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .core import metrics


def format_title(n, s):
    m = metrics(n, s)
    return (
        f"n={n}   s={m['s']:.6f}   1/s={m['hex_side']:.6f}\n"
        f"hex area={m['hex_area']:.6f}   ratio={m['ratio']:.6f} ({m['ratio']:.2%})"
    )


def draw(z, n, path, title=None, s=None):
    x, y, t = z[:n], z[n:2 * n], z[2 * n:3 * n]
    s = float(z[3 * n] if s is None else s)
    fig, ax = plt.subplots(figsize=(5.4, 5.6))
    a = np.radians(60 * np.arange(7))
    ax.plot(np.cos(a), np.sin(a), "k-", lw=1.5)
    # hexagon vertices at 0,60,..; edge normals at 30+60k -- consistent with core.
    sq = s * np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    for i in range(n):
        c, sn = np.cos(t[i]), np.sin(t[i])
        R = np.array([[c, -sn], [sn, c]])
        P = (R @ sq.T).T + [x[i], y[i]]
        ax.add_patch(plt.Polygon(P, fc="#6fa8dc", ec="k", lw=0.9, alpha=.82))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(format_title(n, s) if title is None else title, fontsize=10, pad=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
