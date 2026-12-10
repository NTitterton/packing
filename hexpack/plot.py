import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .core import APO

def draw(z, n, path, title=""):
    x, y, t, s = z[:n], z[n:2 * n], z[2 * n:3 * n], z[3 * n]
    fig, ax = plt.subplots(figsize=(5, 5))
    a = np.radians(60 * np.arange(7))
    ax.plot(np.cos(a), np.sin(a), "k-")
    # hexagon vertices at 0,60,..; edge normals at 30+60k -- consistent with core.
    for i in range(n):
        c, sn = np.cos(t[i]), np.sin(t[i])
        R = np.array([[c, -sn], [sn, c]])
        P = (R @ (s * np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])).T).T + [x[i], y[i]]
        ax.add_patch(plt.Polygon(P, fc="#6fa8dc", ec="k", alpha=.8))
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)
