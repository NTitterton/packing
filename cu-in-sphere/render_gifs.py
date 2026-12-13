"""Render smooth looping spinning-sphere GIFs for 3D Cubes-in-a-Sphere results.

Reads results/cu-in-sphere/{n}.json and writes results/cu-in-sphere/{n}.gif.
Uses exact quaternion rotations + backface-culled painter's algorithm on a clean dark canvas.
"""
import argparse
import glob
import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CORNERS = np.array(
    [
        [-1, -1, -1], [-1, -1,  1], [-1,  1, -1], [-1,  1,  1],
        [ 1, -1, -1], [ 1, -1,  1], [ 1,  1, -1], [ 1,  1,  1],
    ],
    dtype=np.float64,
)
FACES = [
    (0, 1, 3, 2),  # -x
    (4, 6, 7, 5),  # +x
    (0, 4, 5, 1),  # -y
    (2, 3, 7, 6),  # +y
    (0, 2, 6, 4),  # -z
    (1, 5, 7, 3),  # +z
]


def quat_to_mat(w, x, y, z):
    nrm = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def hsl_to_rgb(h_deg, s_pct, l_pct):
    h = (h_deg % 360.0) / 360.0
    s = s_pct / 100.0
    l = l_pct / 100.0
    c = (1.0 - abs(2.0 * l - 1.0)) * s
    x = c * (1.0 - abs((h * 6.0) % 2.0 - 1.0))
    m = l - c / 2.0
    idx = int(h * 6.0) % 6
    if idx == 0:
        r, g, b = c, x, 0
    elif idx == 1:
        r, g, b = x, c, 0
    elif idx == 2:
        r, g, b = 0, c, x
    elif idx == 3:
        r, g, b = 0, x, c
    elif idx == 4:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x
    return (int(round((r + m) * 255)), int(round((g + m) * 255)), int(round((b + m) * 255)))


def cube_hue(R):
    vals = [np.max(np.abs(R[k])) for k in range(3)]
    align = (sum(vals) - 1.73205) / (3.0 - 1.73205)
    tilt = max(0.0, min(1.0, 1.0 - align))
    az = math.atan2(R[1, 0], R[0, 0])
    return (205.0 + tilt * 155.0 + abs(math.sin(2.0 * az)) * 35.0) % 360.0


def render_frame(C, Rs, hues, s, yaw, pitch, size=360, ss=2, title="", subtitle=""):
    W = H = size * ss
    img = Image.new("RGBA", (W, H), (11, 17, 32, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cam_dist = 3.5
    scale = W * 0.37
    cx0, cy0 = W * 0.5, H * 0.54

    def rot(pts):
        x1 = cy * pts[..., 0] + sy * pts[..., 2]
        z1 = -sy * pts[..., 0] + cy * pts[..., 2]
        y2 = cp * pts[..., 1] - sp * z1
        z2 = sp * pts[..., 1] + cp * z1
        return np.stack([x1, y2, z2], axis=-1)

    def proj(p):
        persp = cam_dist / (cam_dist - p[..., 2])
        return cx0 + p[..., 0] * scale * persp, cy0 - p[..., 1] * scale * persp

    def draw_wireframe(target_draw, back_half):
        col_lat = (38, 52, 78, 255) if back_half else (148, 163, 184, 72)
        col_lon = (32, 45, 68, 255) if back_half else (148, 163, 184, 58)
        segs = 56
        ang = np.linspace(0, 2 * math.pi, segs + 1)
        ca, sa = np.cos(ang), np.sin(ang)
        for lat in (-0.55, 0.0, 0.55):
            r = math.sqrt(max(0.0, 1.0 - lat * lat))
            pts = rot(np.stack([r * ca, np.full_like(ca, lat), r * sa], axis=-1))
            px, py = proj(pts)
            for k in range(segs):
                zmid = 0.5 * (pts[k, 2] + pts[k + 1, 2])
                if (zmid < 0.0) == back_half:
                    target_draw.line([(px[k], py[k]), (px[k + 1], py[k + 1])], fill=col_lat, width=ss)
        for m in range(6):
            phi = (m / 6.0) * math.pi
            pts = rot(np.stack([ca * math.cos(phi), sa, ca * math.sin(phi)], axis=-1))
            px, py = proj(pts)
            for k in range(segs):
                zmid = 0.5 * (pts[k, 2] + pts[k + 1, 2])
                if (zmid < 0.0) == back_half:
                    target_draw.line([(px[k], py[k]), (px[k + 1], py[k + 1])], fill=col_lon, width=ss)

    draw_wireframe(draw, back_half=True)

    L1 = np.array([0.48, 0.72, 0.50])
    L2 = np.array([-0.65, -0.35, 0.67])
    half = 0.5 * s
    polys = []

    for i in range(len(C)):
        verts_w = C[i][None, :] + half * (CORNERS @ Rs[i].T)
        vc = rot(verts_w)
        px, py = proj(vc)
        for f in FACES:
            a, b, c, d = vc[f[0]], vc[f[1]], vc[f[2]], vc[f[3]]
            norm = np.cross(b - a, c - a)
            nl = float(np.linalg.norm(norm)) + 1e-12
            norm /= nl
            fc = 0.25 * (a + b + c + d)
            view = np.array([-fc[0], -fc[1], cam_dist - fc[2]])
            if float(np.dot(norm, view)) < 0.0:
                continue
            d1 = max(0.0, float(np.dot(norm, L1)))
            d2 = max(0.0, float(np.dot(norm, L2)))
            light = 0.34 + 0.52 * d1 + 0.22 * d2
            l_pct = min(82.0, max(26.0, light * 68.0))
            rgb = hsl_to_rgb(hues[i], 72.0, l_pct)
            poly_pts = [(float(px[idx]), float(py[idx])) for idx in f]
            polys.append((float(fc[2]), poly_pts, rgb))

    polys.sort(key=lambda t: t[0])
    for _, pts, rgb in polys:
        draw.polygon(pts, fill=rgb + (255,), outline=(11, 17, 32, 255))
        draw.line(pts + [pts[0]], fill=(11, 17, 32, 255), width=max(1, ss))

    # Composite translucent front wireframe
    wf_front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    wf_draw = ImageDraw.Draw(wf_front, "RGBA")
    draw_wireframe(wf_draw, back_half=False)
    img = Image.alpha_composite(img, wf_front)

    # Outer glass sphere rim (composited properly so cubes remain visible!)
    rim_r = scale * (cam_dist / math.sqrt(cam_dist * cam_dist - 1.0))
    bbox = [cx0 - rim_r, cy0 - rim_r, cx0 + rim_r, cy0 + rim_r]
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    od.ellipse(bbox, fill=(56, 189, 248, 18), outline=(148, 210, 255, 165), width=int(1.8 * ss))
    img = Image.alpha_composite(img, overlay)

    # Downsample with antialiasing
    out = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    d2 = ImageDraw.Draw(out)
    try:
        f_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Menlo.ttc", 14)
        f_sub = ImageFont.truetype("/System/Library/Fonts/Supplemental/Menlo.ttc", 12)
    except Exception:
        f_title = f_sub = ImageFont.load_default()
    if title:
        tb = d2.textbbox((0, 0), title, font=f_title)
        d2.text(((size - (tb[2] - tb[0])) * 0.5, 8), title, fill=(241, 245, 249), font=f_title)
    if subtitle:
        sb = d2.textbbox((0, 0), subtitle, font=f_sub)
        d2.text(((size - (sb[2] - sb[0])) * 0.5, 27), subtitle, fill=(148, 163, 184), font=f_sub)
    return out


def render_gif(json_path, gif_path, frames=48, size=340, fps=20):
    d = json.load(open(json_path))
    n = int(d["n"])
    s = float(d["s"])
    z = np.array(d["z"], dtype=np.float64)
    C = z[: 3 * n].reshape((n, 3))
    Q = z[3 * n : 7 * n].reshape((n, 4))
    Rs = [quat_to_mat(*Q[i]) for i in range(n)]
    hues = [cube_hue(R) for R in Rs]
    title = f"n={n}  R=1/s={d['radius']:.6f}"
    subtitle = f"ratio={d['ratio']*100:.2f}%  vol={d['volume']:.3f}"

    imgs = []
    for k in range(frames):
        yaw = 0.55 + (2.0 * math.pi * k) / frames
        pitch = 0.36 + 0.12 * math.sin(2.0 * math.pi * k / frames)
        im = render_frame(C, Rs, hues, s, yaw, pitch, size=size, ss=2, title=title, subtitle=subtitle)
        imgs.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    imgs[0].save(
        gif_path,
        save_all=True,
        append_images=imgs[1:],
        duration=int(round(1000 / fps)),
        loop=0,
        optimize=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="results/cu-in-sphere")
    p.add_argument("--frames", type=int, default=36)
    p.add_argument("--size", type=int, default=280)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.json")), key=lambda f: int(os.path.basename(f).split(".")[0]))
    for f in files:
        gif = f.replace(".json", ".gif")
        if not args.force and os.path.exists(gif) and os.path.getmtime(gif) >= os.path.getmtime(f):
            continue
        render_gif(f, gif, frames=args.frames, size=args.size)
        kb = os.path.getsize(gif) / 1024.0
        print(f"Rendered {gif} ({kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
