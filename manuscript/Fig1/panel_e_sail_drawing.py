"""Fig. 1e: the sail seen from above, for the two designs of panel_e_sail_dynamics.py.

Library module (imported by plot_fig1.py): `sail()` draws the sail face with the beam glow, every thruster
with its top face shifted toward its lean, the zones (one per thruster direction), one in-plane force arrow
per zone, and the net force (translation design) or net torque about z (spin design) in bold.

Reads / writes: nothing (the lattice and the designs come from panel_e_sail_dynamics.py)
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse, Polygon, Wedge, FancyArrowPatch  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel_e_sail_dynamics as M  # noqa: E402

NAMES = ("translation", "spin")
MAIN = M.MAIN
DOF = M.DOF
# the colours of thruster_scheme.tex
SI_BODY, SI_LIGHT, SI_TOP, SI_EDGE = "#4e6086", "#8a9ec6", "#b0bfe0", "#28324a"
SAIL_FACE, SAIL_EDGE = "#e2e3e7", "#6e7078"
ZONE_ALT = "#d2d5de"                     # every other zone, a shade darker
FORCE_G, NET = "#0f6e56", "#2b2d42"
BEAM_R = "#de3e3a"
# drawing units: sail radius 1
PITCH = 0.2                              # drawn lattice pitch (R / pitch = 5)
DA = 0.068                               # drawn disk radius
DH = DA * 2 * 205 / 331                  # drawn disk height (the thruster's aspect)


def top_disk(ax, x, y, n_b):
    """thruster_scheme.tex's \\TopDisk: base ellipse, body, and the top face shifted by h sin(theta) toward the lean."""
    lean = np.arctan2(n_b[1], n_b[0])
    th = np.arccos(np.clip(n_b[2], -1, 1))
    ac, s = DA * np.cos(th), DH * np.sin(th)
    u = np.array([np.cos(lean), np.sin(lean)])
    w = np.array([-u[1], u[0]])
    c0 = np.array([x, y])
    c1 = c0 + s * u
    t = np.linspace(-np.pi / 2, np.pi / 2, 30)
    back = [c0 + ac * np.cos(tt) * (-u) + DA * np.sin(tt) * w for tt in t]   # far half of the base
    front = [c1 + ac * np.cos(tt) * u + DA * np.sin(tt) * (-w) for tt in t]  # near half of the top
    ax.add_patch(Polygon(back + front, closed=True, fc=SI_LIGHT, ec=SI_EDGE, lw=0.3, zorder=3))
    ax.add_patch(Ellipse(tuple(c1), 2 * ac, 2 * DA, angle=np.degrees(lean), fc=SI_TOP, ec=SI_EDGE, lw=0.3,
                         zorder=4))


def zone_of(regions, x, y):
    for i, (mask, n_b, _, _) in enumerate(regions):
        if len(regions) == 1 or (np.sign(x), np.sign(y)) == _zone_sign(mask):
            return i, n_b
    raise ValueError


_POS = M.lattice()


def _zone_sign(mask):
    c = _POS[mask].mean(0)
    return (np.sign(c[0]), np.sign(c[1]))


def arrow(ax, p0, d, length, color, lw, ms=9, z=8, halo=True):
    d = np.asarray(d, float) / np.linalg.norm(d)
    a = FancyArrowPatch(tuple(p0), tuple(np.asarray(p0) + length * d), arrowstyle="-|>", mutation_scale=ms,
                        color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0)
    if halo:
        a.set_path_effects([pe.Stroke(linewidth=lw + 2.2, foreground="white"), pe.Normal()])
    ax.add_patch(a)


def bold_arrow(ax, pts, width, head_w, head_l, color, z=8):
    """A filled arrow along the polyline pts (N, 2), in DATA units, so it scales with the sail: a band of
    the given width up to head_l before the end, then a triangular head along the final direction. One
    shape, so a curved arrow's head always sits on its own curve (a separate head patch did not)."""
    from matplotlib.patches import Polygon as _Poly
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    stop = s[-1] - head_l
    keep = s < stop
    end = np.array([np.interp(stop, s, pts[:, 0]), np.interp(stop, s, pts[:, 1])])
    base = np.vstack([pts[keep], end])          # the shaft's centre line, ending where the head starts
    tang = np.gradient(base, axis=0)
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    left, right = base + 0.5 * width * nrm, base - 0.5 * width * nrm
    n_end, tip = nrm[-1], pts[-1]
    head = [base[-1] + 0.5 * head_w * n_end, tip, base[-1] - 0.5 * head_w * n_end]
    poly = np.vstack([left, head, right[::-1]])
    ax.add_patch(_Poly(poly, closed=True, fc=color, ec=color, lw=0.3, zorder=z, joinstyle="miter"))


def sail(ax, name, regions, parts, F0, T0, legend_pol):
    ax.add_patch(Circle((0, 0), 1.28, fc=BEAM_R, alpha=0.06, ec="none", zorder=0))     # the beam glow
    ax.add_patch(Circle((0, 0), 1.16, fc=BEAM_R, alpha=0.05, ec="none", zorder=0))
    if len(regions) == 1:
        ax.add_patch(Circle((0, 0), 1, fc=SAIL_FACE, ec=SAIL_EDGE, lw=0.6, zorder=1))
    else:                                       # one zone per disk direction, alternately shaded
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            a0 = np.degrees(np.arctan2(sy, sx)) - 45
            ax.add_patch(Wedge((0, 0), 1, a0, a0 + 90, fc=SAIL_FACE if i % 2 == 0 else ZONE_ALT, ec="none",
                               zorder=1))
        ax.add_patch(Circle((0, 0), 1, fc="none", ec=SAIL_EDGE, lw=0.6, zorder=2))
        for a in ((-1, 0, 1, 0), (0, -1, 0, 1)):
            ax.plot(a[::2], a[1::2], color=SAIL_EDGE, lw=0.6, ls=(0, (3, 2)), zorder=2)
    n = int(1 / PITCH) + 1
    for i in range(-n, n):
        for k in range(-n, n):
            x, y = (i + 0.5) * PITCH, (k + 0.5) * PITCH
            if np.hypot(x, y) > 1 - 0.1:
                continue
            _, n_b = zone_of(regions, x, y)
            top_disk(ax, x, y, n_b)
    # one in-plane force arrow per zone (the force on each of its disks), at the zone's centre
    for p, (mask, n_b, _, _) in zip(parts, regions):
        f = p["f"][:2]
        c = np.zeros(2) if len(regions) == 1 else _POS[mask].mean(0)[:2] / (M.R_UM * 1e-6)
        arrow(ax, c - 0.2 * f / np.linalg.norm(f), f, 0.4, FORCE_G, 1.8)
    # the net force / torque: filled arrows in data units (they scale with the sail), same shaft and head
    W_SHAFT, W_HEAD, L_HEAD = 0.075, 0.21, 0.17
    if name == "translation":                   # the net force, bold, beside the sail
        bold_arrow(ax, [(1.1, 0.0), (1.52, 0.0)], W_SHAFT, W_HEAD, L_HEAD, NET)
        ax.text(1.31, 0.12, r"$\mathbf{F}$", fontsize=9, ha="center", va="bottom", color=NET)
    else:                                       # the net torque about z, bold, around the sail
        a = np.radians(np.linspace(-30, 62, 80))
        r0 = 1.14
        bold_arrow(ax, np.stack([r0 * np.cos(a), r0 * np.sin(a)], 1), W_SHAFT, W_HEAD, L_HEAD, NET)
        ax.text(0.98 * np.cos(np.radians(16)) + 0.35, 0.98 * np.sin(np.radians(16)) + 0.08, r"$\tau_z$",
                fontsize=9, ha="left", va="center", color=NET)
    if legend_pol:                              # the unpolarized-field mark, k toward the viewer
        cx, cy = -1.22, 1.17
        for dx, dy in ((0.2, 0), (0, 0.2), (0.141, 0.141), (-0.141, 0.141)):
            ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx - dx, cy - dy),
                        arrowprops=dict(arrowstyle="<|-|>", lw=0.6, color="k", mutation_scale=6))
        ax.add_patch(Circle((cx, cy), 0.05, fc="white", ec="k", lw=0.6, zorder=9))
        ax.add_patch(Circle((cx, cy), 0.016, fc="k", zorder=10))
        ax.text(cx + 0.02, cy - 0.26, r"$\mathbf{E}$ (unpolarized)", fontsize=6.5, ha="center", va="top")
        ax.text(cx + 0.25, cy + 0.02, r"$\mathbf{k}$", fontsize=7.5, ha="left", va="center")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.35, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
