"""Fig. 1d: light scattered by one thruster, and its recoil, for a beam at any angle to the thruster axis.

Library module (imported by plot_fig1.py, which draws the panel with `compute()` and `draw()`).

Dipole model of the thruster: uniaxial p = alpha_e E, m = alpha_m B (polarizability volumes, B0 = E0),
unpolarized = mean of the two polarizations (E perpendicular to and in the plane of incidence). In the
thruster frame (axis n up) the beam arrives at theta from n, theta = 0-90 deg in 1 deg steps:

  curves   the scattered intensity <|E|^2> in the plane of incidence, one curve per degree, coloured by the
           beam angle and normalized to the largest
  arc      the incident direction, coloured by the same angle (arrows every 15 deg)
  arrows   the recoil force F_rec = -(8 pi/3) k^4 Re(p x m*) (in units of I/c) at the requested beam angles,
           to scale

Reads:  the thruster polarizabilities (thruster_polarizabilities.py)
Writes: nothing
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import Rectangle, FancyArrow  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "simulation"))
import thruster_polarizabilities as H  # noqa: E402
from constants import EPS0, MU0  # noqa: E402

LAM_UM = H.LAM * 1e6
KUM = 2 * np.pi / LAM_UM
E_VOL = 1.0 / (4 * np.pi * EPS0) * 1e18
M_VOL = MU0 / (4 * np.pi) * 1e18
PSI = np.linspace(0, 2 * np.pi, 721)
DISK_FILL, DISK_EDGE = "#c9d3ea", "#28324a"


def vols(al):
    return {"Ep": al["ee_perp"] * E_VOL, "Ea": al["ee_parallel"] * E_VOL,
            "Mp": al["mm_perp"] * M_VOL, "Ma": al["mm_parallel"] * M_VOL}


def thruster():
    """The thruster's four polarizability volumes [um^3]."""
    return vols(H.thruster_alphas())


def scatter(P, theta_deg):
    """Particle frame, axis n = z; beam k at theta from n in the xz plane. Returns the in-plane far-field
    intensity <|E|^2>(psi) (psi clockwise from n) and the recoil force F_rec/(I/c) [um^2] (x, z)."""
    t = np.radians(theta_deg)
    n = np.array([0.0, 0.0, 1.0])
    kh = np.array([np.sin(t), 0.0, np.cos(t)])
    N, I3 = np.outer(n, n), np.eye(3)
    Ae = P["Ep"] * (I3 - N) + P["Ea"] * N
    Am = P["Mp"] * (I3 - N) + P["Ma"] * N
    rh = np.stack([np.sin(PSI), np.zeros_like(PSI), np.cos(PSI)], 1)
    inten, F = np.zeros_like(PSI), np.zeros(3)
    for e in (np.array([0.0, 1.0, 0.0]), np.array([np.cos(t), 0.0, -np.sin(t)])):   # s and p
        b = np.cross(kh, e)
        p, m = Ae @ e, Am @ b
        far = np.cross(np.cross(rh, p), rh) - np.cross(rh, m)
        inten += np.sum(np.abs(far) ** 2, 1) / 2
        F += -(8 * np.pi / 3) * KUM**4 * np.real(np.cross(p, np.conj(m))) / 2
    return inten, np.array([F[0], F[2]])


THETAS = np.arange(0, 91, 1)
MARKS = (0, 15, 30, 45, 60, 75)
CMAP = plt.cm.viridis
NORM = Normalize(0, 90)
ARROW_MAX = 0.85


def compute():
    P = thruster()
    res = [scatter(P, th) for th in THETAS]
    F = np.array([r[1] for r in res])
    return res, F


def draw(fig, ax, res, F, skip_ring_labels=(), tight=False, forces=()):
    """The polar plot into ax.
    Main: the scattered intensity (thin, normalized: a radiation pattern), one curve per degree; the
    incident-light arc, which is also the angle scale (white markers and labels every 15 deg); spokes every
    45 deg, no radial labels.
    forces lists beam angles: F_rec at those angles is drawn from the disk, in their colours, the longest
    ARROW_MAX of the radius.
    tight=True (Fig. 1d): the incidence arc, its labels and its title close to the ring, so the plot
    itself fills more of the panel."""
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    imax = max(r[0].max() for r in res)
    ring = np.linspace(0, 2 * np.pi, 361)
    for r in (0.25, 0.5, 0.75):
        ax.plot(r * np.sin(ring), r * np.cos(ring), color="0.88", lw=0.5, zorder=0)
    ax.plot(np.sin(ring), np.cos(ring), color="0.55", lw=0.7, zorder=0)
    for d in range(0, 360, 45):
        a = np.radians(d)
        ax.plot([0, np.sin(a)], [0, np.cos(a)], color="0.88", lw=0.5, zorder=0)
        if d in skip_ring_labels:              # e.g. the ones the incidence arc crowds in a small panel
            continue
        lab = "0° ($\\hat{\\mathbf{n}}$)" if d == 0 else f"{d}°"
        dy = 0.1 if d == 270 else 0.0          # 270: above the 90 deg incident arrow
        ax.text(1.11 * np.sin(a), 1.11 * np.cos(a) + dy, lab, fontsize=6.5, ha="center", va="center",
                color="0.15")
    for th, (cur, _) in zip(THETAS, res):
        c = cur / imax
        ax.plot(c * np.sin(PSI), c * np.cos(PSI), color=CMAP(NORM(th)), lw=0.5, alpha=0.6, zorder=2)
    # the incident direction: an arc from below (a beam at th from n comes from 180 + th), also the angle scale
    a = np.radians(180 + np.linspace(0, 90, 200))
    rr, lw, r_lab, r_ar, l_ar, r_title = (1.13, 2.4, 1.43, 1.30, 0.13, 1.62) if tight else (1.42, 3.2, 1.6, 1.35, 0.18, 1.97)
    pts = np.stack([rr * np.sin(a), rr * np.cos(a)], 1)
    ax.add_collection(LineCollection(np.stack([pts[:-1], pts[1:]], 1), colors=CMAP(NORM(np.linspace(0, 90, 199))),
                                     lw=lw, zorder=2))
    for th in MARKS + (90,):
        ar = np.radians(180 + th)
        ax.text(r_lab * np.sin(ar), r_lab * np.cos(ar), f"{th}°", fontsize=6.3, color="0.2", ha="center",
                va="center", zorder=3)
        k = np.array([np.sin(np.radians(th)), np.cos(np.radians(th))])
        ax.add_patch(FancyArrow(*(-r_ar * k), *(l_ar * k), width=0.008, head_width=0.045, head_length=0.05,
                                length_includes_head=True, color=CMAP(NORM(th)), lw=0, zorder=3))
    # the arc's label, set along its outside (like a colour-bar label), at its middle
    am = np.radians(180 + 45)
    ax.text(r_title * np.sin(am), r_title * np.cos(am), "incident light, angle $\\theta$", fontsize=6.8, ha="center",
            va="center", rotation=-45, rotation_mode="anchor", color="0.25")
    if forces:                                            # F_rec at a few beam angles, from the disk
        fmax = np.linalg.norm(F, axis=1).max()
        for th in sorted(forces, key=lambda t: -np.linalg.norm(F[list(THETAS).index(t)])):   # longest first
            f = F[list(THETAS).index(th)] / fmax * ARROW_MAX       # particle frame: x across, y along n
            ax.add_patch(FancyArrow(0, 0, f[0], f[1], width=0.032, head_width=0.095, head_length=0.095,
                                    length_includes_head=True, fc=CMAP(NORM(th)), ec="white", lw=0.3, zorder=5))
            ax.text(f[0] - 0.07, f[1], f"{th}°", fontsize=6.2, ha="right", va="center", color=CMAP(NORM(th)),
                    fontweight="bold", zorder=6, path_effects=halo)
        ft = F[list(THETAS).index(max(forces, key=lambda t: np.linalg.norm(F[list(THETAS).index(t)])))]
        ax.text(*(ft / fmax * ARROW_MAX + np.array([0.07, 0.0])), r"$F_{\rm rec}$", fontsize=7, ha="left",
                va="center", color="0.15", zorder=6, path_effects=halo)
    ax.add_patch(Rectangle((-0.066, -0.041), 0.132, 0.082, fc=DISK_FILL, ec=DISK_EDGE, lw=0.6, zorder=3))
    ax.text(0.62, 0.92, "scattered\nintensity", fontsize=6.3, ha="left", va="bottom", color="0.3",
            linespacing=1.05)
    if tight:
        ax.set_xlim(-1.70, 1.24)
        ax.set_ylim(-1.66, 1.30)
    else:
        ax.set_xlim(-1.98, 1.25)
        ax.set_ylim(-1.92, 1.52)
    ax.set_aspect("equal")
    ax.axis("off")
