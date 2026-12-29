"""Fig. 1d: recoil along the designed thrust direction t for every direction of the light.

Library module (imported by plot_fig1.py, which draws the panel with `maps()` and `draw()`).

Each map is F_rec . t, normalized to its value at normal incidence.  Radius: angle between the light and the normal
of the structure (0-90 deg); azimuth: in-plane direction in which the light travels.  Black line: F_rec . t = 0.

  thruster        dipole model, unpolarized light, 1064 nm; t along the thruster axis, toward the source
  Wu et al.       type I motor, one circular helicity, 830 nm; t in the plane of the rods, at azimuth 0
  Tanaka et al.   nanorod pair, light polarized along the rods, 910 nm; t normal to the rods, at azimuth 0

Reads:  the thruster polarizabilities; Data/wu_motor_recoil.txt; Data/nanorod_pair_recoil.txt
Writes: nothing
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "data_generation"))
import compute_reference_cells_directionality as Cells  # noqa: E402
import compute_thruster_directionality as T  # noqa: E402
import make_comsol_microdrone_motor_java as Wu  # noqa: E402
import make_comsol_nanorod_pair_java as Pair  # noqa: E402
import recoil_sphere as R  # noqa: E402

VMAX = 2.0
GOLD, THRUST = "#d9a520", "#c62828"
STRUCTURES = ("Thruster (this work)", "Wu et al.", "Tanaka et al.")


def read(name, tag):
    """{(polar, azimuth, polarization): F_rec} of one tag of a Data file."""
    out = {}
    for line in (HERE / "Data" / name).read_text().splitlines():
        r = line.split()
        if r and r[0] == "RESULT" and r[1] == tag:
            out[float(r[3]), float(r[4]), int(r[5])] = np.array([float(x) for x in r[9:12]])
    return out


def maps():
    """The three maps on the cells centred at 0.25, 0.75, ... deg (polar) x 1, 3, ... deg (azimuth)."""
    wu = R.grid(read("wu_motor_recoil.txt", "I/end/sph830/h7"), "I", -1)          # helicity -1: thrust along +x
    pair = Cells.full_grid(read("nanorod_pair_recoil.txt", "sph910/h5/r28"), Cells.mirrors(1, 2), True)
    assert not np.isnan(wu).any() and not np.isnan(pair).any()
    th, ph, F_wu = R.interpolate_fine(wu)
    F_pair = R.interpolate_fine(pair)[2]
    up = th < np.pi / 2
    t, p = np.meshgrid(th[up], ph, indexing="ij")
    k = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], -1)
    P = T.particles()["thruster"]
    return [T.recoil(P, k)[..., 2] / T.recoil(P, np.array([[0.0, 0.0, 1.0]]))[0, 2],
            F_wu[up][..., 0] / wu[0, 0, 0], F_pair[up][..., 0] / pair[0, 0, 0]]


def icon(ax, q):
    """The structure seen along the light at normal incidence, with its thrust direction (red)."""
    ax.set(xlim=(-165, 165), ylim=(-165, 165), aspect="equal")
    ax.axis("off")
    if q == 0:                                                  # thrust out of the page
        ax.add_patch(Circle((0, 0), 120, fc="#c9d3ea", ec="#28324a", lw=0.5))
        ax.add_patch(Circle((0, 0), 42, fc="white", ec=THRUST, lw=0.7))
        ax.add_patch(Circle((0, 0), 13, color=THRUST, lw=0))
        return
    for x0, y0, w, h in (Wu.rods() if q == 1 else Pair.rods(Pair.GAP)):
        ax.add_patch(Rectangle((x0, y0), w, h, color=GOLD, lw=0))
    ax.annotate("", (165, 0), (-20, 0), arrowprops=dict(arrowstyle="-|>", color=THRUST, lw=0.8, mutation_scale=5,
                                                        shrinkA=0, shrinkB=0))


def draw(ms, width_cm, height_cm):
    """2 x 2: the three maps and, in the fourth place, the colour bar."""
    W, H = width_cm, height_cm
    fig = plt.figure(figsize=(W / 2.54, H / 2.54))
    box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]                         # cm from the lower left corner
    D = 2.20                                                                       # diameter of a map
    X, Y = (0.40, 3.22), (H - 0.42 - D, 0.10)
    the, phe, mid = np.arange(0, 90.1, 0.5), np.radians(np.arange(0, 360.1, 2.0)), np.radians(np.arange(1, 362, 2.0))
    for q, m in enumerate(ms):
        x, y = X[q % 2], Y[q // 2]
        ax = fig.add_axes(box(x, y, D, D), projection="polar")
        im = ax.pcolormesh(phe, the, m, cmap="RdBu_r", vmin=-VMAX, vmax=VMAX, shading="flat", rasterized=True)
        if (m < 0).any():
            ax.contour(mid, np.arange(0.25, 90, 0.5), np.c_[m, m[:, 0]], [0], colors="k", linewidths=0.8)
        ax.set_ylim(0, 90)
        ax.set_yticks([30, 60])
        ax.set_yticklabels([])
        ax.set_xticks(np.radians(np.arange(0, 360, 90)))
        ax.set_xticklabels([])
        ax.grid(color="0.25", lw=0.3, alpha=0.6)
        ax.spines["polar"].set_linewidth(0.6)
        for a in (30, 60, 90):
            ax.text(np.radians(270), a - 3, f"{a}°", fontsize=5.5, ha="center", va="bottom")
        fig.text((x + D / 2) / W, (y + D + 0.1) / H, STRUCTURES[q], fontsize=7, ha="center", va="bottom")
        icon(fig.add_axes(box(x - 0.38, y + D - 0.40, 0.52, 0.52)), q)
    cb = fig.colorbar(im, cax=fig.add_axes(box(X[1], Y[1] + 0.92, D, 0.13)), orientation="horizontal",
                      ticks=(-2, -1, 0, 1, 2))
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=7, width=0.5, length=2, pad=1.5)
    cb.ax.set_title(r"$\mathbf{F}_{\rm rec}\!\cdot\hat{\mathbf{t}}$" + "\n(normal incidence = 1)", fontsize=7, pad=3)
    return fig
