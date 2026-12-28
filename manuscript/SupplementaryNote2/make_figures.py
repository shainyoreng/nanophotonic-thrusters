"""Figures of Supplementary Note 2 (validity of the dipole description of a single thruster).

Produces: Results/fig_forces.pdf   extinction cross section and force on one tilted thruster: full wave, dipole model, COMSOL
          Results/fig_errors.pdf   dipole-model errors and higher-multipole share versus tilt; radiation pattern at normal incidence
          (each also as .png for quick inspection)
Reads:    ../SupplementaryNote1/Data/si_data.npz, Data/si_pattern.npz, Data/comsol/tilted_disk_results.txt,
          Data/comsol/tilted_disk_fine_results.txt, Data/comsol/tilted_disk_scan_results.txt
Writes:   Results/fig_*.pdf, Results/fig_*.png
Run:      python make_figures.py      (from any folder; a few seconds; NumPy and Matplotlib only)
"""
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NOTE1 = HERE.parent / "SupplementaryNote1"
RES = HERE / "Results"
EPS0 = 8.8541878128e-12
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
# colourblind-safe (Okabe-Ito)
BLUE, VERM, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
WIDTH = 6.3          # inches (16 cm)
U = 1e-6             # nm^2 -> um^2


def panel(ax, letter, x=-0.02, y=1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


def save(fig, name):
    RES.mkdir(exist_ok=True)
    fig.savefig(RES / (name + ".pdf"))
    fig.savefig(RES / (name + ".png"), dpi=300)
    plt.close(fig)


def comsol_points():
    """COMSOL results as {(|theta|, chi): (sigma_ext, F_x, F_z)} in um^2 (F c/I0); the finer mesh where available.
    A tilt of -theta is the mirror image (x -> -x) of the tilt +theta."""
    pts = {}
    for fname in ("tilted_disk_results.txt", "tilted_disk_fine_results.txt", "tilted_disk_scan_results.txt"):
        res = {}
        for ln in open(HERE / "Data" / "comsol" / fname):
            mm = re.match(r"RESULT theta=(-?\d+) pol=(\d+) (\w+) (\S+)", ln)
            if mm:
                res[(int(mm[1]), int(mm[2]), mm[3])] = float(mm[4])
        for (th, pol) in {(q[0], q[1]) for q in res}:
            if th < 0:
                continue
            pts[(th, pol)] = ((res[(th, pol, "sig_sca")] + res[(th, pol, "sig_abs")]) * 1e12,
                              res[(th, pol, "Fx")] / (0.5 * EPS0) * 1e12, res[(th, pol, "Fz")] / (0.5 * EPS0) * 1e12)
    return pts


def schematic(a):
    th = np.radians(30)
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, s], [-s, c]])                      # (x, z) components of a body vector: axis -> (sin, cos)
    w, h = 0.60, 0.37
    corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) @ rot
    a.add_patch(Polygon(corners, closed=True, fc="0.85", ec="black", lw=0.8))

    def arrow(p0, p1, col="black", lw=1.0):
        a.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=col, lw=lw, shrinkA=0, shrinkB=0))

    a.plot([0, 0], [-0.85, 1.55], color="black", ls=":", lw=0.6)
    arrow((0, 0), (1.5 * s, 1.5 * c))
    a.text(1.5 * s + 0.06, 1.5 * c + 0.02, r"$\hat{\mathbf{n}}$", fontsize=9)
    tt = np.linspace(0, th, 30)
    a.plot(1.0 * np.sin(tt), 1.0 * np.cos(tt), color="black", lw=0.6)
    a.text(0.16, 1.10, r"$\theta$", fontsize=9)
    # incident wave
    arrow((-0.55, -2.35), (-0.55, -1.45), BLUE)
    a.text(-0.45, -1.62, r"$\mathbf{k}$", color=BLUE, fontsize=9, va="center")
    arrow((-0.55, -2.35), (0.30, -2.35), VERM)
    a.text(0.36, -2.35, r"$\mathbf{E}$, $\chi=0$", color=VERM, fontsize=8, va="center")
    a.plot(-0.55, -2.35, "o", color=VERM, ms=6, mfc="white", mew=0.8)
    a.plot(-0.55, -2.35, "x", color=VERM, ms=3.5, mew=0.8)
    a.text(-0.55, -2.62, r"$\mathbf{E}$, $\chi=90^\circ$", color=VERM, fontsize=8, va="top", ha="center")
    # coordinate axes
    arrow((0.80, -1.25), (1.25, -1.25))
    a.text(1.30, -1.25, r"$x$", va="center")
    arrow((0.80, -1.25), (0.80, -0.80))
    a.text(0.80, -0.76, r"$z$", ha="center", va="bottom")
    a.set_xlim(-1.40, 1.80)
    a.set_ylim(-3.1, 1.8)
    a.set_aspect("equal")
    a.axis("off")


def fig_forces(d):
    TH, CHI = d["TH"], list(d["CHI"])
    jp, js_ = CHI.index(0.0), CHI.index(90.0)
    cm = comsol_points()
    fig = plt.figure(figsize=(WIDTH, 4.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[0.24, 1], wspace=0.27)
    gs = outer[1].subgridspec(3, 3, wspace=0.12, hspace=0.12)
    a0 = fig.add_subplot(outer[0])
    schematic(a0)
    a0.set_anchor((0.5, 0.80))
    a0.text(0.0, 0.97, "a", transform=a0.transAxes, fontweight="bold", fontsize=9, ha="left", va="top")
    rows = [(d["ext"], d["ext_d"], r"$\sigma_\mathrm{ext}$ [$\mu$m$^2$]", 0),
            (d["F"][..., 2], d["F_d"][..., 2], r"$F_z\,c/I_0$ [$\mu$m$^2$]", 2),
            (d["F"][..., 0], d["F_d"][..., 0], r"$F_x\,c/I_0$ [$\mu$m$^2$]", 1)]
    # columns: the two principal polarizations and unpolarized light, which is their average
    cols = (((jp,), (0,), "$\\chi=0$\n($\\mathbf{E}$ in the plane of tilt)"),
            ((js_,), (90,), "$\\chi=90^\\circ$\n($\\mathbf{E}$ perpendicular to it)"),
            ((jp, js_), (0, 90), "unpolarized\n(average of the two)"))
    letters = iter("bcdefghij")
    for r_, (X, Xd, yl, ic) in enumerate(rows):
        for c_, (js, chis, ttl) in enumerate(cols):
            a = fig.add_subplot(gs[r_, c_])
            a.plot(TH, X[:, js].mean(axis=1) * U, color="black", label="full wave")
            a.plot(TH, Xd[:, js].mean(axis=1) * U, color=VERM, ls="--", label="dipole model")
            xs = sorted(t for (t, p) in cm if p == chis[0] and all((t, q) in cm for q in chis))
            a.plot(xs, [np.mean([cm[(t, q)][ic] for q in chis]) for t in xs], "o", mfc="white", mec=BLUE, mew=1.0, ms=4.0,
                   label="COMSOL", zorder=5, clip_on=False)
            a.set_xlim(0, 90)
            a.set_xticks(np.arange(0, 91, 30))
            a.set_xticks(np.arange(15, 90, 30), minor=True)
            if r_ == 0:
                a.set_title(ttl)
                a.set_ylim(0.40, 0.80)
            if r_ == 1:
                a.set_ylim(0.45, 0.64)
            if r_ == 2:
                a.set_xlabel(r"tilt $\theta$ [deg]")
                a.set_ylim(-0.10, 0.005)
                a.axhline(0, color="0.6", lw=0.5, zorder=0)
            else:
                a.set_xticklabels([])
            if c_ == 0:
                a.set_ylabel(yl)
            else:
                a.set_yticklabels([])
            a.text(0.955, 0.93 if r_ < 2 else 0.14, next(letters), transform=a.transAxes, fontweight="bold", fontsize=9, ha="right",
                   va="top")
            if r_ == 0 and c_ == 0:
                a.legend(frameon=False, loc="lower left", handlelength=1.8, borderpad=0.2, borderaxespad=0.3)
    save(fig, "fig_forces")


def fig_errors(d, pt):
    TH, CHI = d["TH"], list(d["CHI"])
    jp, js_ = CHI.index(0.0), CHI.index(90.0)
    fig = plt.figure(figsize=(WIDTH, 2.35))
    a = fig.add_axes([0.065, 0.17, 0.27, 0.74])
    for key, lab, c, ls in (("extinction", "extinction cross section", BLUE, "-"), ("total_force", "force vector", "black", "-"),
                            ("recoil_force", "recoil force vector", VERM, "-"), ("force_across_beam", r"force across the beam, $F_x$", GREEN, "--")):
        a.plot(TH, 100 * d["err_" + key].max(1), color=c, ls=ls, label=lab)
    a.axhline(5, color="0.6", lw=0.5)
    a.set_xlim(0, 90)
    a.set_xticks(np.arange(0, 91, 15))
    a.set_ylim(0, 13.5)
    a.set_xlabel(r"tilt $\theta$ [deg]")
    a.set_ylabel("error of the dipole model [%]")
    a.legend(frameon=False, loc="upper left", fontsize=6.5, handlelength=2.0, borderaxespad=0.2)
    panel(a, "a", x=-0.13, y=1.0)

    b = fig.add_axes([0.415, 0.17, 0.22, 0.74])
    phi = d["phi_scan"]
    b.plot(TH, 100 * phi[:, jp], color=BLUE, label=r"$\chi=0$")
    b.plot(TH, 100 * phi[:, CHI.index(45.0)], color="black", ls=":", label=r"$\chi=45^\circ$")
    b.plot(TH, 100 * phi[:, js_], color=VERM, ls="--", label=r"$\chi=90^\circ$")
    b.set_xlim(0, 90)
    b.set_xticks(np.arange(0, 91, 15))
    b.set_ylim(0, 0.32)
    b.set_xlabel(r"tilt $\theta$ [deg]")
    b.set_ylabel(r"scattered power in $l\geq2$ [%]")
    b.legend(frameon=False, loc="lower left")
    panel(b, "b", x=-0.20, y=1.0)

    p = fig.add_axes([0.735, 0.13, 0.25, 0.60], projection="polar")
    th = np.radians(pt["th"])
    p.plot(th, pt["E_full"] * U, color="black", label=r"full wave, $xz$")
    p.plot(th, pt["E_dip"] * U, color=VERM, ls="--", label=r"dipole model, $xz$")
    p.plot(th, pt["H_full"] * U, color="0.55", lw=0.9, label=r"full wave, $yz$")
    p.plot(th, pt["H_dip"] * U, color=ORANGE, ls="--", lw=0.9, label=r"dipole model, $yz$")
    p.set_theta_zero_location("N")
    p.set_theta_direction(-1)
    p.set_thetagrids(np.arange(0, 360, 45), [r"$0^\circ$", r"$45^\circ$", r"$90^\circ$", r"$135^\circ$", "", r"$225^\circ$", r"$270^\circ$",
                                             r"$315^\circ$"])
    p.set_rmax(0.135)
    p.set_rticks([0.05, 0.10])
    p.set_rlabel_position(135)
    p.tick_params(labelsize=6.5, pad=0)
    p.grid(lw=0.4)
    p.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.13), ncol=2, columnspacing=1.0, handlelength=1.8,
             borderaxespad=0)
    fig.text(0.70, 0.17 + 0.74, "c", fontweight="bold", fontsize=9, ha="right", va="bottom")
    fig.text(0.86, 0.015, r"$\mathrm{d}\sigma_\mathrm{sca}/\mathrm{d}\Omega$ [$\mu$m$^2$/sr]", ha="center", va="bottom", fontsize=7)
    save(fig, "fig_errors")


def main():
    d = np.load(NOTE1 / "Data" / "si_data.npz")
    pt = np.load(HERE / "Data" / "si_pattern.npz")
    fig_forces(d)
    fig_errors(d, pt)
    print("written:", ", ".join(sorted(p.name for p in RES.glob("fig_*.pdf"))))


if __name__ == "__main__":
    main()
