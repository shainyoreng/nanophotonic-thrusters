"""Figures of Supplementary Note 1 (dipole polarizabilities of the silicon disk).

Produces: Results/fig_geometry.pdf     the disk and the computational domain of the axisymmetric finite-element model
          Results/fig_convergence.pdf  deviation of the T-matrix from the reference: solver settings and independent methods
          Results/fig_spectrum.pdf     normalized polarizabilities and multipole-resolved scattering, 900-1300 nm
          (each also as .png for quick inspection)
Reads:    Data/si_data.npz, Data/si_data.json, Data/validation/T_fem3d_*.npy, Data/validation/ebcm_*.json,
          data_generation/bor_tmatrix.py (solver settings), data_generation/compute_tmatrix_data.py (geometry; parsed)
Writes:   Results/fig_*.pdf, Results/fig_*.png
Run:      python make_figures.py      (from any folder; a few seconds; NumPy and Matplotlib only)
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, Wedge  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tmatrix_tools as TT  # noqa: E402
from analyze_polarizabilities import parse_assignment  # noqa: E402
import bor_tmatrix as B  # noqa: E402  (made importable by tmatrix_tools; NGSolve is not needed for the settings)

DATA = HERE / "Data"
RES = HERE / "Results"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
# colourblind-safe (Okabe-Ito)
COL = dict(e_perp="#0072B2", e_par="#56B4E9", m_perp="#D55E00", m_par="#E69F00", grey="0.45", green="#009E73")
KEYS = ["e_perp", "e_par", "m_perp", "m_par"]
LAB = [r"$\tilde\alpha_{e\perp}$", r"$\tilde\alpha_{e\parallel}$", r"$\tilde\alpha_{m\perp}$", r"$\tilde\alpha_{m\parallel}$"]
LST = ["-", "--", "-", "--"]
WIDTH = 6.3          # inches (16 cm)
LAM0 = 1064.0


def panel(ax, letter, x=-0.02, y=1.03, **kw):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom", **kw)


def save(fig, name):
    RES.mkdir(exist_ok=True)
    fig.savefig(RES / (name + ".pdf"))
    fig.savefig(RES / (name + ".png"), dpi=300)
    plt.close(fig)


def fig_geometry(R, H):
    o = B.SETTINGS["reference"]
    Rc = float(np.hypot(R, H / 2))
    Rphys, Rout = Rc + o["gap"], Rc + o["gap"] + o["dpml"]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.7), gridspec_kw=dict(width_ratios=[1.0, 1.0]))
    a = ax[0]
    a.add_patch(Rectangle((-R, -H / 2), 2 * R, H, fc="0.85", ec="black", lw=0.8))
    a.plot([0, 0], [-H / 2 - 35, H / 2 + 25], color="black", ls="-.", lw=0.6)
    a.annotate("", xy=(0, H / 2 + 95), xytext=(0, H / 2 + 25), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black"))
    a.text(10, H / 2 + 78, r"$\hat{\mathbf{n}}$ (symmetry axis)", va="center")
    a.annotate("", xy=(R, -H / 2 - 28), xytext=(-R, -H / 2 - 28), arrowprops=dict(arrowstyle="<->", lw=0.7))
    a.text(0, -H / 2 - 40, r"$2r = %.1f$ nm" % (2 * R), ha="center", va="top")
    a.annotate("", xy=(R + 28, H / 2), xytext=(R + 28, -H / 2), arrowprops=dict(arrowstyle="<->", lw=0.7))
    a.text(R + 40, 0, r"$h = %.1f$ nm" % H, va="center", rotation=90)
    a.text(-R / 2, 28, "Si", ha="center", va="center", fontsize=9)
    # the two independent directions of the dipole response
    a.annotate("", xy=(95, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=COL["e_perp"]))
    a.text(100, -4, r"$\perp$", color=COL["e_perp"], va="center", fontsize=9)
    a.annotate("", xy=(0, 70), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.0, color=COL["m_perp"]))
    a.text(8, 58, r"$\parallel$", color=COL["m_perp"], va="center", fontsize=9)
    a.plot(0, 0, "o", color="black", ms=2.5)
    a.set_xlim(-R - 60, R + 110)
    a.set_ylim(-H / 2 - 80, H / 2 + 105)
    a.set_aspect("equal")
    a.axis("off")
    panel(a, "a", x=0.02, y=0.93)

    a = ax[1]
    a.add_patch(Wedge((0, 0), Rout, -90, 90, width=Rout - Rphys, fc="#cfe3f3", ec="black", lw=0.6))
    a.add_patch(Wedge((0, 0), Rphys, -90, 90, fc="white", ec="black", lw=0.6))
    a.add_patch(Rectangle((0, -H / 2), R, H, fc="0.6", ec="black", lw=0.6))
    a.plot([0, 0], [-Rout, Rout], color="black", ls="-.", lw=0.6)
    a.annotate("", xy=(Rout + 230, 0), xytext=(Rout + 20, 0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))
    a.text(Rout + 240, 0, r"$\rho$", va="center")
    a.annotate("", xy=(0, Rout + 230), xytext=(0, Rout + 20), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))
    a.text(40, Rout + 200, r"$z$", va="center")
    a.text(R + 25, 0, "Si", va="center", fontsize=7)
    a.text(0.47 * Rphys, 0.58 * Rphys, "vacuum", ha="center", va="center", fontsize=6.5, rotation=-40)
    a.text(0.72 * (Rphys + Rout) / 2, 0.72 * (Rphys + Rout) / 2, "PML", ha="center", va="center", rotation=-45)
    ang = np.radians(-52)
    a.annotate("", xy=(Rphys * np.cos(ang), Rphys * np.sin(ang)), xytext=(0, 0),
               arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkA=0, shrinkB=0))
    a.text(Rout + 60, -Rphys * 0.80, r"$%.0f$ nm" % Rphys, fontsize=7, ha="left", va="center")
    a.plot([0.75 * Rphys * np.cos(ang), Rout + 50], [0.75 * Rphys * np.sin(ang), -Rphys * 0.80], color="black", lw=0.4)
    ang = np.radians(-65)
    a.annotate("", xy=(Rout * np.cos(ang), Rout * np.sin(ang)), xytext=(Rphys * np.cos(ang), Rphys * np.sin(ang)),
               arrowprops=dict(arrowstyle="<->", lw=0.6, color="black", shrinkA=0, shrinkB=0))
    a.text((Rphys + Rout) / 2 * np.cos(ang) + 45, (Rphys + Rout) / 2 * np.sin(ang) + 25, r"$%.0f$ nm" % o["dpml"], fontsize=7)
    a.text(Rout * 0.78, Rout * 0.80, "perfect\nconductor", fontsize=7, ha="left", va="bottom")
    a.plot([Rout * 0.74, Rout * 0.76], [Rout * 0.675, Rout * 0.80], color="black", lw=0.5)
    a.set_xlim(-120, Rout + 420)
    a.set_ylim(-Rout - 60, Rout + 290)
    a.set_aspect("equal")
    a.axis("off")
    panel(a, "b", x=0.02, y=0.93)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "fig_geometry")


def fig_convergence(d, js):
    T = d["T_reference"]
    Tmax = float(np.abs(T).max())
    val = DATA / "validation"
    dT3 = {f: float(np.abs(np.load(val / ("T_fem3d_%s.npy" % f)) - T).max()) for f in ("fast", "accurate")}
    eb = {nr: js["dT_ebcm%d" % nr] for nr in (16, 20, 24, 28)}
    ebq = {}
    for f in sorted(val.glob("ebcm_*.json")):
        e = json.load(open(f))
        (eb if e["prec"] == "dbl" else ebq)[e["nrank"]] = e["dT"]
    rows = [("axisymmetric FEM, order 5", js["dT_accurate"], COL["e_perp"]),
            ("axisymmetric FEM, order 3", js["dT_fast"], COL["e_perp"]),
            ("3D FEM, fine", dT3["accurate"], COL["green"]),
            ("3D FEM, coarse", dT3["fast"], COL["green"]),
            ("EBCM, rank 48", eb[48], COL["m_perp"]),
            ("EBCM, rank 28", eb[28], COL["m_perp"]),
            ("EBCM, rank 16", eb[16], COL["m_perp"])]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.3), gridspec_kw=dict(width_ratios=[1.25, 1.0], wspace=0.32))
    a = ax[0]
    y = np.arange(len(rows))[::-1]
    for yy, (lab, v, c) in zip(y, rows):
        a.barh(yy, v / Tmax, color=c, height=0.62, left=1e-8)
        mant, expo = ("%.1e" % (v / Tmax)).split("e")
        a.text(v / Tmax * 1.35, yy, r"$%s\times10^{%d}$" % (mant, int(expo)), va="center", fontsize=7)
    a.set_yticks(y)
    a.set_yticklabels([r[0] for r in rows])
    a.set_xscale("log")
    a.set_xlim(1e-8, 0.3)
    a.set_xlabel(r"$\max|T-T_\mathrm{ref}|\,/\,\max|T_\mathrm{ref}|$")
    a.tick_params(axis="y", length=0)
    panel(a, "a", x=-0.52, y=1.0)
    a = ax[1]
    nr = np.array(sorted(n for n in eb if eb[n] / Tmax < 0.05))
    a.plot(nr, [eb[n] / Tmax for n in nr], "o-", color=COL["m_perp"], ms=3.5, label="double precision")
    nq = np.array(sorted(n for n in ebq if ebq[n] / Tmax < 0.05))
    a.plot(nq, [ebq[n] / Tmax for n in nq], "s", mfc="none", color="black", ms=6, label="quadruple precision")
    bad = sorted(n for n in set(eb) | set(ebq) if max(eb.get(n, 0), ebq.get(n, 0)) / Tmax >= 0.05)
    for n in bad:
        if n in eb:
            a.plot(n, eb[n] / Tmax, "x", color=COL["m_perp"], ms=5)
        if n in ebq:
            a.plot(n, ebq[n] / Tmax, "x", color="black", ms=5)
    if bad:
        a.text(bad[0] - 2.5, 0.27, "unstable", ha="right", va="center", fontsize=7)
    a.set_yscale("log")
    a.set_ylim(5e-4, 2)
    a.set_xlim(12, 68)
    a.set_xticks([16, 24, 32, 48, 64])
    a.set_xlabel("EBCM expansion rank")
    a.set_ylabel(r"$\max|T-T_\mathrm{ref}|\,/\,\max|T_\mathrm{ref}|$")
    a.legend(frameon=False, loc="upper left")
    panel(a, "b", x=-0.20, y=1.0)
    save(fig, "fig_convergence")


def fig_spectrum(d, R):
    lam, at, at0 = d["spec_lam"], d["spec_at"], d["at_reference"]
    cols = [COL[k] for k in KEYS]
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 4.5), gridspec_kw=dict(hspace=0.38, wspace=0.30))
    for part, a, yl in ((np.imag, ax[0, 0], r"$\mathrm{Im}\,\tilde\alpha$"), (np.real, ax[0, 1], r"$\mathrm{Re}\,\tilde\alpha$")):
        for i in range(4):
            a.plot(lam, part(at[:, i]), color=cols[i], ls=LST[i], label=LAB[i])
            a.plot(LAM0, part(at0[i]), "o", color=cols[i], ms=3.5, mec="black", mew=0.4)
        a.axvline(LAM0, color="black", lw=0.5, ls=":")
        a.set_xlim(lam[0], lam[-1])
        a.set_xlabel("vacuum wavelength [nm]")
        a.set_ylabel(yl)
    ax[0, 0].set_ylim(0, 1.05)
    ax[0, 0].axhline(1, color="0.6", lw=0.5)
    ax[0, 1].axhline(0, color="0.6", lw=0.5)
    ax[0, 1].set_ylim(-0.56, 0.56)
    hh, ll = ax[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.965), handlelength=2.4, columnspacing=2.0,
               fontsize=8)
    ax[0, 0].text(LAM0 - 6, 0.04, "1064 nm", fontsize=7, ha="right")
    panel(ax[0, 0], "a", x=-0.13)
    panel(ax[0, 1], "b", x=-0.15)

    a = ax[1, 0]
    t = np.linspace(0, 2 * np.pi, 400)
    a.plot(0.5 * np.cos(t), 0.5 + 0.5 * np.sin(t), color="0.6", lw=0.8)
    for i in range(4):
        a.plot(at[:, i].real, at[:, i].imag, color=cols[i], ls=LST[i], lw=1.0)
        a.plot(at0[i].real, at0[i].imag, "o", color=cols[i], ms=4, mec="black", mew=0.4, zorder=5)
    a.plot(0, 1, "+", color="black", ms=6)
    a.text(0.04, 1.03, r"resonance, $\tilde\alpha=\mathrm{i}$", fontsize=7)
    a.text(0.0, 0.50, "lossless\ndipole", fontsize=7, color="0.4", ha="center", va="center")
    a.set_aspect("equal")
    a.set_xlim(-0.80, 0.80)
    a.set_ylim(-0.05, 1.15)
    a.set_xlabel(r"$\mathrm{Re}\,\tilde\alpha$")
    a.set_ylabel(r"$\mathrm{Im}\,\tilde\alpha$")
    panel(a, "c", x=-0.13)

    a = ax[1, 1]
    U = 1e-6
    a.plot(lam, d["spec_sca"] * U, color="black", lw=1.8, label="total")
    a.plot(lam, d["spec_part_E1"] * U, color=COL["e_perp"], label="electric dipole")
    a.plot(lam, d["spec_part_M1"] * U, color=COL["m_perp"], label="magnetic dipole")
    a.plot(lam, (d["spec_part_E2"] + d["spec_part_M2"]) * U, color=COL["green"], ls="--", label="quadrupoles")
    a.axvline(LAM0, color="black", lw=0.5, ls=":")
    a.set_xlim(lam[0], lam[-1])
    a.set_ylim(0, 1.25)
    a.set_xlabel("vacuum wavelength [nm]")
    a.set_ylabel(r"$\sigma_\mathrm{sca}$ [$\mu$m$^2$]")
    a.legend(frameon=False, ncol=1, loc="upper right", handlelength=2.0)
    panel(a, "d", x=-0.15)
    save(fig, "fig_spectrum")


def main():
    d = np.load(DATA / "si_data.npz")
    js = json.load(open(DATA / "si_data.json"))
    gen = HERE / "data_generation" / "compute_tmatrix_data.py"
    R = float(ast.literal_eval(parse_assignment(gen, "R_CYL")))
    H = float(ast.literal_eval(parse_assignment(gen, "H_CYL")))
    fig_geometry(R, H)
    fig_convergence(d, js)
    fig_spectrum(d, R)
    print("written:", ", ".join(sorted(p.name for p in RES.glob("fig_*.pdf"))))


if __name__ == "__main__":
    main()
