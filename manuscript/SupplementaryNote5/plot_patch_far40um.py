"""Supplementary Note 5 (the Supplementary figure cited in the main text for "thrusters more than 40 um
from the patch supply up to 83% of what it receives from the rest of the sail, against a median of 4%
over the map"): how much of the light rescattered onto the patch of Fig. 4c (centre x = -R/2, radius
10 um, of the R = 50 um sail, thrusters tilted 30 deg inward, unpolarized beam) comes from thrusters more
than 40 um away, over (sail tilt beta, lattice constant d / lambda0) -- the axes of Fig. 4b, c.

Two measures, one panel each, both the mean of the two polarizations:
  energy fraction  f = sum_i Re(E_far,i . conj E_i) / sum_i |E_i|^2 over the patch thrusters, E the TOTAL
                   field at the thruster (the beam one of the sources, the thruster itself not), E_far the
                   part from the far thrusters. Additive (far + near + beam = 1) and not clipped: negative
                   where the far light cancels part of the rest, so its colour scale is diverging about 0.
  intensity share  per patch thruster |E_far . e|^2 / (|E_far . e|^2 + |E_near . e|^2) of the RESCATTERED
                   field along the polarization e (the beam not counted), averaged over the patch.

Reads   Data/fig4r50_far40um_share_l50r10_unpolcorr_theta30.npz   (data_generation/ describes how it was made)
Writes  Results/patch_far40um.pdf, .png
        Results/patch_far40um_numbers.txt
Run     python plot_patch_far40um.py          (no arguments; a few seconds)
Needs   numpy, matplotlib; the modules of ../Fig4 (plot_fig4, fig4_lib) and ../../simulation
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Fig4"))
import plot_fig4 as U  # noqa: E402  (configures the Fig. 4 library for the paper's sail)

F = U.F
THETA_DEG = U.THETA_DEG
FAR_CACHE = HERE / "Data" / f"fig4r50_far40um_share_l50r10_unpolcorr_theta{THETA_DEG:g}.npz"
OUT = HERE / "Results" / "patch_far40um"
PANELS = (("fen_far40", "RdBu_r", "Energy fraction from $>40~\\mu$m away [%]"),
          ("ishare_far40", "YlGnBu", "Rescattered light from $>40~\\mu$m away [%]"))
SIZE_CM = (12.0, 5.8)
Y_TICK_STEP = 0.1


def main():
    F.set_style()
    with np.load(FAR_CACHE) as z:
        keep = z["spacings_um"] >= F.D_MIN_UM - 1e-9
        d, b = z["spacings_um"][keep], z["tilts_deg"]
        if abs(float(z["patch"][0]) - F.PATCH_CENTRE_R) > 1e-12:
            raise ValueError(f"{FAR_CACHE.name} is another patch: {z['patch']}")
        rho = float(z["rho_um"])
        maps = {k: 100.0 * z[k][keep].astype(float) for k, _, _ in PANELS}
        n_far, n_patch = z["nsrc_far40"][keep], z["n_patch"][keep]
        chk = float(z["check_A"].max())
    ys = 1.0 / (F.BASE.wavelength * 1e6)
    dy = d * ys
    curves_um = F.anomaly_curves(d, b)
    curves = [(mn, dc * ys, bc) for mn, dc, bc in curves_um]
    spots = [(mn, ds * ys, bs) for mn, ds, bs in F.label_spots(curves_um, d, b)]

    W, H = SIZE_CM
    fig = F.new_fig(W, H)
    left, gap, bottom, top, cb_gap, cb_w, cb_room = 1.25, 1.55, 0.95, 0.6, 0.1, 0.13, 1.1
    w = (W - left - gap - 2 * (cb_gap + cb_w + cb_room)) / 2
    h = H - bottom - top
    for i, (key, cmap, label) in enumerate(PANELS):
        v = maps[key]
        x0 = left + i * (w + cb_gap + cb_w + cb_room + gap)
        ax = fig.add_axes([x0 / W, bottom / H, w / W, h / H])
        if key.startswith("fen"):
            vmax = np.abs(v).max()
            norm = Normalize(-vmax, vmax)
        else:
            norm = Normalize(0, 100)
        mesh = ax.pcolormesh(b, dy, v, shading="nearest", cmap=cmap, norm=norm, rasterized=True)
        for _, dc, bc in curves:
            ax.plot(bc, dc, color="0.15", lw=0.4, ls=(0, (3, 2)), alpha=0.75)
        for mn, ds, bs in spots:
            ax.text(bs, ds, F.order_label(mn), fontsize=4.6, color="0.1", ha="center", va="center",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.8})
        ax.set_xlim(b[0], b[-1])
        ax.set_ylim(dy[0], dy[-1])
        ax.set_xticks(np.arange(-15, 15.01, 5))
        ax.yaxis.set_major_locator(mticker.MultipleLocator(Y_TICK_STEP))
        ax.set_xlabel(r"Sail tilt $\beta$ [deg]")
        if i == 0:
            ax.set_ylabel(r"Spacing $d/\lambda_0$")
        else:
            ax.tick_params(labelleft=False)
        U._sin_axis(ax)
        cax = fig.add_axes([(x0 + w + cb_gap) / W, bottom / H, cb_w / W, h / H])
        cb = fig.colorbar(mesh, cax=cax)
        cb.ax.tick_params(width=0.5, length=2)
        cb.outline.set_linewidth(0.5)
        cb.set_label(label, labelpad=2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"), dpi=600)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    plt.close(fig)
    lines = [f"patch l50r10 (centre x = {F.PATCH_CENTRE_R:g} R, radius 10 um), R = 50 um, theta = {THETA_DEG:g} deg,"
             f" unpolarized; far = thrusters > {rho:g} um away; max |1 + sum r_g - f_E| / max |f_E| = {chk:.2e}",
             f"patch thrusters {n_patch.min()}..{n_patch.max()}; far sources per patch thruster (mean) "
             f"{n_far.min():.0f}..{n_far.max():.0f}"]
    for key, _, label in PANELS:
        v = maps[key]
        lines.append(f"{key}: range {v.min():.1f}..{v.max():.1f} %, median {np.median(v):.1f} %")
    txt = "\n".join(lines)
    print(txt)
    OUT.with_name(OUT.name + "_numbers.txt").write_text(txt + "\n", encoding="utf-8", newline="\n")
    print("wrote", OUT.with_suffix(".pdf").name, OUT.with_suffix(".png").name, OUT.name + "_numbers.txt")


if __name__ == "__main__":
    main()
