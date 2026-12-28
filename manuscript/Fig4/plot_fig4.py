"""Fig. 4 of the paper ("Tilt-induced response disparity"): the whole figure, from the data in Data/.

The sail: radius R = 50 um, thrusters on a square lattice of lattice constant d, each tilted 30 deg toward
the centre, in a collimated Gaussian beam (w0 = 300 um, lambda0 = 1064 nm), unpolarized: every quantity is
the mean of two coupled-dipole solves, E along x and E along y (the two halves of an unpolarized beam are
mutually incoherent, so forces, torques and intensities add). The sail is tilted by beta about +y, which
lowers +x. Nothing is solved here: the script only reads the five caches of Data/ (README.md describes
them and data_generation/ holds the scripts that made them).

  a  torque per unit tilt per thruster, (1/N) d tau_y / d beta at beta = 0, against d / lambda0, with
     coupling and without (the latter scaled by a power of ten); circles at panel e's two lattices
  b  torque per thruster, tau_y / N, over (beta, d / lambda0), with the Rayleigh anomalies of the tilted
     lattice (dashed)
  c  field on the patch (radius 10 um, centred at (-R/2, 0)): the mean over its thrusters of
     |E.e / E_inc.e|, e the incident polarization; the bands mark the windows in which the (-2, 0) and
     (2, 0) anomalies are compared (fig4_lib.line_factor); the sail with the patch as an inset
  d  sensitivity of the rescattered field to the lattice constant, |d(E_sca.e)/dd| / |E_inc.e| in % per
     nm, averaged over the thrusters of each column x = const, on and away from the anomalies (the
     cases are the dots of panel c)
  e  change of the push on every thruster for a 0.5 deg sail tilt, at d = 2.09 um (restoring) and
     2.12 um (anti-restoring)

Reads   Data/halftorque_unpolcorr_disk_R50um_w300um_theta30_a1.7-2.7_n401_b-15-15_n601.npz        (a, b)
        Data/halftorque_unpolcorr_unc_disk_R50um_w300um_theta30_a1.7-2.7_n401_b-15-15_n601.npz    (a)
        Data/fig4r50_patch_response_unpolcorr_R50um_w300um_theta30_a1.7-2.7_n401.npz              (c)
        Data/fig4r50_dsens_unpolcorr_theta30.npz                                                  (d)
        Data/fig4r50_sails_unpolcorr_R50um_w300um_theta30.npz                                     (e, inset)
Writes  Results/fig4_abc.pdf, fig4_d.pdf, fig4_e.pdf   the panels (matplotlib)
        Results/fig4.tex                               the TikZ file that assembles them and letters them
        Results/fig4.pdf, fig4.png                     the figure and a 200 dpi preview
Run     python plot_fig4.py          (no arguments; about 10 s)
Needs   numpy, matplotlib; pdflatex with the standalone and tikz packages (newtxtext/newtxmath, else
        mathptmx); pdftoppm (poppler) for the preview; the fonts Times New Roman or STIX
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.legend_handler import HandlerBase  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig4_lib as F  # noqa: E402

THETA_DEG = F.THETA_DEG               # the thrusters' inward tilt [deg]
OUT_DIR = HERE / "Results"
STEM = "fig4"

# ---- layout [cm], TikZ canvas (y up); panels span x = 0 .. FIG_W, letters 0.25 cm left of a panel ----
# Two rows: the top one, taller, holds the three panels sharing the lattice-constant axis (a stiffness,
# b torque map, c field on the patch, with the sail as an unlettered inset); the bottom one the
# sensitivity profiles (d) and the two push-change maps (e).
FIG_W = 15.0
ROW1_H, ROW_GAP, ROW2_H = 7.8, 0.05, 3.95      # the top row about 65% of the figure's height
TOP_Y = ROW1_H + ROW_GAP + ROW2_H
ABC_BOX = (0.0, TOP_Y, FIG_W, ROW1_H)
D_W = 6.3                                    # panel d's box width
E_W = FIG_W - D_W - 0.2
ROW2_LIFT = 1.1                                 # the bottom row raised into the top row's bottom margin [cm]
D_BOX = (0.0, ROW2_H + ROW2_LIFT, D_W, ROW2_H)
E_BOX = (FIG_W - E_W, ROW2_H + ROW2_LIFT, E_W, ROW2_H)
D_AXES_BOTTOM_CM = 0.86 + 0.2                 # panel d's axes bottom above its figure's edge [cm]
D_AXES_H_CM = ROW2_H - D_AXES_BOTTOM_CM - 0.65   # ... and height; panel e's maps match both
# top row, inside ABC_BOX: left margin (a's y label and ticks), gap after a, the slim colour bars
# (gap, width) and the room right of each for its ticks and label; band above the axes (the sin beta
# axis and the titles), x labels below
ROW1_LEFT, ROW1_GAP_A, CB_GAP, CB_W = 1.35, 0.35, 0.08, 0.12
CB_ROOM = {"b": 1.15, "c": 1.0}
A_W_FRACTION = 0.72                   # a's width over a map's
ROW1_TOP, ROW1_BOTTOM, ROW1_EXTRA = 1.05, 2.6, 0.0
LETTER_LIFT = 0.12                   # top row: letters (and their titles) raised by this [cm]
XLABEL_BASELINE_CM = 0.86            # the x labels' baseline below the axes [cm]
TITLE_FS, LETTER_DX = 7.0, 0.42       # titles: font size, offset right of the panel letter [cm]
TITLE_TOP = 0.82                      # titles' top and panel letters' top, above the axes [cm] (over the sin beta axis)
SIN_TICKS = (-0.2, -0.1, 0.0, 0.1, 0.2)   # the maps' top axis, sin beta
Y_TICK_STEP = 0.1                     # a, b, c: a tick every this much of d / lambda0
INSET_CM = 1.5                        # the sail inset's diameter (above c, in the title band)
INSET_SHIFT = (0.45, 0.6)              # ... left of the colour-bar column's right edge, below the axes [cm]
# d: the cases, (sail tilt [deg], lattice constant [um], the order (m, 0) grazing there, colour): on the
# (-2, 0) anomaly (the analytic lattice constant at that tilt, on the scan's 2.5 nm grid) and on the
# (2, 0) anomaly, whose wave runs the other way, toward +x; each is also a dot on c
BU_ON = ((6.15, 2.3825, (-2, 0), "#7FBF7B"), (-3.65, 2.0000, (-2, 0), "#1B7837"),
         (3.65, 2.0000, (2, 0), "#762A83"), (-6.15, 2.3825, (2, 0), "#B48FC2"))
# away from the anomalies: d = 2.15 lambda0 (0.07 um above the (1, 2) anomaly) at sin beta = 0.2 (dark
# grey), and d = 2.25 um = 2.115 lambda0 at beta = 0, midway between the (+-2, 0) and (2, +-1) anomalies
# (0.12 um from each; light grey)
BU_OFF = ((11.55, 2.2875, (-2, 0), "0.45"), (0.0, 2.2500, (-2, 0), "0.72"))
DSENS_CACHE = F.DATA_DIR / "fig4r50_dsens_unpolcorr_theta30.npz"  # data_generation/lattice_sensitivity.py:
                                     # the exact d/dd of the coupled-dipole solution, thruster set fixed
DSENS_UNIT = ("% / nm", 1e-7)        # panel d's unit for the derivative (stored in 1/m): its label and the
                                     # factor from 1/m (1/um: ("$\\mu$m$^{-1}$", 1e-6))
RA_LABEL_LIFT = 0.03                  # d: the anomaly labels' height above their lines [d / lambda0]


# ---- panel e: push change ------------------------------------------------------------------------------

def panel_e(data: dict, verdicts, path: Path) -> dict:
    R_um = F.R_UM
    lim = F.C_LIMIT_FRACTION_OF_R * R_um
    maps = {ds: data["sails"][ds]["push_change"] for ds in F.SAILS_UM}
    vmax = float(np.percentile(np.abs(np.concatenate(list(maps.values()))), F.CLIP_PERCENTILE))
    norm = Normalize(-vmax, vmax)
    w_cm, h_cm = E_BOX[2:]
    fig = F.new_fig(w_cm, h_cm)
    left, gap, cb_gap, cb_w, cb_text = 1.08, 0.1, 0.12, 0.16, 1.02
    LOWERED_ROW_CM = 0.32
    top_cm, bottom_cm = 0.3, D_AXES_BOTTOM_CM          # the maps' bottom level with panel d's axes
    map_cm = min((w_cm - left - gap - cb_gap - cb_w - cb_text) / 2, h_cm - top_cm - LOWERED_ROW_CM - bottom_cm,
                 D_AXES_H_CM)                            # ... and as tall as them, x and y to one scale
    map_bottom = bottom_cm / h_cm
    axes = [fig.add_axes([left / w_cm, map_bottom, map_cm / w_cm, map_cm / h_cm]),
            fig.add_axes([(left + map_cm + gap) / w_cm, map_bottom, map_cm / w_cm, map_cm / h_cm])]
    pt_per_um = map_cm / (2 * lim) * 72 / 2.54
    for k, (ax, ds) in enumerate(zip(axes, F.SAILS_UM)):
        pos = data["sails"][ds]["pos"] * 1e6
        sc = ax.scatter(pos[:, 0], pos[:, 1], c=maps[ds], cmap="RdBu_r", norm=norm, marker="s",
                        s=(1.06 * ds * pt_per_um) ** 2, linewidths=0, zorder=2, rasterized=True)
        ax.add_patch(Circle((0, 0), R_um, fill=False, ec="0.5", lw=0.45, ls=(0, (3, 2)), zorder=1))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([-40, 0, 40])
        ax.set_yticks([-40, 0, 40])
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel(r"$x$ [$\mu$m]", fontsize=7.5)
        y_row = 1.0 + 0.5 * LOWERED_ROW_CM / map_cm
        ax.annotate("", xy=(1.0, y_row), xytext=(0.66, y_row), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", lw=0.7,
                                    color="black", shrinkA=0, shrinkB=0))
        ax.text(0.63, y_row, "lowered", transform=ax.transAxes, ha="right", va="center", fontsize=7)
        ax.text(0.03, 0.97, f"$d={ds:.2f}~\\mu$m", transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
                zorder=3, bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.8})
        if k > 0:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(r"$y$ [$\mu$m]", fontsize=7.5, labelpad=1.0)
    cax = fig.add_axes([(left + 2 * map_cm + gap + cb_gap) / w_cm, map_bottom, cb_w / w_cm, map_cm / h_cm])
    cb = fig.colorbar(sc, cax=cax, orientation="vertical", ticks=[-vmax, 0, vmax])
    cb.ax.set_yticklabels([f"$-${vmax:.0f}", "0", f"+{vmax:.0f}"])
    cb.ax.tick_params(labelsize=7.5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("push change [%]", fontsize=7.5, labelpad=2)
    fig.canvas.draw()
    titles = []
    for ax, ds, verdict in zip(axes, F.SAILS_UM, verdicts):
        box = ax.get_position()
        titles.append(((box.x0 + box.x1) / 2, box.y1 + LOWERED_ROW_CM / h_cm, verdict, ds))
    fig.savefig(path, transparent=True, dpi=600)
    plt.close(fig)
    return {"vmax": vmax, "titles": titles}



# ---- top row: a, b, c ----------------------------------------------------------------------------------

def _map(fig, rect, W, H, x, y, v, norm, cmap, curves, spots, cb_label, cb_ticks=None, cb_fmt=None):
    x0, y0, w, h = rect
    ax = fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    mesh = ax.pcolormesh(x, y, v, shading="nearest", cmap=cmap, norm=norm, rasterized=True)
    for _, dc, bc in curves:
        ax.plot(bc, dc, color="0.15", lw=0.4, ls=(0, (3, 2)), alpha=0.75)
    for mn, ds, bs in spots:
        ax.text(bs, ds, F.order_label(mn), fontsize=4.6, color="0.1", ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.8})
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.yaxis.set_major_locator(mticker.MultipleLocator(Y_TICK_STEP))
    ax.set_xticks(np.arange(-15, 15.01, 5))
    ax.set_xlabel(r"Sail tilt $\beta$ [deg]")
    ax.tick_params(labelleft=False)
    extend = {(False, False): "neither", (True, False): "min", (False, True): "max", (True, True): "both"}[
        (bool(v.min() < norm.vmin), bool(v.max() > norm.vmax))]
    cax = fig.add_axes([(x0 + w + CB_GAP) / W, y0 / H, CB_W / W, h / H])
    cb = fig.colorbar(mesh, cax=cax, extend=extend, **({"ticks": cb_ticks} if cb_ticks is not None else {}))
    cb.ax.tick_params(labelsize=6.5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    if cb_fmt is not None:
        cb.ax.yaxis.set_major_formatter(cb_fmt)
        cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.set_label(cb_label, fontsize=7, labelpad=2, linespacing=1.1)
    return ax


def _sin_axis(ax) -> None:
    """sin beta along the top of a tilt map (the same data; the Rayleigh anomalies are lines in sin beta)."""
    sec = ax.secondary_xaxis("top", functions=(lambda b_: np.sin(np.radians(b_)),
                                               lambda s_: np.degrees(np.arcsin(np.clip(s_, -1.0, 1.0)))))
    sec.set_xticks(list(SIN_TICKS))
    sec.set_xticklabels([f"{t:g}" for t in SIN_TICKS])
    sec.tick_params(labelsize=6.5, width=0.5, length=2, pad=1.5)
    sec.set_xlabel(r"$\sin\beta$", fontsize=7, labelpad=1.5)


def sail_inset(fig, rect, pos_um, R_um) -> None:
    """The sail from above, small: every thruster a dot at its real position, the patch of panel c and
    the sail's diameter along x (dash-dot)."""
    ax = fig.add_axes(rect)
    ax.set_aspect("equal")
    ax.axis("off")
    pad = 1.12
    ax.set_xlim(-pad * R_um, pad * R_um)
    ax.set_ylim(-pad * R_um, pad * R_um)
    ax.add_patch(Circle((0, 0), R_um, fc="white", ec="0.35", lw=0.5, zorder=1))
    ax.scatter(pos_um[:, 0], pos_um[:, 1], s=0.12, c="#2e5f8f", linewidths=0, zorder=2, rasterized=True)
    xc, pr = F.PATCH_CENTRE_R * R_um, F.PATCH_RADIUS_UM
    ax.add_patch(Circle((xc, 0), pr, fc="0.15", ec="black", lw=0.7, alpha=0.3, zorder=3))
    ax.add_patch(Circle((xc, 0), pr, fill=False, ec="black", lw=0.7, zorder=3.5))
    ax.plot([-pad * R_um, pad * R_um], [0, 0], color="0.2", lw=0.6, ls=(0, (4, 1.2, 1, 1.2)), zorder=2.5)
    ax.text(0.36 * R_um, 0.07 * R_um, "sail diameter", fontsize=4.4, ha="center", va="bottom", zorder=4)
    ax.text(xc, -pr - 0.06 * R_um, "patch", fontsize=5.2, ha="center", va="top", zorder=4)


def top_row(data: dict, path: Path) -> dict:
    """a: the tilt stiffness per thruster against the lattice constant; b: the torque per thruster; c: the
    field on the patch, with the sail as an inset. The three share the lattice-constant axis; the maps
    carry sin beta on top."""
    W, H = ABC_BOX[2:]
    fig = F.new_fig(W, H)
    d, b = data["d"], data["b"]
    N = data["n_particles"].astype(float)
    tau_c, tau_u = data["tau_c"] / N[:, None], data["tau_u"] / N[:, None]
    ys = 1.0 / (F.BASE.wavelength * 1e6)                   # spacing axis in d / lambda0
    dy = d * ys
    curves_um = F.anomaly_curves(d, b)
    spots_um = F.label_spots(curves_um, d, b)
    curves = [(mn, dc * ys, bc) for mn, dc, bc in curves_um]
    spots = [(mn, ds * ys, bs) for mn, ds, bs in spots_um]
    w = (W - ROW1_LEFT - ROW1_GAP_A - 2 * (CB_GAP + CB_W) - sum(CB_ROOM.values())) / (2 + A_W_FRACTION)
    w_a = A_W_FRACTION * w
    h = H - ROW1_TOP - ROW1_BOTTOM - ROW1_EXTRA
    y0 = ROW1_BOTTOM + ROW1_EXTRA
    xs = {"a": ROW1_LEFT}
    xs["b"] = xs["a"] + w_a + ROW1_GAP_A
    xs["c"] = xs["b"] + w + CB_GAP + CB_W + CB_ROOM["b"]
    info = {"rects": {k: (x, y0, (w_a if k == "a" else w), h) for k, x in xs.items()}, "W": W, "H": H}

    # a: the tilt stiffness per thruster
    S_c, S_u = F.stiffness(tau_c, b), F.stiffness(tau_u, b)
    unc_scale = 10.0 ** round(math.log10(np.abs(S_c).max() / np.abs(S_u).max()))
    exp_s = int(math.floor(math.log10(np.abs(S_c).max())))
    axs = fig.add_axes([xs["a"] / W, y0 / H, w_a / W, h / H])
    axs.plot(S_c / 10 ** exp_s, dy, color="#1F5FA8", lw=0.7, label="coupled")
    axs.plot(unc_scale * S_u / 10 ** exp_s, dy, color=F.UNC_COLOUR, lw=1.0, label=f"uncoupled $\\times${unc_scale:g}")
    axs.axvline(0, color="0.6", lw=0.5)
    for ds in F.SAILS_UM:
        k = int(np.argmin(np.abs(d - ds)))
        axs.plot(S_c[k] / 10 ** exp_s, dy[k], "o", ms=3.2, mfc="white", mec="black", mew=0.7, zorder=5)
    axs.set_ylim(dy[0], dy[-1])
    axs.yaxis.set_major_locator(mticker.MultipleLocator(Y_TICK_STEP))
    axs.set_ylabel(r"Spacing $d/\lambda_0$")
    tr = blended_transform_factory(axs.transAxes, axs.transData)
    for dz, lab in F._ra_groups_at_zero(float(d[0]), float(d[-1])):
        axs.axhline(dz * ys, color="0.15", lw=0.45, ls=(0, (3, 2)), alpha=0.8, zorder=1)
        # lifted a little off the line: the circle marking e's anti-restoring spacing sits just below 2 lambda0
        axs.text(0.985, dz * ys + RA_LABEL_LIFT, lab.replace(", (", "\n("), transform=tr, fontsize=4.8, ha="right",
                 va="bottom", multialignment="right", linespacing=1.0, zorder=6,
                 bbox={"boxstyle": "round,pad=0.06", "fc": "white", "ec": "none", "alpha": 0.8})
    L = 1.12 * max(np.abs(S_c).max(), np.abs(unc_scale * S_u).max()) / 10 ** exp_s
    axs.set_xlim(-L, L)
    axs.axvspan(-L, 0.0, color=F.RESTORING_SHADE, lw=0, zorder=0)
    # restoring / anti-restoring inside the frame, along its bottom edge (each over its own half)
    for xa, ha, txt, fc in ((0.03, "left", r"$\leftarrow$ restoring", F.RESTORING_SHADE),
                            (0.97, "right", r"anti-restoring $\rightarrow$", "white")):
        axs.text(xa, 0.025, txt, transform=axs.transAxes, fontsize=5.8, ha=ha, va="bottom", zorder=7,
                 bbox={"boxstyle": "round,pad=0.12", "fc": fc, "ec": "none", "alpha": 0.95})
    axs.set_xlabel(f"$\\frac{{1}}{{N}}\\partial\\tau/\\partial\\beta$ [$10^{{{exp_s}}}$ N m/rad]")
    axs.xaxis.set_major_locator(mticker.MaxNLocator(3))
    axs.legend(loc="upper right", fontsize=5.8, frameon=False, handlelength=1.0, handletextpad=0.35,
               borderpad=0.2, labelspacing=0.15, borderaxespad=0.25)

    # b: torque per thruster
    norm, _, exp, fmt = F._torque_scale(tau_c)
    axe = _map(fig, info["rects"]["b"], W, H, b, dy, tau_c, norm, "RdBu_r", curves, spots,
               f"$\\tau/N$ [$10^{{{exp}}}$ N m]", cb_fmt=fmt)
    # c: field on the left patch, with the comparison windows
    v = data["patch"]
    a_ = float(np.percentile(np.abs(v - 1.0), F.PATCH_CLIP_PERCENTILE))
    step = 0.2 if a_ >= 0.3 else 0.1
    ticks = list(np.round(np.arange(1.0 - step * math.floor(a_ / step), 1.0 + step * math.floor(a_ / step) + 1e-9, step), 2))
    axf = _map(fig, info["rects"]["c"], W, H, b, dy, v, Normalize(1 - a_, 1 + a_), "RdBu_r", curves, spots,
               F.PATCH_LABELS[F.PATCH_QUANTITY][0], cb_ticks=ticks,
               cb_fmt=mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    lf = F.line_factor(v, d, b, m=F.M_CENTRE)
    for (mn, use), colour in zip((((F.M_CENTRE, 0), lf["ok"]), ((-F.M_CENTRE, 0), lf["ok"][::-1])),
                                 F.LINE_BAND_COLOURS):
        dl = F.anomaly_d(mn, b)
        axf.fill_between(b, (dl - lf["window_um"]) * ys, (dl + lf["window_um"]) * ys, where=use, color=colour,
                         alpha=F.LINE_BAND_ALPHA, lw=0, zorder=1.5)
    for a_x in (axe, axf):
        _sin_axis(a_x)
    # the cases of d as dots on c
    for bt, dd, _, c in (*BU_ON, *BU_OFF):
        axf.plot(bt, dd * ys, "o", ms=3.0, mfc=c, mec="white", mew=0.5, zorder=8)
    # the sail inset where it covers nothing: under c, in the colour bar's column
    sail = data["sails"][F.SAILS_UM[0]]
    sail_inset(fig, [(xs["c"] + w + CB_GAP + CB_W + CB_ROOM["c"] - INSET_CM - INSET_SHIFT[0]) / W,
                     (y0 - INSET_CM - INSET_SHIFT[1]) / H, INSET_CM / W, INSET_CM / H], sail["pos"] * 1e6, F.R_UM)
    # the three x labels on one baseline, a fixed distance under the axes
    for a_x in (axs, axe, axf):
        a_x.xaxis.label.set_va("baseline")
        a_x.xaxis.set_label_coords(0.5, -XLABEL_BASELINE_CM / h)
    # titles, left-aligned after each panel letter (the letters are drawn by the TikZ file)
    for key, title in (("b", r"Torque per thruster, $\tau/N$"), ("c", "Field on the patch")):
        x0 = xs[key]
        fig.text((x0 + LETTER_DX) / W, (y0 + h + TITLE_TOP + LETTER_LIFT) / H, title, fontsize=TITLE_FS, ha="left",
                 va="top", linespacing=1.15)
    fig.patch.set_alpha(0.0)
    fig.savefig(path, dpi=600, transparent=True)
    plt.close(fig)
    info.update({"y_range": (float(dy[0]), float(dy[-1])), "unc_scale": unc_scale})
    return info



# ---- panel d: sensitivity of the rescattered field to the lattice constant ------------------------------

class _StackedLines(HandlerBase):
    """A legend handle showing a tuple of lines one above the other (the two tilt signs of one anomaly)."""

    def create_artists(self, legend, orig, xdescent, ydescent, width, height, fontsize, trans):
        n = len(orig)
        out = []
        centre = (height - ydescent) / 2      # where HandlerLine2D puts a single line
        for i, line in enumerate(orig):
            y = centre + ((n - 1) / 2 - i) * min(0.42, 0.62 / max(n - 1, 1)) * height
            art = Line2D([xdescent, xdescent + width], [y, y], color=line.get_color(), lw=line.get_linewidth(),
                         ls=line.get_linestyle())
            art.set_transform(trans)
            out.append(art)
        return out



def _dsens_curve(z, beta: float, d_um: float, key: str = "dsE"):
    """Per column x of the sail [um]: the mean over its thrusters of |dE_sca,i/dd . e| / |E_inc(r_i) . e|
    [DSENS_UNIT], the exact derivative of the coupled-dipole solution with respect to the lattice constant
    at a fixed set of thrusters (data_generation/lattice_sensitivity.py; key "fd5nm"/"fd2.5nm": its
    fixed-set central difference, for the convergence record). Unpolarized as the push-change maps: the
    mean of the two polarizations' values."""
    pos = z[f"d{d_um:.4f}_fa0_pos"] * 1e6
    s = np.mean([np.abs(z[f"d{d_um:.4f}_fa{int(fa)}_b{beta:+.2f}_{key}"]) for fa in z["angles"]], axis=0) * DSENS_UNIT[1]
    x = np.round(pos[:, 0], 6)
    cols = np.unique(x)
    return cols, np.array([s[x == c].mean() for c in cols])



def panel_d(path: Path) -> dict:
    w_cm, h_cm = D_BOX[2:]
    fig = F.new_fig(w_cm, h_cm)
    left, right, bottom = 1.45, 0.25, D_AXES_BOTTOM_CM
    h = D_AXES_H_CM
    ax = fig.add_axes([left / w_cm, bottom / h_cm, (w_cm - left - right) / w_cm, h / h_cm])
    with np.load(DSENS_CACHE) as z:
        on = [(bt, dd, m, c, *_dsens_curve(z, bt, dd)) for bt, dd, m, c in BU_ON]
        off = [(bt, dd, m, c, *_dsens_curve(z, bt, dd)) for bt, dd, m, c in BU_OFF]
    R = F.R_UM
    xc = F.PATCH_CENTRE_R * R
    lines = {}       # one legend entry per anomaly, its two tilt signs' lines side by side
    for bt, dd, mn, c, x, a in on:
        (ln,) = ax.plot(x, a, color=c, lw=0.8)
        lines.setdefault(tuple(mn), []).append(ln)
    off_lines = []
    for bt, dd, mn, c, x, a in off:
        (ln,) = ax.plot(x, a, color=c, lw=0.8)
        off_lines.append(ln)
    handles = [tuple(lines[(-2, 0)]), tuple(lines[(2, 0)]), off_lines[0] if len(off_lines) == 1 else tuple(off_lines)]
    labels = ["on RA $(-2,0)$", "on RA $(2,0)$", "away from RAs"]
    ax.set_xlim(-R, R)
    ax.set_ylim(0, 1.2 * max(a.max() for *_, a in on))
    ax.set_xticks([-50, -25, 0, 25, 50])
    # the patch of panel c (centre x = PATCH_CENTRE_R R, radius PATCH_RADIUS_UM): its range of x, shaded
    pr = F.PATCH_RADIUS_UM
    ax.axvspan(xc - pr, xc + pr, color="0.92", lw=0, zorder=0)
    ax.text(xc, 0.80, "patch", transform=blended_transform_factory(ax.transData, ax.transAxes),
            fontsize=5.5, color="0.35", ha="center", va="center", zorder=1)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(10 * DSENS_UNIT[1] / 1e-6))
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel("Field change\nper nm of $d$ [%]")
    ax.xaxis.label.set_va("baseline")
    ax.xaxis.set_label_coords(0.5, -XLABEL_BASELINE_CM / h)
    ax.legend(handles, labels, loc="upper left", ncol=3, columnspacing=0.55, fontsize=5.5, frameon=False,
              handlelength=1.2, handletextpad=0.3, borderpad=0.15, labelspacing=0.2, borderaxespad=0.2,
              handler_map={tuple: _StackedLines()}, handleheight=1.9)
    fig.text((left + (w_cm - left - right) / 2) / w_cm, (bottom + h + 0.3 + LETTER_LIFT) / h_cm,
             "Sensitivity of the optical response to $d$",
             fontsize=TITLE_FS, ha="center", va="top")      # centred over the axes
    fig.savefig(path, transparent=True)
    plt.close(fig)
    return {"axes_top": bottom + h, "letter_y": bottom + h + 0.3 + LETTER_LIFT + 0.2}


# ---- the TikZ file ----------------------------------------------------------------------------------------

TIKZ = r"""% ============================================================================
%  Figure 4 (R = 50 um sail, per thruster, unpolarized). Panels: a stiffness, b torque map, c field on
%  the patch (sail inset), d sensitivity of the field to the lattice constant, e push change.
%  GENERATED by plot_fig4.py -- edit there.
% ============================================================================
\documentclass[tikz,border=0pt]{standalone}
\usepackage{amsmath,amssymb,bm,graphicx}
\IfFileExists{newtxtext.sty}{\usepackage{newtxtext,newtxmath}}{\usepackage{mathptmx}}
\tikzset{lab/.style={font=\footnotesize}, panel/.style={font=\small\bfseries,anchor=north west,text height=1.6ex,text depth=0pt}}
\begin{document}
\begin{tikzpicture}
\node[anchor=north west,inner sep=0] at (@@ABC_NW@@) {\includegraphics{@@STEM@@_abc.pdf}};
@@TOP_LETTERS@@
\node[anchor=north west,inner sep=0] at (@@D_NW@@) {\includegraphics{@@STEM@@_d.pdf}};
\node[panel] at (@@D_LET@@) {d};
\node[anchor=north west,inner sep=0] at (@@E_NW@@) {\includegraphics{@@STEM@@_e.pdf}};
\node[panel] at (@@E_LET@@) {e};
@@E_TITLES@@
\end{tikzpicture}
\end{document}
"""


def write_tikz(path: Path, e_info: dict, row: dict, d_info: dict) -> None:
    def canvas(box, fx, fy):
        x, y, w, h = box
        return x + fx * w, y - (1 - fy) * h
    e_titles = "\n".join(
        f"\\node[lab,anchor=south,align=center,fill=white,inner sep=1pt] at "
        f"({canvas(E_BOX, xc, yt)[0]:.3f},{canvas(E_BOX, xc, yt)[1] + 0.05:.3f}) "
        f"{{{name}}};" for xc, yt, name, d_map in e_info["titles"])
    # top-row letters at each panel's top-left: the first at the figure's left edge (its y label is
    # there), the maps at their axes' left edge, level with the titles
    mx, mtop = ABC_BOX[0], ABC_BOX[1]
    H_maps = row["H"]
    letters = []
    for key, (x0, y0, w, h) in row["rects"].items():
        lx_ = (ABC_BOX[0] + 0.35) if key == "a" else (mx + x0 - 0.02)
        ly_ = mtop - H_maps + y0 + h + TITLE_TOP + 0.20 + LETTER_LIFT
        letters.append(f"\\node[panel] at ({lx_:.3f},{ly_:.3f}) {{{key}}};")
    # the bottom row's letters level with each other, at panel d's title height
    ly_bottom = D_BOX[1] - D_BOX[3] + d_info["letter_y"]
    rep = {
        "@@ABC_NW@@": f"{ABC_BOX[0]:g},{ABC_BOX[1]:g}", "@@STEM@@": STEM, "@@TOP_LETTERS@@": "\n".join(letters),
        "@@D_NW@@": f"{D_BOX[0]:g},{D_BOX[1]:g}", "@@D_LET@@": f"{D_BOX[0] + 0.35:g},{ly_bottom:.3f}",
        "@@E_NW@@": f"{E_BOX[0]:g},{E_BOX[1]:g}", "@@E_LET@@": f"{E_BOX[0] + 0.1:g},{ly_bottom:.3f}",
        "@@E_TITLES@@": e_titles,
    }
    text = TIKZ
    for k, v in rep.items():
        text = text.replace(k, v)
    assert "@@" not in text, "unfilled placeholder in the TikZ template"
    path.write_text(text, encoding="utf-8", newline="\n")


def main():
    F.set_style()
    data = F.load()
    verdicts = ["restoring" if float(data["sails"][ds]["tau_c"]) < 0 else "anti-restoring" for ds in F.SAILS_UM]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e_info = panel_e(data, verdicts, OUT_DIR / f"{STEM}_e.pdf")
    row = top_row(data, OUT_DIR / f"{STEM}_abc.pdf")
    d_info = panel_d(OUT_DIR / f"{STEM}_d.pdf")
    write_tikz(OUT_DIR / f"{STEM}.tex", e_info, row, d_info)
    print(f"top row: map width {row['rects']['a'][2]:.2f} cm each, y range d/lambda0 "
          f"{row['y_range'][0]:.4f}..{row['y_range'][1]:.4f}; uncoupled drawn x{row['unc_scale']:g}")
    if F.compile_tex(OUT_DIR, STEM):
        w, h = F.pdf_size_cm(OUT_DIR / f"{STEM}.pdf")
        print(f"compiled {STEM}.pdf: {w:.2f} x {h:.2f} cm ({w / 2.54 * 72:.1f} x {h / 2.54 * 72:.1f} pt)")
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", f"{STEM}.pdf", STEM], cwd=OUT_DIR, check=True)
        print("preview", (OUT_DIR / f"{STEM}.png").relative_to(F.PROJECT_ROOT).as_posix())



if __name__ == "__main__":
    main()
