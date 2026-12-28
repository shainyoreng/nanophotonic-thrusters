"""Supplementary Note 5: statistics of the share of the light rescattered onto the patch of Fig. 4c that
comes from thrusters more than 40 um away (the right-hand map of plot_patch_far40um.py).

Produces every number of Supplementary Note 5 and the two numbers of the main text ("up to 83% ...
against a median of 4% over the map"): the distribution of the share over the map (median, percentiles,
maximum and where it is), its values near and away from the Rayleigh anomalies and along individual
anomalies, the per-polarization values, the accuracy of the decomposition, and the number of far
thrusters; and draws the Note's second figure (the distribution, and the share across the (-2, 0) and
(2, 0) anomalies, under a scheme that defines the far and near groups, the share and d - d_RA).

Reads   Data/fig4r50_far40um_share_l50r10_unpolcorr_theta30.npz
        ../Fig4/Data/  the coupled torque cache of Fig. 4, for the number of thrusters N(d) only
Writes  Results/far_share_numbers.txt
        Results/far_share_distribution.pdf, .png
Run     python far_share_statistics.py          (no arguments; a few seconds)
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
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Fig4"))
import plot_fig4 as U  # noqa: E402  (configures the Fig. 4 library for the paper's sail)

F = U.F
FAR_CACHE = HERE / "Data" / f"fig4r50_far40um_share_l50r10_unpolcorr_theta{U.THETA_DEG:g}.npz"
NUMBERS = HERE / "Results" / "far_share_numbers.txt"
FIGURE = HERE / "Results" / "far_share_distribution"
NEAR_UM, AWAY_UM = 0.010, 0.050       # "near an anomaly": within this of a line in d; "away": at least this
ISOLATED_UM = 0.020                   # a line "away from crossings": no other line within this of the cell
PROFILE_BIN_NM, PROFILE_SPAN_NM = 10.0, 60.0   # panel d: bins of d - d_RA
PROFILE_CLEAR_UM = 0.030              # ... using cells with every other line at least this far
COLOUR = {(-2, 0): "#1B7837", (2, 0): "#762A83"}    # the orders' colours in Fig. 4c, d
SIZE_CM = (16.0, 5.8)                 # the two data panels (c, d); the scheme (a, b) is drawn above them
SCHEME_H_CM = 6.3
SCHEME_D_UM = 2.2                     # lattice constant of the sail drawn in the scheme
FAR_COLOUR, NEAR_COLOUR = "#D55E00", "#56B4E9"     # the far and near groups in the scheme
PAIRS = (((-2, 0), (2, 0)), ((-2, 1), (2, 1)), ((-1, 2), (1, 2)))   # mirror-image orders compared


def name(mn) -> str:
    m, n = mn
    return f"({m},+-{n})" if n else f"({m},0)"


def _arrow(ax, p0, p1, colour, lw=0.9, scale=7, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale, color=colour, lw=lw, shrinkA=0,
                                 shrinkB=0, **kw))


def draw_scheme(fig, W, H, y0, rho) -> None:
    """Panels a and b, in the strip of the figure above y0 [cm]: what the far and near groups, the share
    and d - d_RA are. The sail is drawn to scale with its lattice at d = SCHEME_D_UM."""
    from particles import particle_grid_body_positions
    R, rp = F.R_UM, F.PATCH_RADIUS_UM
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88)

    # ---- a: the sail from above ----
    side = SCHEME_H_CM - 0.45
    ax = fig.add_axes([0.35 / W, (y0 + 0.05) / H, side / W, side / H])
    ax.text(0.0, 1.0, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="top")
    xy = 1e6 * particle_grid_body_positions(F.cfg_at(SCHEME_D_UM))[:, :2]
    c0 = np.array([F.PATCH_CENTRE_R * R, 0.0])
    ri = xy[np.argmin(np.hypot(*(xy - c0).T))]                    # thruster i: the one nearest the patch centre
    dist = np.hypot(*(xy - ri).T)
    far, near = dist > rho, (dist <= rho) & (dist > 0)
    ax.scatter(*xy[far].T, s=1.1, color=FAR_COLOUR, lw=0, zorder=2)
    ax.scatter(*xy[near].T, s=1.1, color=NEAR_COLOUR, lw=0, zorder=2)
    ax.add_patch(Circle((0, 0), R + 0.6 * SCHEME_D_UM, fc="none", ec="0.45", lw=0.6, zorder=1))
    ax.add_patch(Circle(ri, rho, fc="none", ec="black", lw=0.7, ls=(0, (4, 2)), zorder=3))
    ax.add_patch(Circle(c0, rp, fc="none", ec="black", lw=0.9, zorder=4))
    ax.plot(*ri, "o", ms=3.2, mfc="black", mec="white", mew=0.5, zorder=6)
    ax.text(ri[0] - 2.5, ri[1] - 1.0, "$i$", fontsize=8, ha="right", va="top", zorder=7, bbox=box)
    ax.text(c0[0] - rp - 1.5, c0[1] + 5.0, "patch", fontsize=7, ha="right", va="center", zorder=7, bbox=box)
    # the cutoff
    a_l = np.radians(118.0)
    tip = ri + rho * np.array([np.cos(a_l), np.sin(a_l)])
    ax.plot([ri[0], tip[0]], [ri[1], tip[1]], color="black", lw=0.6, zorder=5)
    ax.text(*(ri + 0.70 * (tip - ri) + np.array([2.0, 0.0])), rf"$\ell={rho:g}~\mu$m", fontsize=7, ha="left", va="center", zorder=7,
            bbox=box)
    # the two groups and their fields on thruster i
    for lab, at, colour in ((r"far group $\mathcal{F}_i$", (27.0, 24.0), FAR_COLOUR),
                            (r"near group $\mathcal{N}_i$", (-13.0, -27.0), NEAR_COLOUR)):
        at = np.array(at)
        u = (ri - at) / np.hypot(*(ri - at))
        _arrow(ax, at + 6.0 * u, ri - 2.4 * u, "black", lw=1.0, scale=7, zorder=5)
        ax.text(*at, lab, fontsize=7, ha="center", va="center", zorder=7, bbox=box)
    mid_f = 0.5 * (np.array([27.0, 24.0]) + ri)
    ax.text(mid_f[0] + 3.0, mid_f[1] - 4.5, r"$\mathbf{E}_{\mathcal{F},i}$", fontsize=7.5, ha="left", va="center", zorder=7, bbox=box)
    mid_n = 0.5 * (np.array([-13.0, -27.0]) + ri)
    ax.text(mid_n[0] - 3.5, mid_n[1] - 1.0, r"$\mathbf{E}_{\mathcal{N},i}$", fontsize=7.5, ha="right", va="center", zorder=7, bbox=box)
    # the sail radius
    a_r = np.radians(-38.0)
    ax.plot([0, R * np.cos(a_r)], [0, R * np.sin(a_r)], color="0.25", lw=0.5, zorder=5)
    ax.plot(0, 0, "+", ms=4, mew=0.6, color="0.25", zorder=5)
    ax.text(0.62 * R * np.cos(a_r), 0.62 * R * np.sin(a_r) - 1.0, r"$R$", fontsize=7.5, ha="center", va="center", zorder=7, bbox=box)
    # how far the grazing waves of the two mirror-image orders travel inside the sail to the patch
    for mn, x_from, y_w, lab in (((-2, 0), R, -57.5, r"$(-2,0)$ grazing wave: $3R/2$ of the sail"),
                                 ((2, 0), -R, -72.0, r"$(2,0)$: $R/2$")):
        _arrow(ax, (x_from, y_w), (c0[0], y_w), COLOUR[mn], lw=1.1)
        ax.plot([x_from, x_from], [y_w - 2.0, y_w + 2.0], color=COLOUR[mn], lw=0.8)
        ax.text(c0[0] + 3.0 if mn == (2, 0) else 0.5 * (x_from + c0[0]) + 4.0, y_w - (0.0 if mn == (2, 0) else 2.4), lab, fontsize=6.5,
                ha="left" if mn == (2, 0) else "center", va="center" if mn == (2, 0) else "top")
    ax.plot([c0[0], c0[0]], [-75.0, -rp - 1.0], color="0.45", lw=0.5, ls=(0, (1, 2)), zorder=1)
    # axes
    o = np.array([-68.0, 40.0])
    _arrow(ax, o, o + np.array([11.0, 0.0]), "black", lw=0.7, scale=5)
    _arrow(ax, o, o + np.array([0.0, 11.0]), "black", lw=0.7, scale=5)
    ax.text(o[0] + 12.5, o[1], "$x$", fontsize=7.5, ha="left", va="center")
    ax.text(o[0], o[1] + 12.5, "$y$", fontsize=7.5, ha="center", va="bottom")
    ax.set_xlim(-78.0, 60.0)
    ax.set_ylim(-79.0, 59.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- the definitions, between the two sketches ----
    x_t, w_t = 0.35 + side + 0.15, 4.75
    at = fig.add_axes([x_t / W, y0 / H, w_t / W, SCHEME_H_CM / H])
    at.axis("off")
    at.set_xlim(0, 1)
    at.set_ylim(0, 1)
    for y_, colour, txt in ((0.89, FAR_COLOUR, r"far group $\mathcal{F}_i$: the thrusters more" "\n" rf"than $\ell={rho:g}~\mu$m from thruster $i$"),
                            (0.74, NEAR_COLOUR, r"near group $\mathcal{N}_i$: the other" "\n" r"thrusters, within $\ell$ of it")):
        at.plot(0.035, y_, "o", ms=4.5, color=colour, mew=0, clip_on=False)
        at.text(0.10, y_, txt, fontsize=7, ha="left", va="center", linespacing=1.25)
    at.text(0.0, 0.56, "share of the far group in the light\nrescattered onto the patch:", fontsize=7, ha="left", va="center",
            linespacing=1.25)
    at.text(0.0, 0.385, r"$\eta_{\hat{\mathbf{e}}}=\left\langle\frac{|\hat{\mathbf{e}}\cdot\mathbf{E}_{\mathcal{F},i}|^{2}}"
                       r"{|\hat{\mathbf{e}}\cdot\mathbf{E}_{\mathcal{F},i}|^{2}+|\hat{\mathbf{e}}\cdot\mathbf{E}_{\mathcal{N},i}|^{2}}"
                       r"\right\rangle$", fontsize=10, ha="left", va="center")
    at.text(0.0, 0.185, r"$\langle\cdot\rangle$: mean over the thrusters $i$ of the patch;" "\n"
                        r"$\hat{\mathbf{e}}$: incident polarization", fontsize=7, ha="left", va="center", linespacing=1.25)
    at.text(0.0, 0.055, r"$\eta=\frac{1}{2}\,(\eta_{\hat{\mathbf{x}}}+\eta_{\hat{\mathbf{y}}})$" "   (unpolarized beam)", fontsize=7.5,
            ha="left", va="center")

    # ---- b: a cell of the map and its distance from an anomaly ----
    wb, hb = 3.45, 3.85
    xb = W - 0.3 - wb
    axb = fig.add_axes([xb / W, (y0 + 1.25) / H, wb / W, hb / H])
    axb.text(-1.25 / wb, 1.0 + 0.12 / hb, "b", transform=axb.transAxes, fontsize=9, fontweight="bold", ha="left", va="bottom")
    beta = np.linspace(-15.0, 15.0, 601)
    for mn, b_lab, ha in (((-2, 0), -7.0, "left"), ((2, 0), 7.0, "right")):
        axb.plot(beta, F.anomaly_d(mn, beta), color=COLOUR[mn], lw=1.0)
        axb.text(b_lab, 1.86, rf"$({mn[0]},0)$", fontsize=6.5, ha=ha, va="center")
    b_c = 6.5
    d_ra = float(F.anomaly_d((-2, 0), b_c))
    d_c = d_ra + 0.17
    axb.plot([b_c, b_c], [d_ra, d_c], color="black", lw=0.6)
    axb.plot([b_c - 0.5, b_c + 0.5], [d_ra, d_ra], color="black", lw=0.6)
    axb.plot(b_c, d_c, "s", ms=3.6, mfc="black", mec="black", mew=0, zorder=5)
    axb.text(b_c - 0.9, 0.5 * (d_ra + d_c), r"$d-d_{\mathrm{RA}}$", fontsize=7, ha="right", va="center")
    axb.text(b_c - 1.0, d_c + 0.012, r"cell $(\beta,\,d)$", fontsize=6.5, ha="right", va="bottom")
    axb.set_xlim(-15, 15)
    axb.set_ylim(F.D_MIN_UM, 2.7)
    axb.xaxis.set_major_locator(mticker.MultipleLocator(10))
    axb.yaxis.set_major_locator(mticker.MultipleLocator(0.3))
    axb.set_xlabel(r"Sail tilt $\beta$ [deg]")
    axb.set_ylabel(r"Lattice constant $d$ [$\mu$m]")


def main() -> None:
    F.set_style()
    with np.load(FAR_CACHE) as z:
        keep = z["spacings_um"] >= F.D_MIN_UM - 1e-9
        d, b = z["spacings_um"][keep], z["tilts_deg"]
        if abs(float(z["patch"][0]) - F.PATCH_CENTRE_R) > 1e-12 or abs(float(z["patch"][2]) - F.PATCH_RADIUS_UM) > 1e-12:
            raise ValueError(f"{FAR_CACHE.name} is another patch: {z['patch']}")
        rho = float(z["rho_um"])
        s = 100.0 * z["ishare_far40"][keep].astype(float)
        s_pol = {fa: 100.0 * z[f"ishare_far40_fa{fa}"][keep].astype(float) for fa in (0, 90)}
        fen = 100.0 * z["fen_far40"][keep].astype(float)
        n_far, n_patch = z["nsrc_far40"][keep], z["n_patch"][keep]
        chk = {"mean": float(z["check_A"].max()), 0: float(z["check_A_fa0"].max()), 90: float(z["check_A_fa90"].max())}
        n_file = len(z["spacings_um"])
    with np.load(F.COUPLED_CACHE) as c:
        if not np.allclose(c["spacings_um"][c["spacings_um"] >= F.D_MIN_UM - 1e-9], d):
            raise ValueError("the far-share file and the torque cache are on different grids")
        n_all = c["n_particles"][c["spacings_um"] >= F.D_MIN_UM - 1e-9].astype(float)
    if not np.allclose(0.5 * (s_pol[0] + s_pol[90]), s, atol=1e-4):
        raise RuntimeError("the map is not the mean of the two polarizations' maps")

    orders = [(m, n) for m in range(-F.MAX_ORDER, F.MAX_ORDER + 1) for n in range(0, F.MAX_ORDER + 1)
              if (m, n) != (0, 0)]
    line = {mn: F.anomaly_d(mn, b) for mn in orders}
    D = np.stack([np.abs(d[:, None] - line[mn][None, :]) for mn in orders])    # (orders, n_d, n_beta), in d [um]
    dist, nearest = D.min(axis=0), D.argmin(axis=0)

    lines = [f"Supplementary Note 5: light rescattered onto the patch from thrusters more than {rho:g} um away "
             f"({Path(__file__).name})",
             f"data: {FAR_CACHE.name} ({n_file} lattice constants in the file); used: {len(d)} lattice constants "
             f"d = {d[0]:.4f}..{d[-1]:.4f} um x {len(b)} tilts beta = {b[0]:.2f}..{b[-1]:.2f} deg = {s.size} cells",
             f"patch: centre (x, y) = ({F.PATCH_CENTRE_R:g} R, 0), radius {F.PATCH_RADIUS_UM:g} um, R = {F.R_UM:g} um; "
             f"{int(n_patch.min())}..{int(n_patch.max())} thrusters (depends on d)",
             f"far thrusters (in-plane distance > {rho:g} um), per patch thruster, mean over the patch: "
             f"{n_far.min():.0f}..{n_far.max():.0f}; as a fraction of the other N - 1 thrusters of the sail: "
             f"{100 * (n_far / (n_all - 1)).min():.1f}..{100 * (n_far / (n_all - 1)).max():.1f} % (N = "
             f"{int(n_all.min())}..{int(n_all.max())})",
             f"cutoff: {rho:g} um = {rho / (F.BASE.wavelength * 1e6):.1f} wavelengths = {rho / d[-1]:.1f}..{rho / d[0]:.1f} "
             f"lattice constants = {rho / F.R_UM:.1f} R; patch diameter {2 * F.PATCH_RADIUS_UM:g} um",
             "share: per patch thruster |r_far|^2 / (|r_far|^2 + |r_near|^2), r = (E_part . e)/(E_inc . e) of the "
             "rescattered field, mean over the patch thrusters, then mean of the two polarizations [%]",
             f"decomposition check, max over lattice constants and tilts of |1 + sum_g r_g - f_E| / max |f_E|: "
             f"E along x {chk[0]:.2e}, E along y {chk[90]:.2e} (mean of the two, as stored: {chk['mean']:.2e})", ""]

    i, j = np.unravel_index(np.argmax(s), s.shape)
    k = int(nearest[i, j])
    lines += ["A. DISTRIBUTION OVER THE MAP (polarization-averaged share)",
              f"  median {np.median(s):.2f} %   mean {s.mean():.2f} %   min {s.min():.2f} %   max {s.max():.2f} %",
              f"  25th / 75th / 90th / 99th percentile: {np.percentile(s, 25):.2f} / {np.percentile(s, 75):.2f} / "
              f"{np.percentile(s, 90):.1f} / {np.percentile(s, 99):.1f} %",
              f"  fraction of the map above 25 %: {100 * (s > 25).mean():.2f} %;  above 50 %: {100 * (s > 50).mean():.2f} % "
              f"({int((s > 50).sum())} cells);  above 75 %: {100 * (s > 75).mean():.3f} % ({int((s > 75).sum())} cells)",
              f"  maximum at d = {d[i]:.4f} um, beta = {b[j]:+.2f} deg; nearest anomaly {name(orders[k])} at "
              f"d = {line[orders[k]][j]:.4f} um, {1e3 * dist[i, j]:.0f} nm away (d - d_RA = "
              f"{1e3 * (d[i] - line[orders[k]][j]):+.0f} nm); the two polarizations there: E along x {s_pol[0][i, j]:.1f} %, "
              f"E along y {s_pol[90][i, j]:.1f} %"]
    for fa, nm in ((0, "E along x"), (90, "E along y")):
        ii, jj = np.unravel_index(np.argmax(s_pol[fa]), s.shape)
        lines.append(f"  one polarization, {nm}: median {np.median(s_pol[fa]):.2f} %, max {s_pol[fa].max():.1f} % at "
                     f"d = {d[ii]:.4f} um, beta = {b[jj]:+.2f} deg (the other polarization there: "
                     f"{s_pol[90 - fa][ii, jj]:.1f} %)")
    lines.append("")

    near, away = dist <= NEAR_UM, dist >= AWAY_UM
    hi = s > 50
    lines += [f"B. NEAR AND AWAY FROM THE RAYLEIGH ANOMALIES (distance in d at fixed beta to the nearest line, "
              f"|m| <= {F.MAX_ORDER}, 0 <= n <= {F.MAX_ORDER})",
              f"  within {1e3 * NEAR_UM:g} nm of a line: {100 * near.mean():.1f} % of the map, median share "
              f"{np.median(s[near]):.2f} %",
              f"  at least {1e3 * AWAY_UM:g} nm from every line: {100 * away.mean():.1f} % of the map, median share "
              f"{np.median(s[away]):.2f} %, 99th percentile {np.percentile(s[away], 99):.1f} %, max {s[away].max():.1f} %",
              f"  cells with share > 50 %: median distance to the nearest line {1e3 * np.median(dist[hi]):.0f} nm; "
              f"{100 * (dist[hi] <= 0.05).mean():.0f} % of them within 50 nm of a line; nearest line: "
              + ", ".join(f"{name(orders[q])} {100 * (nearest[hi] == q).mean():.0f} %"
                          for q in sorted(np.unique(nearest[hi]), key=lambda q: -(nearest[hi] == q).sum())[:4]),
              "",
              f"C. ALONG INDIVIDUAL ANOMALIES: cells within {1e3 * NEAR_UM:g} nm of the line (all), and those with no "
              f"other line within {1e3 * ISOLATED_UM:g} nm (isolated); mirror-image orders side by side",
              "  order        cells   median [%]   |  isolated cells   median [%]   90th pct [%]   max [%]"]
    stats = {}
    for pair in PAIRS:
        for mn in pair:
            q = orders.index(mn)
            sel = D[q] <= NEAR_UM
            iso = sel & (np.delete(D, q, axis=0).min(axis=0) >= ISOLATED_UM)
            stats[mn] = (float(np.median(s[sel])), float(np.median(s[iso])))
            lines.append(f"  {name(mn):<11s} {int(sel.sum()):6d}   {np.median(s[sel]):8.1f}     |  {int(iso.sum()):10d}       "
                         f"{np.median(s[iso]):8.1f}      {np.percentile(s[iso], 90):8.1f}     {s[iso].max():6.1f}")
    for a, c_ in PAIRS:
        lines.append(f"  ratio of medians {name(a)} / {name(c_)}: {stats[a][0] / stats[c_][0]:.1f} (all), "
                     f"{stats[a][1] / stats[c_][1]:.1f} (isolated)")
    lines.append("")

    # the share across the (-2, 0) and (2, 0) lines: bins of d - d_RA
    edges = np.arange(-PROFILE_SPAN_NM, PROFILE_SPAN_NM + 1e-9, PROFILE_BIN_NM)
    profile = {}
    lines.append(f"D. SHARE ACROSS THE LINES (figure panel d): bins of d - d_RA, cells with every other line at least "
                 f"{1e3 * PROFILE_CLEAR_UM:g} nm away; median [25th, 75th percentile] in %")
    for mn in ((-2, 0), (2, 0)):
        q = orders.index(mn)
        off = 1e3 * (d[:, None] - line[mn][None, :])
        clear = np.delete(D, q, axis=0).min(axis=0) >= PROFILE_CLEAR_UM
        rows = []
        for lo in edges[:-1]:
            sel = (off >= lo) & (off < lo + PROFILE_BIN_NM) & clear
            rows.append((lo + PROFILE_BIN_NM / 2, *np.percentile(s[sel], [50, 25, 75]), int(sel.sum())))
        profile[mn] = np.array(rows)
        lines.append(f"  {name(mn)}: " + "; ".join(f"{int(lo):+d}..{int(lo + PROFILE_BIN_NM):+d} nm: {r[1]:.1f} [{r[2]:.1f}, {r[3]:.1f}]"
                                                    for lo, r in zip(edges[:-1], rows)))
        pk = profile[mn][np.argmax(profile[mn][:, 1])]
        lines.append(f"    largest median {pk[1]:.1f} % in the bin centred at {pk[0]:+.0f} nm; smallest "
                     f"{profile[mn][:, 1].min():.1f} %")
    lines.append("")

    lines += ["E. THE CASES OF FIG. 4d (share at the grid cell)"]
    for bt, dd, mn, _ in (*U.BU_ON, *U.BU_OFF):
        ii, jj = int(np.argmin(np.abs(d - dd))), int(np.argmin(np.abs(b - bt)))
        on = (bt, dd, mn) in [c_[:3] for c_ in U.BU_ON]
        lines.append(f"  beta = {bt:+6.2f} deg, d = {dd:.4f} um ({'on ' + name(mn) if on else 'off anomaly'}): {s[ii, jj]:.1f} %")
    lines += ["",
              "F. ENERGY FRACTION (left-hand map): f = sum_i Re(E_far,i . conj E_i) / sum_i |E_i|^2 over the patch, E the "
              "total field (beam included), all components; polarization average",
              f"  range {fen.min():.1f}..{fen.max():.1f} %, median {np.median(fen):.2f} %, median of |f| "
              f"{np.median(np.abs(fen)):.2f} %, 99th percentile of |f| {np.percentile(np.abs(fen), 99):.1f} %"]
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))

    # ---- figure ----
    W, H0 = SIZE_CM
    H = H0 + SCHEME_H_CM
    fig = F.new_fig(W, H)
    draw_scheme(fig, W, H, H0, rho)
    left, gap, right, bottom, top = 1.3, 1.8, 0.25, 1.0, 0.45
    w = (W - left - right - gap) / 2
    h = H0 - bottom - top
    axa = fig.add_axes([left / W, bottom / H, w / W, h / H])
    axb = fig.add_axes([(left + w + gap) / W, bottom / H, w / W, h / H])
    for ax, letter in ((axa, "c"), (axb, "d")):
        ax.text(-1.05 / w, 1.0 + 0.1 / h, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left",
                va="bottom")
    # c: the fraction of cells with a share above s
    grid = np.linspace(0.0, 100.0, 1001)
    sets = (("whole map", np.ones(s.shape, bool), "black", "-"),
            (rf"within {1e3 * NEAR_UM:g} nm of $(-2,0)$", D[orders.index((-2, 0))] <= NEAR_UM, COLOUR[(-2, 0)], "-"),
            (rf"within {1e3 * NEAR_UM:g} nm of $(2,0)$", D[orders.index((2, 0))] <= NEAR_UM, COLOUR[(2, 0)], "-"),
            (rf"$\geq${1e3 * AWAY_UM:g} nm from every anomaly", away, "0.55", (0, (4, 2))))
    for lab, sel, col, ls in sets:
        v = np.sort(s[sel])
        axa.plot(grid, 100.0 * (1.0 - np.searchsorted(v, grid, side="right") / v.size), color=col, ls=ls, lw=0.9, label=lab)
    axa.set_yscale("log")
    axa.set_xlim(0, 90)
    axa.set_ylim(0.01, 130)
    axa.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    axa.set_xlabel(r"Share $\eta$ from thrusters $>40~\mu$m away [%]")
    axa.set_ylabel("Cells with a larger share [%]")
    axa.legend(loc="upper right", fontsize=6, frameon=False, handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)
    # d: the share across the two mirror-image lines
    for mn in ((-2, 0), (2, 0)):
        pr = profile[mn]
        axb.fill_between(pr[:, 0], pr[:, 2], pr[:, 3], color=COLOUR[mn], alpha=0.2, lw=0)
        axb.plot(pr[:, 0], pr[:, 1], "-o", color=COLOUR[mn], lw=0.9, ms=2.5, mew=0, label=rf"$({mn[0]},0)$")
    axb.axhline(float(np.median(s)), color="0.35", lw=0.6, ls=(0, (4, 2)))
    axb.text(0.985, float(np.median(s)) + 1.0, "median of the map", fontsize=5.5, color="0.35", ha="right", va="bottom",
             transform=axb.get_yaxis_transform())
    axb.set_xlim(-PROFILE_SPAN_NM, PROFILE_SPAN_NM)
    axb.set_ylim(0, None)
    axb.xaxis.set_major_locator(mticker.MultipleLocator(20))
    axb.set_xlabel(r"$d-d_{\mathrm{RA}}$ [nm]")
    axb.set_ylabel(r"Share $\eta$ from $>40~\mu$m away [%]")
    axb.legend(loc="upper left", fontsize=6, frameon=False, handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    fig.savefig(FIGURE.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("wrote", NUMBERS.name, FIGURE.with_suffix(".pdf").name, FIGURE.with_suffix(".png").name)


if __name__ == "__main__":
    main()
