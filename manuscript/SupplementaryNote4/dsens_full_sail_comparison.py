"""Supplementary Note 4: the exact derivative of the coupled-dipole solution with respect to the lattice
constant (Fig. 4d) against finite differences, on the full sail (R = 50 um).

For the six cases of Fig. 4d the Fig. 4 data file holds, per thruster and per incident polarization, the
exact derivative d(E_sca . e)/dd / (E_inc . e) and the central differences of two complete solutions at
d -+ h, h = 5 and 2.5 nm, with the same set of thrusters (uniform dilation of the lattice). This script
compares them: per thruster (complex values), and as the column means that Fig. 4d plots; it also forms
the Richardson extrapolation (4 FD_2.5nm - FD_5nm) / 3 of the two finite differences, which removes their
leading (second-order) error. It also reports the values of Fig. 4d quoted in the main text (peak
position, mean over the patch).

Reads   ../Fig4/Data/fig4r50_dsens_unpolcorr_theta30.npz   (through plot_fig4.DSENS_CACHE; no other data)
Writes  Results/dsens_full_sail_numbers.txt
        Results/dsens_full_sail_comparison.pdf, .png
Run     python dsens_full_sail_comparison.py        (no arguments; a few seconds)
Needs   numpy, matplotlib; the modules of ../Fig4 and ../../simulation
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Fig4"))
import plot_fig4 as U  # noqa: E402  (configures the Fig. 4 library for the paper's sail)

F = U.F
OUT_DIR = HERE / "Results"
NUMBERS = OUT_DIR / "dsens_full_sail_numbers.txt"
FIGURE = OUT_DIR / "dsens_full_sail_comparison"
STEPS = (("fd5nm", 5.0, (0, (4, 2))), ("fd2.5nm", 2.5, (0, (1, 1.2))))   # key, h [nm], line style
SIZE_CM = (16.0, 6.2)
UNIT = U.DSENS_UNIT[1]                # from the stored 1/m to % per nm
SMALL_SAIL_R_UM = 8.0                 # the radius of the test sail of dsens_check_small_sail.py (section D only)


def per_thruster(z, beta: float, d_um: float) -> dict:
    """Per polarization: the exact derivative and the two finite differences per thruster [% / nm],
    complex, and the residual of the re-solved dipoles against the scan's stored ones."""
    out = {}
    for fa in z["angles"]:
        k = f"d{d_um:.4f}_fa{int(fa)}_b{beta:+.2f}_"
        out[int(fa)] = {"exact": z[k + "dsE"] * UNIT, **{key: z[k + key] * UNIT for key, _, _ in STEPS},
                        "p_resid": float(z[k + "p_resid"])}
        out[int(fa)]["rich"] = (4.0 * out[int(fa)]["fd2.5nm"] - out[int(fa)]["fd5nm"]) / 3.0
    return out


def column_means(pos_um, values) -> tuple:
    """The mean of the per-thruster values over each column x = const (as Fig. 4d)."""
    x = np.round(pos_um[:, 0], 6)
    cols = np.unique(x)
    return cols, np.array([values[x == c].mean() for c in cols])


def main() -> None:
    F.set_style()
    R, xc, pr = F.R_UM, F.PATCH_CENTRE_R * F.R_UM, F.PATCH_RADIUS_UM
    cases = [(bt, d, mn, c, True) for bt, d, mn, c in U.BU_ON] + [(bt, d, mn, c, False) for bt, d, mn, c in U.BU_OFF]
    lines = [f"Supplementary Note 4: exact d/dd of the coupled-dipole solution against fixed-set central differences, "
             f"full sail ({Path(__file__).name})",
             f"data: {U.DSENS_CACHE.name}; unit % per nm of d (stored value [1/m] x {UNIT:g}); R = {R:g} um",
             "per thruster: s_i = d(E_sca,i . e)/dd / (E_inc,i . e), complex, one per incident polarization (0: E along x, "
             "90: E along y)",
             "curve of Fig. 4d: mean over the two polarizations of |s_i|, then mean over the thrusters of each column x = const",
             "FD_h: central difference of two complete solutions at d -+ h, same thrusters; Richardson = (4 FD_2.5 - FD_5)/3",
             ""]
    curves, patch_vals = {}, {}
    with np.load(U.DSENS_CACHE) as z:
        steps_file = [float(v) for v in z["fd_steps_um"]]
        lines.append(f"finite-difference steps in the file: {', '.join(f'{1e3 * v:g} nm' for v in steps_file)}; "
                     f"polarizations {[int(a) for a in z['angles']]} deg")
        lines.append("")
        lines.append("A. PER THRUSTER (complex): max_i |FD - exact| / max_i |exact|, and the same with the root-mean-square "
                     "over the thrusters")
        table, resid = [], []
        for bt, d, mn, c, on in cases:
            pos = z[f"d{d:.4f}_fa0_pos"] * 1e6
            pt = per_thruster(z, bt, d)
            name = f"beta = {bt:+6.2f} deg, d = {d:.4f} um ({'on ' + str(mn).replace(' ', '') if on else 'off anomaly'})"
            lines.append(f"  {name}: N = {len(pos)}")
            worst = {"fd5nm": 0.0, "fd2.5nm": 0.0, "rich": 0.0}
            resid += [v["p_resid"] for v in pt.values()]
            for fa, v in pt.items():
                ex = v["exact"]
                mx = {k: float(np.abs(v[k] - ex).max() / np.abs(ex).max()) for k in worst}
                rms = {k: float(np.linalg.norm(v[k] - ex) / np.linalg.norm(ex)) for k in worst}
                for k in worst:
                    worst[k] = max(worst[k], mx[k])
                lines.append(f"    pol {fa:2d}: max |exact| = {np.abs(ex).max():6.3f} %/nm;  max: FD 5 nm {mx['fd5nm']:.4f}, "
                             f"FD 2.5 nm {mx['fd2.5nm']:.4f} (ratio {mx['fd5nm'] / mx['fd2.5nm']:.2f}), Richardson "
                             f"{mx['rich']:.2e};  rms: {rms['fd5nm']:.4f}, {rms['fd2.5nm']:.4f} (ratio "
                             f"{rms['fd5nm'] / rms['fd2.5nm']:.2f}), {rms['rich']:.2e};  dipoles re-solved vs stored "
                             f"{v['p_resid']:.1e}")
            # the curves of Fig. 4d and their finite-difference versions
            x, exact = U._dsens_curve(z, bt, d)
            fd = {key: U._dsens_curve(z, bt, d, key=key)[1] for key, _, _ in STEPS}
            mean_abs = lambda k: np.mean([np.abs(v[k]) for v in pt.values()], axis=0)     # noqa: E731
            x2, check = column_means(pos, mean_abs("exact"))
            if not (np.array_equal(x, x2) and np.allclose(check, exact, rtol=1e-12, atol=0)):
                raise RuntimeError("the column means here are not those of Fig. 4d")
            rich = column_means(pos, mean_abs("rich"))[1]
            dev = {k: column_means(pos, np.mean([np.abs(v[k] - v["exact"]) for v in pt.values()], axis=0))[1]
                   for k in ("fd5nm", "fd2.5nm", "rich")}
            curves[(bt, d)] = {"x": x, "exact": exact, **fd, "rich": rich, "dev": dev, "colour": c, "on": on, "mn": mn}
            pk = float(exact.max())
            cdev = {k: float(np.abs(a - exact).max() / pk) for k, a in (*fd.items(), ("rich", rich))}
            table.append((name, len(pos), pk, float(x[np.argmax(exact)]), cdev, worst))
            in_cols = np.abs(x - xc) <= pr
            in_patch = np.hypot(pos[:, 0] - xc, pos[:, 1]) <= pr
            patch_vals[(bt, d)] = (float(exact[in_cols].mean()), float(mean_abs("exact")[in_patch].mean()),
                                   int(in_patch.sum()), float(exact.mean()), float(exact[in_cols].min()),
                                   float(exact[in_cols].max()))
        lines += ["", "B. COLUMN MEANS (the curves of Fig. 4d): max over x of |curve_FD - curve_exact| / peak of the exact curve",
                  "   case                                                     N    peak [%/nm]  at x [um]   FD 5 nm  "
                  "FD 2.5 nm  ratio  Richardson   per-thruster max (worse polarization): FD 5 nm, FD 2.5 nm, Richardson"]
        for name, n, pk, xpk, cdev, worst in table:
            lines.append(f"   {name:<56s} {n:5d}   {pk:7.3f}     {xpk:+6.1f}     {cdev['fd5nm']:.3f}     "
                         f"{cdev['fd2.5nm']:.3f}    {cdev['fd5nm'] / cdev['fd2.5nm']:.2f}   {cdev['rich']:.1e}      "
                         f"{worst['fd5nm']:.3f}, {worst['fd2.5nm']:.3f}, {worst['rich']:.1e}")
        on_rows = [t for t in table if "on (" in t[0]]
        lines += ["",
                  f"   on-anomaly cases: FD 5 nm {min(t[4]['fd5nm'] for t in on_rows):.3f}..{max(t[4]['fd5nm'] for t in on_rows):.3f}, "
                  f"FD 2.5 nm {min(t[4]['fd2.5nm'] for t in on_rows):.3f}..{max(t[4]['fd2.5nm'] for t in on_rows):.3f}, "
                  f"Richardson {min(t[4]['rich'] for t in on_rows):.1e}..{max(t[4]['rich'] for t in on_rows):.1e} of the peak",
                  f"   all six cases: Richardson, column means, at most {max(t[4]['rich'] for t in table):.1e} of the peak; "
                  f"per thruster at most {max(t[5]['rich'] for t in table):.1e} of the largest value",
                  f"   all six cases: per thruster FD 5 nm at most {max(t[5]['fd5nm'] for t in table):.3f}, FD 2.5 nm at most "
                  f"{max(t[5]['fd2.5nm'] for t in table):.3f}",
                  f"   dipoles re-solved in double precision against the scan's stored (single-precision) dipoles: "
                  f"{min(resid):.1e}..{max(resid):.1e}",
                  ""]
    # ---- the values of Fig. 4d quoted in the main text ----
    lines.append(f"C. FIG. 4d ON THE PATCH (centre x = {xc:g} um, radius {pr:g} um), exact derivative [% per nm]")
    for (bt, d), (cols_mean, thr_mean, n_p, sail_mean, lo, hi) in patch_vals.items():
        cv = curves[(bt, d)]
        tag = ("on " + str(cv["mn"]).replace(" ", "")) if cv["on"] else "off anomaly"
        lines.append(f"   beta = {bt:+6.2f} deg, d = {d:.4f} um ({tag}): columns with |x - x_patch| <= {pr:g} um: mean "
                     f"{cols_mean:.3f} (range {lo:.3f}..{hi:.3f}); the {n_p} patch thrusters: mean {thr_mean:.3f}; whole "
                     f"diameter: mean {sail_mean:.3f}, peak {cv['exact'].max():.3f} at x = {cv['x'][np.argmax(cv['exact'])]:+.1f} um")
    for d, bm in ((2.0, -3.65), (2.3825, 6.15)):
        a, b_ = patch_vals[(bm, d)], patch_vals[(-bm, d)]
        lines.append(f"   d = {d:.4f} um: (-2,0) over (2,0) on the patch: {a[0] / b_[0]:.2f} (columns), {a[1] / b_[1]:.2f} "
                     f"(patch thrusters)")
    off = [cv for cv in curves.values() if not cv["on"]]
    lines.append(f"   off-anomaly curves: peak {max(cv['exact'].max() for cv in off):.3f}, on the patch columns "
                 f"{min(v[0] for k, v in patch_vals.items() if not curves[k]['on']):.3f}.."
                 f"{max(v[0] for k, v in patch_vals.items() if not curves[k]['on']):.3f}")
    # ---- why the finite differences are less accurate on a larger sail: the phase a step adds across it ----
    k0 = 2.0 * np.pi / (F.BASE.wavelength * 1e6)             # [1/um]
    lines += ["", "D. PHASE ADDED BY A STEP h OF THE LATTICE CONSTANT BETWEEN THRUSTERS ONE SAIL DIAMETER APART, "
              "phi = k 2R h / d (leading relative error of a central difference of e^{ikR}: phi^2 / 6)"]
    for r_um, d_um, h_nm in ((R, 2.0, 5.0), (R, 2.0, 2.5), (SMALL_SAIL_R_UM, 2.0, 5.0), (SMALL_SAIL_R_UM, 2.0, 1.25)):
        phi = k0 * 2.0 * r_um * h_nm * 1e-3 / d_um
        lines.append(f"   R = {r_um:g} um, d = {d_um:g} um, h = {h_nm:g} nm: phi = {phi:.2f} rad, phi^2/6 = {phi**2 / 6:.1e}")
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))

    # ---- figure: the on-anomaly cases ----
    W, H = SIZE_CM
    fig = F.new_fig(W, H)
    left, gap, right, bottom, top = 1.25, 1.75, 0.25, 1.0, 1.0
    w = (W - left - right - gap) / 2
    h = H - bottom - top
    axa = fig.add_axes([left / W, bottom / H, w / W, h / H])
    axb = fig.add_axes([(left + w + gap) / W, bottom / H, w / W, h / H])
    for ax, letter in ((axa, "a"), (axb, "b")):
        ax.text(-1.0 / w, 1.0 + 0.12 / h, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left",
                va="bottom")
    on = [cv for cv in curves.values() if cv["on"]]
    for cv in on:
        axa.plot(cv["x"], cv["exact"], color=cv["colour"], lw=1.0)
        for key, _, ls in STEPS:
            axa.plot(cv["x"], cv[key], color=cv["colour"], lw=0.8, ls=ls)
            axb.plot(cv["x"], cv["dev"][key], color=cv["colour"], lw=0.8, ls=ls)
        axb.plot(cv["x"], cv["dev"]["rich"], color=cv["colour"], lw=0.8, ls=(0, (5, 1.2, 1, 1.2)))
    for ax in (axa, axb):
        ax.set_xlim(-R, R)
        ax.set_xticks([-50, -25, 0, 25, 50])
        ax.set_xlabel(r"$x$ [$\mu$m]")
    axa.set_ylim(0, 1.12 * max(cv["exact"].max() for cv in on))
    axa.yaxis.set_major_locator(mticker.MultipleLocator(1))
    axa.set_ylabel("Field change\nper nm of $d$ [%]")
    axb.set_yscale("log")
    axb.set_ylabel("Deviation from the exact\nderivative [% per nm]")
    style = [Line2D([], [], color="0.2", lw=1.0), *(Line2D([], [], color="0.2", lw=0.8, ls=ls) for _, _, ls in STEPS),
             Line2D([], [], color="0.2", lw=0.8, ls=(0, (5, 1.2, 1, 1.2)))]
    names = ["exact", *(rf"finite difference, $h={hn:g}$ nm" for _, hn, _ in STEPS), "Richardson extrapolation"]
    case = [Line2D([], [], color=cv["colour"], lw=1.0) for cv in on]
    case_names = [rf"$({cv['mn'][0]},0)$, $\beta={bt:+.2f}^\circ$, $d={d:.4f}~\mu$m".replace("+", "") if bt > 0
                  else rf"$({cv['mn'][0]},0)$, $\beta=-{abs(bt):.2f}^\circ$, $d={d:.4f}~\mu$m"
                  for (bt, d), cv in curves.items() if cv["on"]]
    axa.legend(case, case_names, loc="upper center", fontsize=5.5, frameon=False, handlelength=1.3,
               labelspacing=0.2, borderaxespad=0.3, handletextpad=0.4)
    fig.legend(style, names, loc="upper center", bbox_to_anchor=((left + (W - left - right) / 2) / W, 1.0 - 0.08 / H),
               ncol=4, fontsize=6.5, frameon=False, handlelength=2.2, columnspacing=1.6, handletextpad=0.5,
               borderaxespad=0.0)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    fig.savefig(FIGURE.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("wrote", NUMBERS.name, FIGURE.with_suffix(".pdf").name, FIGURE.with_suffix(".png").name)


if __name__ == "__main__":
    main()
