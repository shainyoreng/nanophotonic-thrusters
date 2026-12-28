"""Supplementary Note 3: strength of the mirror-image Rayleigh anomalies (-2, 0) and (2, 0) on the patch
of Fig. 4c.

Produces every number of Supplementary Note 3 and of the Methods paragraph "Mirror-image anomalies"
(the ratio S_(-2,0)(+beta) / S_(2,0)(-beta): number of tilts, median, interquartile range), the
robustness table of the Note (window half-width, linear detrend, field measure, incident polarization,
mirrored patch, whole-sail torque) and the numerical mirror-symmetry checks, and draws the Note's figure.

The strength of a line and the ratio are those of the Fig. 4 library (fig4_lib.line_strengths and
fig4_lib.line_factor, called here unchanged); this script only adds the variants of the robustness table
and the report.

Reads   ../Fig4/Data/  the coupled torque cache and the patch-response cache of Fig. 4 (through
        fig4_lib.load and fig4_lib.PATCH_CACHE; no other data)
Writes  Results/mirror_anomaly_numbers.txt
        Results/mirror_anomaly_strength.pdf, .png
Run     python mirror_anomaly_strength.py          (no arguments; about half a minute)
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Fig4"))
import plot_fig4 as U  # noqa: E402  (configures the Fig. 4 library for the paper's sail)

F = U.F
OUT_DIR = HERE / "Results"
NUMBERS = OUT_DIR / "mirror_anomaly_numbers.txt"
FIGURE = OUT_DIR / "mirror_anomaly_strength"

WINDOWS_UM = (0.0075, 0.01, 0.015, 0.02, 0.03)      # half-widths of the window in d (0.01: the paper's)
EXAMPLE_BETA_DEG = 6.15                             # tilt of the example cut in panel a (a case of Fig. 4d)
EXAMPLE_SPAN_UM = 0.04                              # panel a: half-range of d shown around the line
COLOUR = {(-2, 0): "#1B7837", (2, 0): "#762A83"}    # the orders' colours in Fig. 4c, d
SIZE_CM = (16.0, 5.6)


def strengths(v, d, b, window_um: float, detrend: bool = True) -> dict:
    """fig4_lib.line_strengths with the straight-line fit optional (detrend=False: the plain
    peak-to-peak range within the window). {order: per tilt}; with detrend=True it is that function."""
    orders = [(m, n) for m in range(-F.MAX_ORDER, F.MAX_ORDER + 1) for n in range(0, F.MAX_ORDER + 1)
              if (m, n) != (0, 0)]
    lines = {mn: F.anomaly_d(mn, b) for mn in orders}
    out = {}
    for mn in ((-2, 0), (2, 0)):
        amp = np.full(len(b), np.nan)
        for j, dj in enumerate(lines[mn]):
            if not (d[0] + window_um <= dj <= d[-1] - window_um):
                continue
            if any(abs(other[j] - dj) < 2 * window_um for k, other in lines.items() if k != mn):
                continue
            sel = np.abs(d - dj) <= window_um
            y = v[sel, j]
            if detrend:
                y = y - np.polyval(np.polyfit(d[sel], y, 1), d[sel])
            amp[j] = float(y.max() - y.min())
        out[mn] = amp
    return out


def ratio_stats(a_p, a_m) -> dict:
    """Statistics of a_p / a_m over the tilts where both are defined (a_m already mirrored)."""
    ok = np.isfinite(a_p) & np.isfinite(a_m) & (a_m > 0)
    r = a_p[ok] / a_m[ok]
    return {"n": int(ok.sum()), "median": float(np.median(r)), "q25": float(np.percentile(r, 25)),
            "q75": float(np.percentile(r, 75)), "min": float(r.min()), "max": float(r.max()),
            "p10": float(np.percentile(r, 10)), "p90": float(np.percentile(r, 90)),
            "above1": float((r > 1).mean()), "of_medians": float(np.median(a_p[ok]) / np.median(a_m[ok])),
            "amp_p": float(np.median(a_p[ok])), "amp_m": float(np.median(a_m[ok])), "ok": ok, "r": r}


def exclusions(d, b, window_um: float) -> dict:
    """Why each tilt of the (-2, 0) line is used or not: 'edge' (the window leaves the range of d),
    or the other orders within 2 window_um of the line (crossings)."""
    orders = [(m, n) for m in range(-F.MAX_ORDER, F.MAX_ORDER + 1) for n in range(0, F.MAX_ORDER + 1)
              if (m, n) != (0, 0)]
    lines = {mn: F.anomaly_d(mn, b) for mn in orders}
    out = {}
    for j, dj in enumerate(lines[(-2, 0)]):
        if not (d[0] + window_um <= dj <= d[-1] - window_um):
            out[j] = "edge"
            continue
        near = [k for k, other in lines.items() if k != (-2, 0) and abs(other[j] - dj) < 2 * window_um]
        if near:
            out[j] = near
    return out


def runs(values, step: float) -> list:
    """Sorted values grouped into runs of consecutive grid points: [(first, last, count)]."""
    values = sorted(values)
    out, start, prev, n = [], None, None, 0
    for v in values:
        if start is None or v - prev > 1.5 * step:
            if start is not None:
                out.append((start, prev, n))
            start, n = v, 0
        prev, n = v, n + 1
    if start is not None:
        out.append((start, prev, n))
    return out


def main() -> None:
    F.set_style()
    data = F.load()
    d, b = data["d"], data["b"]
    w0 = F.LINE_WINDOW_UM
    lines = [f"Supplementary Note 3: strength of the mirror-image anomalies ({Path(__file__).name})",
             f"sail: R = {F.R_UM:g} um, w0 = {F.W0_UM:g} um, thruster tilt theta = {U.THETA_DEG:g} deg, unpolarized "
             f"(mean of the two linear polarizations), lambda0 = {F.BASE.wavelength * 1e9:.0f} nm",
             f"grid: {len(d)} lattice constants d = {d[0]:.4f}..{d[-1]:.4f} um (step {1e3 * (d[1] - d[0]):.1f} nm), "
             f"{len(b)} tilts beta = {b[0]:.2f}..{b[-1]:.2f} deg (step {b[1] - b[0]:.2f} deg)",
             f"patch: '{F.PATCH}', centre (x, y) = ({F.PATCH_CENTRE_R:g} R, 0), radius {F.PATCH_RADIUS_UM:g} um, "
             f"{int(data['patch_n'].min())}..{int(data['patch_n'].max())} thrusters",
             f"map: mean over the patch thrusters of |E.e|/|E_inc.e| (key {F.PATCH}_abs{F.PATCH_QUANTITY}), "
             f"range {data['patch'].min():.3f}..{data['patch'].max():.3f}",
             f"orders checked for crossings: |m| <= {F.MAX_ORDER}, 0 <= n <= {F.MAX_ORDER}", ""]

    # ---- the paper's statistic ----
    v = data["patch"]
    lf = F.line_factor(v, d, b, m=F.M_CENTRE, window_um=w0)
    amp = F.line_strengths(v, d, b, w0)
    mine = strengths(v, d, b, w0)
    for mn in ((-2, 0), (2, 0)):
        if not np.array_equal(np.nan_to_num(mine[mn], nan=-1.0), np.nan_to_num(amp[mn], nan=-1.0)):
            raise RuntimeError("strengths() does not reproduce fig4_lib.line_strengths")
    s_p, s_m = amp[(-2, 0)], amp[(2, 0)][::-1]            # S_(-2,0)(+beta), S_(2,0)(-beta), on the grid of +beta
    st = ratio_stats(s_p, s_m)
    if not (st["n"] == lf["n"] and abs(st["median"] - lf["median"]) < 1e-12 and np.array_equal(st["ok"], lf["ok"])):
        raise RuntimeError("ratio_stats() does not reproduce fig4_lib.line_factor")
    bu = b[st["ok"]]
    d_line = F.anomaly_d((-2, 0), b)
    counts = sorted({int((np.abs(d - x) <= w0).sum()) for x in d_line[st["ok"]]})
    lines += [f"BASELINE (window +-{1e3 * w0:g} nm, linear detrend, patch field |E.e|/|E_inc.e|, unpolarized)",
              f"  ratio S_(-2,0)(+beta) / S_(2,0)(-beta): n = {st['n']} tilts, beta = {bu.min():.2f}..{bu.max():.2f} deg "
              f"for (-2,0)",
              f"  median {st['median']:.3f}   interquartile range {st['q25']:.3f} .. {st['q75']:.3f}",
              f"  min {st['min']:.2f}   10th percentile {st['p10']:.2f}   90th percentile {st['p90']:.2f}   "
              f"max {st['max']:.1f}   fraction of tilts with ratio > 1: {100 * st['above1']:.1f} %",
              f"  median strengths: S_(-2,0) = {st['amp_p']:.4f}, S_(2,0) = {st['amp_m']:.4f}; their ratio "
              f"{st['of_medians']:.2f}",
              f"  lattice constants of the lines used: d = {d_line[st['ok']].min():.4f}..{d_line[st['ok']].max():.4f} um",
              f"  grid spacings inside the window: {', '.join(str(c) for c in counts)}"]
    below = b[st["ok"]][(s_p[st["ok"]] / s_m[st["ok"]]) < 1.0]
    lines.append(f"  tilts with ratio < 1: {len(below)}, at beta = "
                 + ", ".join(f"{lo:.2f}..{hi:.2f} ({n})" for lo, hi, n in runs(below, float(b[1] - b[0]))))
    exc = exclusions(d, b, w0)
    step = float(b[1] - b[0])
    inside = [j for j in exc if bu.min() <= b[j] <= bu.max()]
    edge = [b[j] for j, why in exc.items() if why == "edge"]
    lines.append(f"  tilts not used: {len(exc)} of {len(b)}; window outside the range of d: {len(edge)} "
                 f"(beta {', '.join(f'{lo:.2f}..{hi:.2f}' for lo, hi, _ in runs(edge, step))}); "
                 f"another line within {2e3 * w0:g} nm: {len(exc) - len(edge)}, of which {len(inside)} inside the range used")
    by_order = {}
    for j, why in exc.items():
        if why != "edge":
            by_order.setdefault(tuple(sorted(why)), []).append(float(b[j]))
    for orders_, bs in sorted(by_order.items(), key=lambda kv: min(kv[1])):
        names = ", ".join(f"({m},{'+-' if n else ''}{n})" for m, n in orders_)
        lines.append(f"    crossing with {names}: beta "
                     + ", ".join(f"{lo:.2f}..{hi:.2f} ({n})" for lo, hi, n in runs(bs, step)))
    lines.append("")

    # ---- robustness ----
    rows = []                                             # (label for the table, stats)

    def add(label, s):
        rows.append((label, s))
        lines.append(f"  {label:<58s} median {s['median']:6.3f}   IQR {s['q25']:6.3f} .. {s['q75']:6.3f}   n = {s['n']}")

    lines.append("ROBUSTNESS (each line: one analysis choice changed from the baseline)")
    for w in WINDOWS_UM:
        a = strengths(v, d, b, w)
        add(f"window +-{1e3 * w:g} nm" + (" (baseline)" if w == w0 else ""), ratio_stats(a[(-2, 0)], a[(2, 0)][::-1]))
    a = strengths(v, d, b, w0, detrend=False)
    add("no linear detrend (plain peak-to-peak range)", ratio_stats(a[(-2, 0)], a[(2, 0)][::-1]))
    for key, name in (("patch_EM", "all field components, sqrt(u/u_inc) ('absEM')"),
                      ("patch_B", "magnetic field |B.b|/|B_inc.b| ('absB')")):
        a = strengths(data[key], d, b, w0)
        add(f"field measure: {name}", ratio_stats(a[(-2, 0)], a[(2, 0)][::-1]))
    with np.load(F.PATCH_CACHE) as p:
        keep = p["spacings_um"] >= F.D_MIN_UM - 1e-9
        left = p[f"{F.PATCH}_abs{F.PATCH_QUANTITY}"][keep]
        right = p[f"c50r10_abs{F.PATCH_QUANTITY}"][keep]
        right_spec = [float(x) for x in __import__("json").loads(str(p["patches"]))["c50r10"]]
        per_pol = {fa: p[f"{F.PATCH}_abs{F.PATCH_QUANTITY}_fa{fa}"][keep] for fa in (0, 90)}
    if not np.array_equal(left, v):
        raise RuntimeError("the patch map read here is not the one fig4_lib.load returns")
    for fa, name in ((0, "E along x"), (90, "E along y")):
        a = strengths(per_pol[fa], d, b, w0)
        add(f"one incident polarization: {name}", ratio_stats(a[(-2, 0)], a[(2, 0)][::-1]))
    a = strengths(right, d, b, w0)
    add(f"mirrored patch at ({right_spec[0]:+g} R, 0): S_(2,0)(+beta)/S_(-2,0)(-beta)",
        ratio_stats(a[(2, 0)], a[(-2, 0)][::-1]))
    tau = data["tau_c"]
    a = strengths(tau, d, b, w0)
    s_tau = ratio_stats(a[(-2, 0)], a[(2, 0)][::-1])
    add("control: whole-sail torque tau_y (mirror-symmetric)", s_tau)
    lines += [f"    whole-sail torque: ratios between {s_tau['min']:.5f} and {s_tau['max']:.5f}", ""]

    # ---- mirror symmetry of the data ----
    rel = np.abs(left - right[:, ::-1]) / np.abs(left)   # element by element
    mirror, mirror_med = float(rel.max()), float(np.median(rel))
    anti = float(np.abs(tau + tau[:, ::-1]).max() / np.abs(tau).max())
    lines += ["MIRROR SYMMETRY OF THE COMPUTED MAPS (x -> -x: beta -> -beta, left patch <-> right patch)",
              f"  patch field, left patch at +beta against right patch at -beta, relative difference element by "
              f"element: max {mirror:.2e} (median {mirror_med:.1e})",
              f"  whole-sail torque, tau_y(beta) + tau_y(-beta): max / max |tau_y| = {anti:.1e}", ""]

    # ---- the example cut of panel a ----
    j = int(np.argmin(np.abs(b - EXAMPLE_BETA_DEG)))
    jm = len(b) - 1 - j
    if not st["ok"][j]:
        raise RuntimeError("the example tilt is not among the tilts used")
    dl = float(d_line[j])
    lines += [f"EXAMPLE (figure panel a): beta = {b[j]:+.2f} deg for (-2,0), {b[jm]:+.2f} deg for (2,0); line at "
              f"d = {dl:.4f} um; S_(-2,0) = {s_p[j]:.4f}, S_(2,0) = {s_m[j]:.4f}, ratio {s_p[j] / s_m[j]:.2f}"]
    NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))

    # ---- figure ----
    W, H = SIZE_CM
    fig = F.new_fig(W, H)
    left_cm, bottom, top, gap = 1.25, 1.0, 0.55, 1.45
    w = (W - left_cm - 0.25 - 2 * gap) / 3
    h = H - bottom - top
    axes = [fig.add_axes([(left_cm + i * (w + gap)) / W, bottom / H, w / W, h / H]) for i in (1, 2)]
    # a: two stacked axes -- the two cuts through the map at the example tilt (top), and what is left of
    # them inside the window after the straight-line fit is subtracted (bottom); S is the range of the latter
    h_res, h_gap = 0.34 * h, 0.12
    ax_res = fig.add_axes([left_cm / W, bottom / H, w / W, h_res / H])
    ax = fig.add_axes([left_cm / W, (bottom + h_res + h_gap) / H, w / W, (h - h_res - h_gap) / H])
    for a_x, letter in zip((ax, *axes), "abc"):
        a_x.text(-0.95 / w, 1.0, letter, transform=a_x.transAxes, fontsize=9, fontweight="bold",
                 ha="left", va="bottom")
    near = np.abs(d - dl) <= EXAMPLE_SPAN_UM + 1e-9
    sel = np.abs(d - dl) <= w0
    x_nm = 1e3 * (d - dl)
    for a_x in (ax, ax_res):
        a_x.axvspan(-1e3 * w0, 1e3 * w0, color="0.92", lw=0, zorder=0)
        a_x.set_xlim(-1e3 * EXAMPLE_SPAN_UM, 1e3 * EXAMPLE_SPAN_UM)
        a_x.xaxis.set_major_locator(mticker.MultipleLocator(20))
    for mn, col, lab in (((-2, 0), j, r"$(-2,0)$ at $+\beta$"), ((2, 0), jm, r"$(2,0)$ at $-\beta$")):
        c = COLOUR[mn]
        ax.plot(x_nm[near], v[near, col], "-", color=c, lw=0.8, marker="o", ms=1.8, mew=0, label=lab)
        res = v[sel, col] - np.polyval(np.polyfit(d[sel], v[sel, col], 1), d[sel])
        ax_res.plot(x_nm[sel], res, "-", color=c, lw=0.8, marker="o", ms=1.8, mew=0)
        if abs(float(res.max() - res.min()) - (s_p[j] if mn == (-2, 0) else s_m[j])) > 1e-12:
            raise RuntimeError("panel a does not show the strength of the statistic")
    ax.tick_params(labelbottom=False)
    ax.set_ylabel(r"$\langle|E/E^{\mathrm{inc}}|\rangle_{\mathrm{patch}}$")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.2 * (hi - lo))
    ax.legend(loc="upper center", ncol=2, fontsize=6, frameon=False, handlelength=1.3, borderaxespad=0.25,
              columnspacing=0.9, handletextpad=0.4)
    ax_res.text(0.985, 0.93, rf"$|\beta|={abs(b[j]):.2f}^\circ$" + "\n" + rf"$d_{{\mathrm{{RA}}}}={dl:.3f}~\mu$m",
                transform=ax_res.transAxes, fontsize=5.5, ha="right", va="top", linespacing=1.25)
    ax_res.axhline(0.0, color="0.5", lw=0.4, zorder=0.5)
    ax_res.set_xlabel(r"$d-d_{\mathrm{RA}}$ [nm]")
    ax_res.set_ylabel("detrended")
    ax_res.yaxis.set_major_locator(mticker.MaxNLocator(3, symmetric=True))
    fig.align_ylabels([ax, ax_res])
    # b: the two strengths against the tilt
    ax = axes[0]
    ok = st["ok"]
    for mn, s, lab in (((-2, 0), s_p, r"$S_{(-2,0)}(+\beta)$"), ((2, 0), s_m, r"$S_{(2,0)}(-\beta)$")):
        ax.plot(b[ok], s[ok], ls="none", marker="o", ms=1.6, mew=0, color=COLOUR[mn], label=lab)
    ax.set_yscale("log")
    ax.set_xlim(-12, 12)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xlabel(r"Sail tilt $\beta$ [deg]")
    ax.set_ylabel(r"Strength $S$")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 4)
    ax.legend(loc="upper center", ncol=2, fontsize=6, frameon=False, handletextpad=0.1, columnspacing=0.8,
              borderaxespad=0.3, markerscale=1.8)
    # c: their ratio, with its median and interquartile range
    ax = axes[1]
    ax.axhspan(st["q25"], st["q75"], color="0.88", lw=0, zorder=0)
    ax.axhline(st["median"], color="0.25", lw=0.7, zorder=1)
    ax.axhline(1.0, color="0.25", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.plot(b[ok], st["r"], ls="none", marker="o", ms=1.6, mew=0, color="black", zorder=2)
    ax.set_yscale("log")
    ax.set_xlim(-12, 12)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_xlabel(r"Sail tilt $\beta$ [deg]")
    ax.set_ylabel(r"$S_{(-2,0)}(+\beta)\,/\,S_{(2,0)}(-\beta)$")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.text(0.03, 0.96, f"median {st['median']:.1f}\nIQR {st['q25']:.1f}–{st['q75']:.1f}", transform=ax.transAxes,
            fontsize=6, ha="left", va="top", linespacing=1.3)
    fig.savefig(FIGURE.with_suffix(".pdf"))
    fig.savefig(FIGURE.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print("wrote", NUMBERS.name, FIGURE.with_suffix(".pdf").name, FIGURE.with_suffix(".png").name)


if __name__ == "__main__":
    main()
