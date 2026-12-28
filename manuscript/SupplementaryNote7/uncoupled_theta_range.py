"""Stable range of the thruster tilt for the independent-thruster sail (Supplementary Note 7,
Section 6): figure and numbers.

From the stiffnesses of one linear polarization stored by ``data_generation/run_uncoupled_theta_scan.py``
the script forms the block K_x of an unpolarized beam (``note7_lib.unpolarized_block``), its trace,
determinant and discriminant, and the stable range of theta on the scan grid. Both ends of the
range are then refined by bisection with the solver itself (independent thrusters: no linear
system, a few seconds), for the two lattice constants of the scan and for those of the Fig. 3
sails, and compared with the boundary theta_c of Fig. 3c. The script also checks, at a few values
of theta, that the block formed from one linear polarization equals the block obtained with
``polarization="unpolarized"`` (mean of two solves).

Reads:   Data/uncoupled_theta_scan.json, ../Fig3/Data/stability_boundaries.npz, simulation/
Writes:  Results/uncoupled_theta_range.pdf, .png, Results/uncoupled_theta_range_numbers.txt
Run:     python uncoupled_theta_range.py
"""
from __future__ import annotations

import json

import numpy as np

import note7_lib as L
from diagnostics_runner import run_stiffness_point  # noqa: E402  (simulation/ on sys.path via note7_lib)

SCAN = L.DATA / "uncoupled_theta_scan.json"
OUT = L.RESULTS / "uncoupled_theta_range"
BISECTION_STEPS = 24                    # halvings of a 2-degree bracket: 1e-7 deg
CHECK_THETAS = (10.0, 22.0, 30.0, 45.0, 60.0, 80.0)


def solver_block(d_um: float, theta_deg: float) -> np.ndarray:
    """Unpolarized K_x of the uncoupled sail from one linear polarization (E along y), as the
    stability map of Fig. 3c forms it."""
    cfg = L.equilibrium_config(d_um, theta_deg, coupled=False, polarization="linear", field_angle_deg=90.0)
    return L.unpolarized_block(run_stiffness_point(cfg, dtheta_rad=np.radians(L.DTHETA_DEG)))


def bisect(d_um: float, lo: float, hi: float, stable_above: bool) -> float:
    """Boundary of the stable range inside [lo, hi] (one crossing assumed, as in the solver's
    run_critical_bisection; verdict = note7_lib.block_measure <= tolerance)."""
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        stable = L.block_measure(solver_block(d_um, mid)) <= L.STABILITY_TOL
        if stable == stable_above:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def main():
    import contextlib
    import io

    plt = L.set_style()
    scan = json.loads(SCAN.read_text())
    th = np.array(scan["thetas_deg"])
    lines = ["Supplementary Note 7, Section 6: independent-thruster sail versus thruster tilt (uncoupled_theta_range.py)", "",
             f"scan: R = {scan['R_um']:g} um, w0 = {scan['w0_um']:g} um, E along y (field angle {scan['field_angle_deg']:g} deg), "
             f"tilt step {scan['dtheta_deg']:g} deg, {len(th)} values of theta from {th.min():g} to {th.max():g} deg "
             f"(step 1 deg; 0.1 deg in 30-36 and 54-62 deg)", ""]
    blocks = {}
    for key, rows in scan["rows"].items():
        r = {k: np.array(v) for k, v in rows.items()}
        K = np.array([[0.5 * (r["k_dd"] + r["k_yy"]), 0.5 * (r["k_db"] - r["k_ya"])],
                      [0.5 * (r["k_bd"] - r["k_ay"]), 0.5 * (r["k_bb"] + r["k_aa"])]])       # (2, 2, n_theta)
        tr = K[0, 0] + K[1, 1]
        det = K[0, 0] * K[1, 1] - K[0, 1] * K[1, 0]
        disc = tr ** 2 - 4 * det
        stable = np.array([L.block_measure(K[:, :, i]) <= L.STABILITY_TOL for i in range(len(th))])
        # the three conditions of Eq. (6) give the same verdict as the eigenvalue test
        assert np.array_equal(stable, (tr < 0) & (det > 0) & (disc > 0))
        blocks[key] = dict(K=K, tr=tr, det=det, disc=disc, stable=stable, n=int(r["n_particles"][0]))
        idx = np.flatnonzero(stable)
        assert np.all(np.diff(idx) == 1)
        lines += [f"d = {float(key):.2f} um (N = {int(r['n_particles'][0])}), unpolarized block K_x = (K_x^(y) + S K_y^(y) S) / 2:",
                  f"  stable on the scan grid for theta = {th[idx[0]]:g} ... {th[idx[-1]]:g} deg; "
                  f"unstable at {th[idx[0] - 1]:g} deg and at {th[idx[-1] + 1]:g} deg",
                  f"  tr K < 0 at every theta in (0, 90): {bool((tr[(th > 0) & (th < 90)] < 0).all())}; "
                  f"K_xx < 0 and K_bb < 0 at every theta in (0, 90): "
                  f"{bool(((K[0, 0] < 0) & (K[1, 1] < 0))[(th > 0) & (th < 90)].all())}",
                  f"  below the range: discriminant < 0 with det > 0 (complex mu, oscillatory growth): "
                  f"{bool(((disc < 0) & (det > 0))[(th > 0) & (th < th[idx[0]])].all())}",
                  f"  above the range: det < 0 with discriminant > 0 (one mu > 0, monotonic growth): "
                  f"{bool(((det < 0) & (disc > 0))[(th > th[idx[-1]]) & (th < 90)].all())}",
                  f"  K_xb changes sign between theta = {th[np.flatnonzero(np.diff(np.sign(K[0, 1])) != 0)[0]]:g} and "
                  f"{th[np.flatnonzero(np.diff(np.sign(K[0, 1])) != 0)[0] + 1]:g} deg; K_bx > 0 at every theta: {bool((K[1, 0] > 0).all())}"]
        for t0 in (22.0, 30.0, 45.0):
            i = int(np.argmin(np.abs(th - t0)))
            mu = np.linalg.eigvals(K[:, :, i]).astype(complex)
            lines.append(f"  theta = {th[i]:g} deg: K_xx = {K[0, 0, i]:.3e} s^-2, K_xb = {K[0, 1, i]:.3e} m s^-2 rad^-1, "
                         f"K_bx = {K[1, 0, i]:.3e} rad m^-1 s^-2, K_bb = {K[1, 1, i]:.3e} s^-2; tr = {tr[i]:.3e} s^-2, "
                         f"det = {det[i]:.3e} s^-4, disc = {disc[i]:.3e} s^-4; K_xb K_bx / (K_xx K_bb) = "
                         f"{K[0, 1, i] * K[1, 0, i] / (K[0, 0, i] * K[1, 1, i]):.2f}; mu = "
                         + ", ".join(f"{m.real:.3e}{m.imag:+.3e}i" for m in mu) + " s^-2")
        lines.append("")
    a, b = (blocks[k]["K"] for k in sorted(blocks))
    sel = (th > 0) & (th < 90)
    lines += [f"largest relative difference between the two lattice constants over 0 < theta < 90 deg: "
              + ", ".join(f"{name} {100 * np.max(np.abs(a[i, j] - b[i, j])[sel] / np.abs(a[i, j])[sel].max()):.1f} %"
                          for name, (i, j) in (("K_xx", (0, 0)), ("K_xb", (0, 1)), ("K_bx", (1, 0)), ("K_bb", (1, 1))))
              + " of the largest magnitude of the entry (thruster number ratio "
              f"{blocks[sorted(blocks)[0]]['n'] / blocks[sorted(blocks)[1]]['n']:.3f})", ""]

    # ---- the two ends of the range, refined with the solver --------------------------------------
    quiet = io.StringIO()
    lines.append(f"ends of the stable range by bisection with the solver ({BISECTION_STEPS} halvings of a 2-degree bracket):")
    edges = {}
    with contextlib.redirect_stdout(quiet):            # the solver reports its progress on stdout
        for d in (2.08, 2.09, 2.12, 2.13):
            edges[d] = (bisect(d, 25.0, 27.0, stable_above=True), bisect(d, 56.0, 58.0, stable_above=False))
    for d, (lo, hi) in edges.items():
        lines.append(f"  d = {d:.2f} um: stable for {lo:.3f} < theta < {hi:.3f} deg")
    los, his = np.array([e[0] for e in edges.values()]), np.array([e[1] for e in edges.values()])
    lines.append(f"  all four lattice constants: lower end {los.min():.3f}-{los.max():.3f} deg, upper end {his.min():.3f}-{his.max():.3f} deg; "
                 f"to one decimal {los.mean():.1f} and {his.mean():.1f} deg")
    m = np.load(L.FIG3_DATA / "stability_boundaries.npz")
    h = m["history_theta_c"]
    inward = -h[:, :, 0]
    b_lo = np.where(h[:, :, 1] == 0, inward, -np.inf).max()
    b_hi = np.where(h[:, :, 1] == 1, inward, np.inf).min()
    lines += [f"  Fig. 3c: theta_c = {m['theta_c'].mean():.4f} deg, centre of the final bracket [{b_lo:.3f}, {b_hi:.3f}] deg; "
              f"the refined lower end lies inside this bracket: {bool(b_lo < los.min() and los.max() < b_hi)}; "
              f"refined minus Fig. 3c value = {los.mean() - m['theta_c'].mean():+.3f} deg", ""]

    # ---- one linear polarization against polarization = "unpolarized" ---------------------------
    worst = 0.0
    with contextlib.redirect_stdout(quiet):
        for t0 in CHECK_THETAS:
            cfg = L.equilibrium_config(2.09, t0, coupled=False, polarization="unpolarized")
            kx, ky = L.direct_blocks(run_stiffness_point(cfg, dtheta_rad=np.radians(L.DTHETA_DEG)))
            ku = solver_block(2.09, t0)
            s = np.diag([1.0, -1.0])
            worst = max(worst, np.max(np.abs(kx - ku) / np.abs(kx)), np.max(np.abs(s @ ky @ s - ku) / np.abs(ku)))
    lines += [f"check at d = 2.09 um, theta = {', '.join(f'{t:g}' for t in CHECK_THETAS)} deg: largest relative difference "
              f"(element by element) between K_x, S K_y S of polarization = 'unpolarized' and the block formed from one "
              f"linear polarization = {worst:.1e}", ""]

    # ---- figure ---------------------------------------------------------------------------------
    key = "2.0800"
    B = blocks[key]
    K, tr, det, disc = B["K"], B["tr"], B["det"], B["disc"]
    K2 = blocks["2.1300"]["K"]
    lo, hi = edges[2.08]
    fig, axes = plt.subplots(2, 4, figsize=(16 / 2.54, 7.6 / 2.54), sharex=True)
    entries = [(K[0, 0], K2[0, 0], 1e5, r"$K_{xx}$ [$10^{5}\,$s$^{-2}$]"),
               (K[0, 1], K2[0, 1], 1e3, r"$K_{x\beta}$ [$10^{3}\,$m$\,$s$^{-2}\,$rad$^{-1}$]"),
               (K[1, 0], K2[1, 0], 1e11, r"$K_{\beta x}$ [$10^{11}\,$rad$\,$m$^{-1}\,$s$^{-2}$]"),
               (K[1, 1], K2[1, 1], 1e7, r"$K_{\beta\beta}$ [$10^{7}\,$s$^{-2}$]")]
    for ax, (y1, y2, scale, label), letter in zip(axes[0], entries, "abcd"):
        ax.plot(th, y1 / scale, color=L.BLUE, label=r"$d=2.08\,\mu$m")
        ax.plot(th, y2 / scale, color=L.ORANGE, ls=(0, (3, 2)), label=r"$d=2.13\,\mu$m")
        ax.set_ylabel(label, labelpad=2)
        L.panel_letter(ax, letter, x=-0.30)
    axes[0, 0].legend(frameon=False, loc="upper center", handlelength=1.6, borderaxespad=0.2)
    axes[1, 0].plot(th, tr / 1e7, color=L.BLUE)
    axes[1, 0].set_ylabel(r"tr$\,K_x$ [$10^{7}\,$s$^{-2}$]", labelpad=2)
    axes[1, 1].plot(th, det / 1e14, color=L.BLUE)
    axes[1, 1].set_ylabel(r"det$\,K_x$ [$10^{14}\,$s$^{-4}$]", labelpad=2)
    axes[1, 2].plot(th, disc / 1e15, color=L.BLUE)
    axes[1, 2].set_ylabel(r"Discriminant [$10^{15}\,$s$^{-4}$]", labelpad=2)
    ax = axes[1, 3]
    ax.plot(th, K[0, 1] * K[1, 0] / 1e14, color=L.BLUE, label=r"$K_{x\beta}K_{\beta x}$")
    ax.plot(th, K[0, 0] * K[1, 1] / 1e14, color=L.VERMILION, ls=(0, (3, 2)), label=r"$K_{xx}K_{\beta\beta}$")
    ax.plot(th, -0.25 * (K[0, 0] - K[1, 1]) ** 2 / 1e14, color=L.GREEN, ls=(0, (1, 1.5)),
            label=r"$-(K_{xx}-K_{\beta\beta})^2/4$")
    ax.set_ylabel(r"Products [$10^{14}\,$s$^{-4}$]", labelpad=2)
    ax.set_ylim(-6.0, 7.2)
    ax.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.2, fontsize=6, labelspacing=0.25)
    for ax, letter in zip(axes[1], "efgh"):
        L.panel_letter(ax, letter, x=-0.30)
        ax.set_xlabel(r"Thruster tilt $\theta$ [deg]")
    for ax in axes.ravel():
        ax.axvspan(lo, hi, color="0.88", lw=0, zorder=0)
        ax.axhline(0.0, color="0.35", lw=0.5, zorder=1)
        ax.set_xlim(0, 90)
        ax.set_xticks([0, 30, 60, 90])
        ax.tick_params(length=2.5, pad=2)
    fig.tight_layout(pad=0.3, w_pad=0.9, h_pad=0.9)
    L.RESULTS.mkdir(exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    lines.append(f"figure: shaded range = {lo:.3f}-{hi:.3f} deg (d = 2.08 um)")
    OUT.with_name(OUT.name + "_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
