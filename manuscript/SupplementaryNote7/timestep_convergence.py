"""Time-step convergence of the Fig. 3 dynamics (Supplementary Note 7, Section 4): figure and numbers.

Compares, for four of the eight runs of Fig. 3 (the two sails whose stability is reversed by
coupling, each with and without coupling), the trajectory integrated with the step of the paper
(5 us) and with half of it (2.5 us), both produced by ``data_generation/run_timestep_convergence.py``:
  * the largest difference in the lateral position x and in the tilt beta over the compared
    interval, and its estimate of the error of the 5 us trajectory (fourth-order scheme: 16/15 of
    the difference);
  * for the sails that leave the beam, the time at which the tilt passes 45 deg for both steps;
  * a check that the 5 us re-integration reproduces the samples stored in the Fig. 3 data files.

Reads:   Data/timestep_convergence_sail<k>_<coupled|uncoupled>.npz,
         ../Fig3/Data/sail<k>_*_<coupled|uncoupled>.h5
Writes:  Results/timestep_convergence.pdf, .png, Results/timestep_convergence_numbers.txt
Run:     python timestep_convergence.py
"""
from __future__ import annotations

import h5py
import numpy as np

import note7_lib as L

OUT = L.RESULTS / "timestep_convergence"
CASES = [(2, False), (3, False), (3, True), (2, True)]     # (sail, coupled), in the order of the panels
TILT_LIMIT_DEG = 45.0


def beta_deg(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.degrees(np.arctan2(2 * (x * z + y * w), 1 - 2 * (x * x + y * y)))


def tilt_deg(q: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1.0, 1.0)))


def crossing_time(t: np.ndarray, tilt: np.ndarray):
    """First time the tilt passes TILT_LIMIT_DEG (linear interpolation between samples)."""
    above = tilt > TILT_LIMIT_DEG
    if not above.any():
        return None
    i = int(np.argmax(above))
    return float(t[i - 1] + (TILT_LIMIT_DEG - tilt[i - 1]) / (tilt[i] - tilt[i - 1]) * (t[i] - t[i - 1]))


def main():
    plt = L.set_style()
    lines = ["Supplementary Note 7, Section 4: time-step convergence (timestep_convergence.py)", "",
             "RK4 steps compared: 5 us (the paper) and 2.5 us; states stored every 5 us; "
             "error estimate of the 5 us run = 16/15 of the difference (fourth order)", ""]
    fig, axes = plt.subplots(2, 4, figsize=(16 / 2.54, 7.4 / 2.54))
    for col, (sail, coupled) in enumerate(CASES):
        name = f"sail{sail}_{'coupled' if coupled else 'uncoupled'}"
        z = np.load(L.DATA / f"timestep_convergence_{name}.npz")
        t5, t25 = z["t_dt5us"], z["t_dt2p5us"]
        assert np.allclose(t5, t25, rtol=0, atol=1e-12)
        t = t5
        x5, x25 = z["r_com_dt5us"][:, 0], z["r_com_dt2p5us"][:, 0]
        y5, y25 = z["r_com_dt5us"][:, 1], z["r_com_dt2p5us"][:, 1]
        b5, b25 = beta_deg(z["q_dt5us"]), beta_deg(z["q_dt2p5us"])
        tl5, tl25 = tilt_deg(z["q_dt5us"]), tilt_deg(z["q_dt2p5us"])
        label = f"sail {sail} {'with' if coupled else 'without'} coupling"
        lines.append(f"== {label}: {float(z['t_end_ms']):g} ms from launch, N = {int(z['n_particles'])} ==")
        # the stored Fig. 3 run against the 5 us re-integration, at the stored times
        with h5py.File(L.run_file(sail, coupled), "r") as h:
            ts, rs, qs = h["time/t"][:], h["sail_state/r_com"][:], h["sail_state/q"][:]
        keep = ts <= t[-1] + 1e-9
        idx = np.rint(ts[keep] / 5e-6).astype(int)
        assert np.allclose(t[idx], ts[keep], rtol=0, atol=1e-12)
        dx_s = np.abs(z["r_com_dt5us"][idx, 0] - rs[keep, 0])
        db_s = np.abs(b5[idx] - beta_deg(qs[keep]))
        t45 = [crossing_time(t, tl5), crossing_time(t, tl25)]
        if t45[0] is None:
            sel = np.ones(len(t), bool)
            span = f"whole interval (0-{t[-1] * 1e3:g} ms)"
        else:
            sel = t <= min(t45)
            span = f"until the tilt passes {TILT_LIMIT_DEG:g} deg ({min(t45) * 1e3:.3f} ms)"
        keep_s = keep & (ts <= t[sel][-1] + 1e-9)
        n_s = int(keep_s.sum())
        lines.append(f"stored Fig. 3 samples against the 5 us re-integration, {n_s} samples, {span}: "
                     f"max |dx| = {dx_s[:n_s].max() * 1e6:.2e} um, max |dbeta| = {db_s[:n_s].max():.2e} deg")
        dx, db = np.abs(x5 - x25), np.abs(b5 - b25)
        lines.append(f"5 us against 2.5 us, {span}: max |dx| = {dx[sel].max() * 1e6:.2e} um "
                     f"(largest |x| = {np.abs(x25[sel]).max() * 1e6:.2f} um), max |dbeta| = {db[sel].max():.2e} deg "
                     f"(largest |beta| = {np.abs(b25[sel]).max():.2f} deg); relative to the largest excursion: "
                     f"{dx[sel].max() / np.abs(x25[sel]).max():.1e} in x, {db[sel].max() / np.abs(b25[sel]).max():.1e} in beta; "
                     f"error estimate of the 5 us run: {16 / 15 * dx[sel].max() * 1e6:.2e} um, {16 / 15 * db[sel].max():.2e} deg")
        lines.append(f"largest |y|: {np.abs(y5[sel]).max() * 1e6:.1e} um (5 us), {np.abs(y25[sel]).max() * 1e6:.1e} um (2.5 us)")
        if t45[0] is None:
            last = t >= t[-1] - 2e-3
            lines.append(f"last 2 ms of the interval: largest |beta| = {np.abs(b5[last]).max():.4f} deg (5 us), {np.abs(b25[last]).max():.4f} deg (2.5 us); "
                         f"largest |x| = {np.abs(x5[last]).max() * 1e6:.3f} um (5 us), {np.abs(x25[last]).max() * 1e6:.3f} um (2.5 us)")
            for t_part in (1e-3, 2e-3, 5e-3, 10e-3):
                if t_part <= t[-1] + 1e-9:
                    part = t <= t_part + 1e-9
                    lines.append(f"    first {t_part * 1e3:g} ms: max |dx| = {dx[part].max() * 1e6:.2e} um, max |dbeta| = {db[part].max():.2e} deg")
        else:
            t45_stored = crossing_time(ts, tilt_deg(qs))
            lines.append(f"stored run (samples 0.1 ms apart, linear interpolation): tilt passes {TILT_LIMIT_DEG:g} deg at {t45_stored * 1e3:.3f} ms after launch")
            ok = (dx_s <= 0.01 * np.abs(rs[keep, 0])) & (db_s <= 0.01 * np.abs(beta_deg(qs[keep])))
            n_ok = len(ok) if ok.all() else int(np.argmin(ok))
            lines.append(f"stored samples reproduced by the 5 us re-integration to within 1 % in x and beta: the first {n_ok} "
                         f"(up to {ts[keep][n_ok - 1] * 1e3:.1f} ms)" if n_ok else "no stored sample reproduced to 1 %")
            k1 = int(np.rint(1e-4 / 5e-6))
            lines.append(f"y at 0.1 ms after launch: {rs[0, 1] * 1e6:+.1e} um (stored run), {y5[k1] * 1e6:+.1e} um (5 us), {y25[k1] * 1e6:+.1e} um (2.5 us); "
                         f"x there: {rs[0, 0] * 1e6:.4f}, {x5[k1] * 1e6:.4f}, {x25[k1] * 1e6:.4f} um")
        if t45[0] is not None:
            lines.append(f"tilt passes {TILT_LIMIT_DEG:g} deg at t = {t45[0] * 1e3:.4f} ms (5 us) and {t45[1] * 1e3:.4f} ms (2.5 us) after launch; "
                         f"difference {abs(t45[0] - t45[1]) * 1e6:.2f} us")
        lines.append(f"wall time: {float(z['seconds_dt5us']):.0f} s (5 us), {float(z['seconds_dt2p5us']):.0f} s (2.5 us)")
        lines.append("")

        # ---- panels: beta(t) for both steps, and the differences ---------------------------------
        t_ms = t * 1e3
        t_show = t[sel][-1] * 1e3 if t45[0] is not None else t_ms[-1]
        show = t_ms <= t_show * 1.0000001
        ax = axes[0, col]
        ax.plot(t_ms[show], b5[show], color=L.BLUE, lw=0.8, label=r"$5\,\mu$s")
        ax.plot(t_ms[show], b25[show], color=L.ORANGE, lw=0.8, ls=(0, (2, 2)), label=r"$2.5\,\mu$s")
        ks = keep & (ts * 1e3 <= t_show * 1.0000001)
        if col >= 2 or t45[0] is not None:
            ax.plot(ts[ks] * 1e3, beta_deg(qs[ks]), ls="none", marker="o", ms=1.8, mfc="k", mec="none",
                    label="stored", zorder=5)
        ax.set_title(label, fontsize=7, pad=3)
        ax.set_xlim(0, t_show)
        if col == 0:                                    # show the first 10 ms of the 50 ms compared
            ax.set_xlim(0, 10.0)
        if col == 2:                                    # the fast tilt oscillation: show the first 2 ms
            ax.set_xlim(0, 2.0)
        ax.axhline(0, color="0.35", lw=0.5, zorder=1)
        ax2 = axes[1, col]
        floor = 1e-12
        ax2.semilogy(t_ms[show], np.maximum(dx[show] * 1e6, floor), color=L.GREEN, lw=0.8, label=r"$|\Delta x|$ [$\mu$m]")
        ax2.semilogy(t_ms[show], np.maximum(db[show], floor), color=L.VERMILION, lw=0.8, label=r"$|\Delta\beta|$ [deg]")
        if coupled:
            ax2.semilogy(ts[ks] * 1e3, np.maximum(dx_s[:int(ks.sum())] * 1e6, floor), ls="none", marker="o", ms=1.8,
                         mfc="k", mec="none", label="stored run, $|\\Delta x|$", zorder=5)
        ax2.set_xlim(0, t_show)
        ax2.set_ylim(1e-11, 1e1)
        ax2.set_yticks([1e-10, 1e-7, 1e-4, 1e-1])
        ax2.set_xlabel("Time [ms]")
        for a_ in (ax, ax2):
            a_.tick_params(length=2.5, pad=2)
        L.panel_letter(ax, "abcd"[col], x=-0.26)
        L.panel_letter(ax2, "efgh"[col], x=-0.26)
    axes[0, 0].set_ylabel(r"Tilt $\beta$ [deg]", labelpad=2)
    axes[1, 0].set_ylabel("Difference", labelpad=2)
    axes[0, 3].legend(frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.3, fontsize=6, labelspacing=0.25)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=L.GREEN, lw=0.8, label=r"$|\Delta x|$ [$\mu$m]"),
               Line2D([], [], color=L.VERMILION, lw=0.8, label=r"$|\Delta\beta|$ [deg]"),
               Line2D([], [], ls="none", marker="o", ms=1.8, mfc="k", mec="none", label=r"stored run, $|\Delta x|$ [$\mu$m]")]
    axes[1, 1].legend(handles=handles, frameon=False, loc="upper left", handlelength=1.4, borderaxespad=0.3, fontsize=6, labelspacing=0.25)
    fig.tight_layout(pad=0.3, w_pad=0.7, h_pad=0.8)
    L.RESULTS.mkdir(exist_ok=True)
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    OUT.with_name(OUT.name + "_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
