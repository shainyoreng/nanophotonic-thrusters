"""Stiffness blocks of the four Fig. 3 sails: the two treatments of unpolarized light, the stability
verdicts, and the rates that set the time step (Supplementary Note 7, Sections 3, 4 and 5).

From ``Data/sail_stiffness.json`` (``data_generation/run_sail_stiffness.py``) the script reports, for
each sail with and without coupling:
  * K_x obtained with ``polarization="unpolarized"`` (mean of two solves) and K_x formed from one
    linear polarization as in the stability map, their largest element-wise relative difference,
    and the difference between K_y and S K_x S (S = diag(1, -1));
  * trace, determinant, discriminant, the eigenvalues mu of K_x, the verdict of both treatments and
    the outcome of the corresponding time-domain run of Fig. 3;
  * growth rates and oscillation frequencies, their products with the 5 us step, and the amplitude
    factor of the fourth-order Runge-Kutta scheme accumulated over the 10^4 steps of a 50 ms run;
  * the mirror-forbidden force and torque components at the launch state (numerical asymmetry).
It also repeats the comparison of the two treatments on a small sail (R = 10 um), and measures how
much the thrusters' own torques contribute to K_x without coupling; both are computed on the spot
(seconds on a laptop).

Reads:   Data/sail_stiffness.json, Data/stiffness_step_convergence.json
         (``data_generation/run_stiffness_step_convergence.py``), ../Fig3/Data/sail*_{coupled,uncoupled}.h5 (run outcome), simulation/
Writes:  Results/stiffness_and_rates_numbers.txt
Run:     python stiffness_and_rates.py
"""
from __future__ import annotations

import contextlib
import io
import json

import h5py
import numpy as np

import note7_lib as L
from cda_solver import build_cda_matrix_cache  # noqa: E402  (simulation/ on sys.path via note7_lib)
from diagnostics_runner import run_stiffness_point  # noqa: E402
from particles import init_particles  # noqa: E402

OUT = L.RESULTS / "stiffness_and_rates_numbers.txt"
S = np.diag([1.0, -1.0])
SMALL_R_UM = 10.0


def rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b) / np.abs(a)))


def rk4_factor(z: complex) -> complex:
    """Amplification factor of one classical RK4 step for dy/dt = (z / dt) y."""
    return 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24


def run_stays(sail: int, coupled: bool) -> bool:
    with h5py.File(L.run_file(sail, coupled), "r") as h:
        r, q = h["sail_state/r_com"][:], h["sail_state/q"][:]
    tilt = np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1.0, 1.0)))
    return not ((np.hypot(r[:, 0], r[:, 1]) > L.R_UM * 1e-6).any() or (tilt > 45.0).any())


def small_sail(lines: list):
    lines.append(f"== Small sail (R = {SMALL_R_UM:g} um, d = 2.09 um, theta = 30 deg, same beam), computed here ==")
    r_saved = L.R_UM
    L.R_UM = SMALL_R_UM
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for coupled in (False, True):
                cfg_u = L.equilibrium_config(2.09, 30.0, coupled, polarization="unpolarized")
                cfg_l = L.equilibrium_config(2.09, 30.0, coupled, polarization="linear", field_angle_deg=90.0)
                particles = init_particles(cfg_u)
                cache = build_cda_matrix_cache(particles, cfg_u) if coupled else None
                step = float(np.radians(L.DTHETA_DEG))
                kx, ky = L.direct_blocks(run_stiffness_point(cfg_u, matrix_cache=cache, particles=particles, dtheta_rad=step))
                ku = L.unpolarized_block(run_stiffness_point(cfg_l, matrix_cache=cache, particles=particles, dtheta_rad=step))
                lines.append(f"{'with' if coupled else 'without'} coupling (N = {len(particles['pos_body'])}): "
                             f"max relative difference, mean of two solves vs block from one polarization = {rel_diff(kx, ku):.1e}; "
                             f"K_y vs S K_x S = {rel_diff(kx, S @ ky @ S):.1e}")
    finally:
        L.R_UM = r_saved
    lines.append("")


def own_torque_share(lines: list):
    """Without coupling: K_x with the thrusters' own torques left out of the net torque, against the full K_x."""
    lines.append("== Share of the thrusters' own torques in K_x, without coupling (computed here) ==")
    step = float(np.radians(L.DTHETA_DEG))
    worst = np.zeros((2, 2))
    for sail, (d, th) in L.SAILS.items():
        cfg = L.equilibrium_config(d, th, False)
        particles = init_particles(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            full, _ = L.direct_blocks(run_stiffness_point(cfg, particles=particles, dtheta_rad=step))
            bare, _ = L.direct_blocks(run_stiffness_point(cfg.with_updates(include_dipole_torque=False),
                                                          particles=particles, dtheta_rad=step))
        change = np.abs(bare / full - 1.0)
        worst = np.maximum(worst, change)
        lines.append(f"sail {sail}: relative change of K_xx, K_xb, K_bx, K_bb when the own torques are left out = "
                     f"{change[0, 0]:.1e}, {change[0, 1]:.1e}, {change[1, 0]:.1e}, {change[1, 1]:.1e}; "
                     f"verdict unchanged: {L.block_summary(bare)['stable'] == L.block_summary(full)['stable']}")
    lines.append(f"largest over the four sails: K_bx {100 * worst[1, 0]:.2f} %, K_bb {100 * worst[1, 1]:.2f} % "
                 f"(the force entries K_xx, K_xb do not depend on the torque model: {worst[0].max():.0e})")
    lines.append("")


def step_convergence(lines: list):
    """K_x of the stability map (one polarization, averaged block) for half and twice the finite-difference steps."""
    data = json.loads((L.DATA / "stiffness_step_convergence.json").read_text())
    lines.append("== Dependence of K_x on the finite-difference steps (Data/stiffness_step_convergence.json) ==")
    lines.append(f"steps of the paper: displacement {data['dx_fraction_of_w0']:g} w0, tilt {data['dtheta_deg']:g} deg; both halved and both doubled")
    worst = {False: {"0.5": 0.0, "2": 0.0}, True: {"0.5": 0.0, "2": 0.0}}
    same = True
    for name, v in data["sails"].items():
        K = {sc: L.unpolarized_block(r) for sc, r in v["steps"].items()}
        verdicts = [L.block_summary(K[sc])["stable"] for sc in ("0.5", "1", "2")]
        same &= len(set(verdicts)) == 1
        ch = {sc: np.abs(K[sc] / K["1"] - 1.0) for sc in ("0.5", "2")}
        for sc in ch:
            worst[v["coupled"]][sc] = max(worst[v["coupled"]][sc], float(ch[sc].max()))
        lines.append(f"sail {v['sail']} {'with' if v['coupled'] else 'without'} coupling: relative change of K_xx, K_xb, K_bx, K_bb: "
                     f"halved {ch['0.5'][0, 0]:.1e}, {ch['0.5'][0, 1]:.1e}, {ch['0.5'][1, 0]:.1e}, {ch['0.5'][1, 1]:.1e}; "
                     f"doubled {ch['2'][0, 0]:.1e}, {ch['2'][0, 1]:.1e}, {ch['2'][1, 0]:.1e}, {ch['2'][1, 1]:.1e}; "
                     f"verdicts (halved, paper, doubled): {', '.join('stable' if x else 'unstable' for x in verdicts)}")
    lines.append(f"largest relative change of an entry: without coupling {100 * worst[False]['0.5']:.3f} % (halved), {100 * worst[False]['2']:.3f} % (doubled); "
                 f"with coupling {100 * worst[True]['0.5']:.1f} % (halved), {100 * worst[True]['2']:.1f} % (doubled)")
    lines.append(f"verdict independent of the step in all {len(data['sails'])} cases: {same}")
    lines.append("")


def main():
    data = json.loads((L.DATA / "sail_stiffness.json").read_text())
    lines = ["Supplementary Note 7: stiffness blocks, verdicts and rates of the Fig. 3 sails (stiffness_and_rates.py)", "",
             f"displacement step 0.01 w0 = {0.01 * data['w0_um']:g} um, tilt step {data['dtheta_deg']:g} deg; "
             f"RK4 step dt = {L.DT * 1e6:g} us, {int(round(L.T_END / L.DT))} steps in {L.T_END * 1e3:g} ms", ""]
    worst = {False: [0.0, 0.0], True: [0.0, 0.0]}
    agree = 0
    asym = {False: 0.0, True: 0.0}
    table = []
    for name, s in data["sails"].items():
        sail, coupled = s["sail"], s["coupled"]
        kx, ky = L.direct_blocks(s["direct_unpolarized"])
        ku = L.unpolarized_block(s["linear_E_along_y"])
        a, b = L.block_summary(kx), L.block_summary(ku)
        d1, d2 = rel_diff(kx, ku), rel_diff(kx, S @ ky @ S)
        worst[coupled][0] = max(worst[coupled][0], d1)
        worst[coupled][1] = max(worst[coupled][1], d2)
        stays = run_stays(sail, coupled)
        agree += (a["stable"] == stays) and (b["stable"] == stays)
        lines += [f"== sail {sail} (d = {s['d_um']:.2f} um, theta = {s['theta_deg']:.0f} deg) {'with' if coupled else 'without'} coupling, "
                  f"N = {int(s['direct_unpolarized']['n_particles'])} ==",
                  f"K_x, mean of two solves:        K_xx = {kx[0, 0]:.4e} s^-2, K_xb = {kx[0, 1]:.4e} m s^-2 rad^-1, "
                  f"K_bx = {kx[1, 0]:.4e} rad m^-1 s^-2, K_bb = {kx[1, 1]:.4e} s^-2",
                  f"K_x, from one polarization:     K_xx = {ku[0, 0]:.4e} s^-2, K_xb = {ku[0, 1]:.4e} m s^-2 rad^-1, "
                  f"K_bx = {ku[1, 0]:.4e} rad m^-1 s^-2, K_bb = {ku[1, 1]:.4e} s^-2",
                  f"largest element-wise relative difference between the two = {d1:.1e}; between K_x and S K_y S = {d2:.1e}",
                  f"tr K_x = {a['tr']:.4e} s^-2, det K_x = {a['det']:.4e} s^-4, discriminant = {a['disc']:.4e} s^-4; mu = "
                  + ", ".join(f"{m.real:.4e}{m.imag:+.2e}i" for m in a["mu"]) + " s^-2",
                  f"measure max Re(lambda)/max|lambda| = {a['measure']:.1e} (mean of two solves), {b['measure']:.1e} (one polarization); "
                  f"verdict: {'stable' if a['stable'] else 'unstable'} / {'stable' if b['stable'] else 'unstable'}; "
                  f"Fig. 3 run: {'stays' if stays else 'leaves'}"]
        if a["stable"]:
            om = a["omega"]
            g = [abs(rk4_factor(1j * w * L.DT)) ** int(round(L.T_END / L.DT)) for w in om]
            lines.append(f"oscillation frequencies = {om[0]:.4e}, {om[1]:.4e} rad/s (periods {2 * np.pi / om[0] * 1e3:.3f}, "
                         f"{2 * np.pi / om[1] * 1e3:.3f} ms; {2 * np.pi / om[0] / L.DT:.0f} and {2 * np.pi / om[1] / L.DT:.0f} steps per period); "
                         f"omega dt = {om[0] * L.DT:.3f}, {om[1] * L.DT:.4f}; RK4 amplitude factor over the run = {g[0]:.4f}, {g[1]:.6f}; "
                         f"fast period / storage interval = {2 * np.pi / om[0] / L.DT_SAVE:.2f}")
            table.append((sail, coupled, "stable", f"{om[0]:.3e}", f"{om[1]:.3e}"))
        else:
            gam = a["growth"]
            lines.append(f"largest growth rate = {gam:.4e} 1/s (e-folding time {1e6 / gam:.1f} us); growth rate * dt = {gam * L.DT:.4f}; "
                         f"RK4 factor per step {abs(rk4_factor(gam * L.DT)):.6f} against exp = {np.exp(gam * L.DT):.6f} "
                         f"(relative error {abs(rk4_factor(gam * L.DT)) / np.exp(gam * L.DT) - 1:.1e} per step)"
                         + (f"; oscillation frequency of the growing mode = {a['omega'][0]:.4e} rad/s" if a["omega"][0] > 0 else ""))
            table.append((sail, coupled, "unstable", f"{gam:.3e}", "-"))
        lin_x, lin_y = L.direct_blocks(s["linear_E_along_y"])
        lines.append(f"for comparison, E along y alone: (x, beta) block {'stable' if L.block_summary(lin_x)['stable'] else 'unstable'}, "
                     f"(y, alpha) block {'stable' if L.block_summary(lin_y)['stable'] else 'unstable'}")
        F, T = np.array(s["launch_F_total"]), np.array(s["launch_tau_total"])
        ratio = max(abs(F[1]) / abs(F[0]), abs(T[0]) / abs(T[1]), abs(T[2]) / abs(T[1]))
        asym[coupled] = max(asym[coupled], ratio)
        lines += [f"launch state (x = 5 um, beta = 0.5 deg): F = ({F[0]:.3e}, {F[1]:.1e}, {F[2]:.3e}) N, tau = ({T[0]:.1e}, {T[1]:.3e}, {T[2]:.1e}) N m; "
                  f"|F_y/F_x| = {abs(F[1] / F[0]):.1e}, |tau_x/tau_y| = {abs(T[0] / T[1]):.1e}, |tau_z/tau_y| = {abs(T[2] / T[1]):.1e}; "
                  f"axial acceleration F_z/m = {F[2] / s['mass']:.0f} m/s^2",
                  f"equilibrium: F_z = {s['direct_unpolarized']['Fz']:.4e} N, |F_x|/F_z = {abs(s['direct_unpolarized']['Fx0']) / s['direct_unpolarized']['Fz']:.1e}", ""]
    lines += ["== Summary ==",
              f"two treatments of unpolarized light, largest element-wise relative difference of K_x: "
              f"{worst[False][0]:.0e} without coupling, {worst[True][0]:.0e} with coupling",
              f"K_y against S K_x S (mean of two solves): {worst[False][1]:.0e} without coupling, {worst[True][1]:.0e} with coupling",
              f"mirror-forbidden components at the launch state relative to the allowed ones: at most {asym[False]:.0e} without coupling, "
              f"{asym[True]:.0e} with coupling",
              f"verdicts of both treatments equal the outcome of the run in {agree} of {len(data['sails'])} cases", "",
              "sail, coupling, verdict, (largest growth rate [1/s]) or (omega_fast, omega_slow [rad/s]):"]
    lines += [f"  {sail}  {'with   ' if coupled else 'without'}  {v:8s}  {x1}  {x2}" for sail, coupled, v, x1, x2 in table]
    lines.append("")
    small_sail(lines)
    own_torque_share(lines)
    step_convergence(lines)
    L.RESULTS.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
