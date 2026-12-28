"""Settings and run statistics quoted in Supplementary Note 7 (Sections 1, 2, 4, 5 and 7).

Produces every number of the Note that follows from the configuration of the calculations and from
the stored Fig. 3 data:

  * beam: power, peak intensity, field amplitude, intensity at the sail rim, Rayleigh range;
  * sail: membrane mass and moments of inertia, mass of the thrusters and their mass fraction
    (density of silicon assumed, see ``note7_lib.SILICON_DENSITY``);
  * polarizabilities used by the solver against Table 1 of the paper;
  * the eight time-domain runs of Fig. 3: check that the configuration stored in each file equals
    ``note7_lib.sail_config``; number of thrusters, steps, stored samples, how each run ended; the
    first stored sample; the times at which each unstable sail passes the tilt and distance
    thresholds, counted from launch and from the first stored sample; excursions of the stable
    runs; axial travel;
  * the stability boundaries of Fig. 3c (bisection brackets, boundary values) and the verdict they
    give for the four sails, against the outcome of the runs;
  * the settings of Fig. 1e (from the scripts of ../Fig1) with the numbers of its motion, and those of Fig. 4 (from its data file).

Reads:   ../Fig3/Data/sail*_{coupled,uncoupled}.h5, ../Fig3/Data/stability_boundaries.npz,
         ../Fig1/ (panel_e_sail_dynamics.py, data_generation/run_sail_dynamics.py, Data/sail_dynamics_coupled_*.npz), ../Fig4/Data/*.npz (grid of the tilt maps),
         simulation/configs/optimized_disk_config.py
Writes:  Results/model_settings_numbers.txt
Run:     python model_settings.py
"""
from __future__ import annotations

import inspect
import json
import sys

import h5py
import numpy as np

import note7_lib as L
import cda_solver  # noqa: E402  (simulation/ is on sys.path through note7_lib)
from constants import C0, EPS0, MU0  # noqa: E402
from particles import particle_grid_body_positions  # noqa: E402

OUT = L.RESULTS / "model_settings_numbers.txt"
TABLE1_VOLUME = {            # Table 1 of the paper, polarizability volumes in 1e6 nm^3
    "ee_perp": 3.537 + 4.506j, "ee_parallel": 3.286 + 2.075j,
    "mm_perp": -3.053 + 5.613j, "mm_parallel": -2.886 + 1.421j}
TILT_THRESHOLD_DEG = 45.0


def tilt_from_normal_deg(q: np.ndarray) -> np.ndarray:
    """Angle between the sail normal and the beam axis z (q scalar-last)."""
    return np.degrees(np.arccos(np.clip(1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1.0, 1.0)))


def tilt_about_y_deg(q: np.ndarray) -> np.ndarray:
    """beta: rotation of the sail normal about y (positive: the normal leans toward +x)."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.degrees(np.arctan2(2 * (x * z + y * w), 1 - 2 * (x * x + y * y)))


def first_time(t: np.ndarray, mask: np.ndarray):
    return float(t[np.argmax(mask)]) if mask.any() else None


def fmt_ms(v) -> str:
    return "never" if v is None else f"{v * 1e3:.1f} ms"


def beam_and_sail(lines: list):
    mod = L.load_disk_module()
    cfg = L.sail_config(4, True)
    lam, w0, P, R = cfg.wavelength, cfg.beam_waist, cfg.beam_power, cfg.sail_radius
    k = 2 * np.pi / lam
    i0 = 2 * P / (np.pi * w0 ** 2)
    e0 = np.sqrt(4 * P / (np.pi * w0 ** 2 * EPS0 * C0))
    lines += ["== Beam (as coded in simulation/fields.py, beam_model = collimated_gaussian) ==",
              f"wavelength lambda0 = {lam * 1e9:.1f} nm; k = 2 pi / lambda0 = {k:.6e} 1/m; omega = {cfg.omega:.6e} rad/s",
              f"1/e^2 intensity radius w0 = {w0 * 1e6:.1f} um; power P = {P:.4f} W",
              f"peak intensity I0 = 2 P / (pi w0^2) = {i0:.4e} W/m^2",
              f"field amplitude E0 = sqrt(4 P / (pi w0^2 eps0 c)) = {e0:.4e} V/m  (check: eps0 c E0^2 / 2 = {0.5 * EPS0 * C0 * e0 ** 2:.4e} W/m^2)",
              f"intensity at the sail rim relative to the axis, exp(-2 R^2 / w0^2) = {np.exp(-2 * R ** 2 / w0 ** 2):.4f}"
              f"  ({100 * (1 - np.exp(-2 * R ** 2 / w0 ** 2)):.1f} % lower)",
              f"Rayleigh range of a focused beam of this radius, pi w0^2 / lambda0 = {np.pi * w0 ** 2 / lam:.3f} m (not modelled: the beam is collimated)",
              f"finite-difference step of the incident-field gradient = {cfg.field_gradient_step * 1e9:.1f} nm; "
              f"k * step = {k * cfg.field_gradient_step:.2e}",
              f"finite-difference step of the gradient of the Green's tensors (default of cda_solver.green_gradient_flat) = "
              f"{inspect.signature(cda_solver.green_gradient_flat).parameters['h'].default * 1e9:.1f} nm",
              ""]
    vol = np.pi * mod.DISK_RADIUS ** 2 * mod.DISK_HEIGHT
    m_thruster = L.SILICON_DENSITY * vol
    lines += ["== Sail ==",
              f"membrane: thickness {mod.MEMBRANE_HEIGHT * 1e9:.0f} nm, density {mod.MASS_DENSITY_VOLUMETRIC:.0f} kg/m^3, "
              f"areal density {mod.AREAL_DENSITY:.3e} kg/m^2",
              f"R = {R * 1e6:.1f} um; m = areal density * pi R^2 = {cfg.mass:.4e} kg",
              f"I_xx = I_yy = m R^2 / 4 = {cfg.moment_of_inertia[0, 0]:.4e} kg m^2 (ratio to m R^2 / 4: "
              f"{cfg.moment_of_inertia[0, 0] / (cfg.mass * R ** 2 / 4):.12f}); "
              f"I_zz = m R^2 / 2 = {cfg.moment_of_inertia[2, 2]:.4e} kg m^2",
              f"thruster: radius {mod.DISK_RADIUS * 1e9:.1f} nm, height {mod.DISK_HEIGHT * 1e9:.1f} nm, "
              f"volume {vol * 1e27 / 1e6:.2f}e6 nm^3; with rho_Si = {L.SILICON_DENSITY:.0f} kg/m^3 (assumed) "
              f"mass per thruster = {m_thruster:.3e} kg"]
    for sail in (1, 4):
        d = L.SAILS[sail][0]
        n = len(particle_grid_body_positions(L.sail_config(sail, True)))
        lines.append(f"d = {d:.2f} um: N = {n}; N is a multiple of 4: {n % 4 == 0}; mass of the thrusters = {n * m_thruster:.3e} kg "
                     f"= {100 * n * m_thruster / cfg.mass:.2f} % of m; neglecting it changes the rates by "
                     f"about {100 * (1 - 1 / np.sqrt(1 + n * m_thruster / cfg.mass)):.1f} % (rates scale as m^-1/2)")
    lines.append("")
    lines.append("== Polarizabilities used by the solver (volume units, 1e6 nm^3) against Table 1 ==")
    to_vol = {"ee": 1.0 / (4 * np.pi * EPS0), "mm": MU0 / (4 * np.pi)}
    worst = 0.0
    for key, tab in TABLE1_VOLUME.items():
        a = complex(getattr(cfg, f"uniaxial_alpha_{key}_re"), getattr(cfg, f"uniaxial_alpha_{key}_im"))
        v = a * to_vol[key[:2]] / 1e-21
        rel = abs(v - tab) / abs(tab)
        worst = max(worst, rel)
        norm = 2 * k ** 3 / 3 * v * 1e-21
        lines.append(f"alpha_{key}: solver {v.real:+.3f}{v.imag:+.3f}i; Table 1 {tab.real:+.3f}{tab.imag:+.3f}i; "
                     f"|difference| / |Table 1| = {100 * rel:.2f} %; (2 k^3 / 3) alpha = {norm.real:+.4f}{norm.imag:+.4f}i")
    lines += [f"largest relative difference = {100 * worst:.2f} % (the solver uses the values rounded to three significant figures)", ""]
    return cfg


def runs(lines: list) -> dict:
    lines.append("== Time-domain runs of Fig. 3 (../Fig3/Data) ==")
    r_sail, w0 = L.R_UM * 1e-6, L.W0_UM * 1e-6
    r_stop = 10 * w0 + r_sail
    lines.append(f"automatic stop: lateral distance > 10 w0 + R = {r_stop * 1e3:.2f} mm, tested after every step")
    lines.append(f"launch state: x = {L.X0 * 1e6:.1f} um, y = z = 0, at rest, sail turned by {L.TILT0_DEG} deg about +y "
                 f"(normal = (sin, 0, cos) of {L.TILT0_DEG} deg: leans toward +x, the side of the displacement)")
    lam_over_r = np.degrees(L.load_disk_module().config.wavelength / r_sail)
    lines.append(f"tilt over which the incident phase across one sail radius changes by 2 pi: lambda0 / R = {lam_over_r:.2f} deg; "
                 f"launch tilt = {L.TILT0_DEG / lam_over_r:.2f} of it; tilt step of the stiffness = {L.DTHETA_DEG / lam_over_r:.3f} of it; "
                 f"launch displacement = {L.X0 / r_sail:.2f} R = {L.X0 / w0:.4f} w0; displacement step of the stiffness = "
                 f"{0.01 * w0 / r_sail:.2f} R")
    verdict = {}
    for sail in L.SAILS:
        for coupled in (False, True):
            name = f"sail {sail} {'with' if coupled else 'without'} coupling"
            with h5py.File(L.run_file(sail, coupled), "r") as h:
                stored = json.loads(h["metadata/config_json"][()])
                t = h["time/t"][:]
                r = h["sail_state/r_com"][:]
                v = h["sail_state/v_com"][:]
                q = h["sail_state/q"][:]
                n = int(h["metadata/n_particles"][()])
                dt_sim, dt_save = float(h["metadata/dt_sim"][()]), float(h["metadata/dt_save"][()])
            # the stored configuration equals note7_lib.sail_config
            mine = L.sail_config(sail, coupled).to_json_dict()
            assert set(mine) == set(stored), set(mine) ^ set(stored)
            for key, val in stored.items():
                a, b = np.asarray(val), np.asarray(mine[key])
                if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
                    assert np.allclose(a, b, rtol=1e-12, atol=0.0), (name, key, val, mine[key])
                else:
                    assert val == mine[key], (name, key, val, mine[key])
            rxy = np.hypot(r[:, 0], r[:, 1])
            tilt, beta = tilt_from_normal_deg(q), tilt_about_y_deg(q)
            left = bool((rxy > r_sail).any() or (tilt > TILT_THRESHOLD_DEG).any())
            verdict[(sail, coupled)] = not left
            n_steps = int(round(t[-1] / dt_sim))
            if not left:
                end = f"completed {t[-1] * 1e3:.1f} ms"
            elif rxy[-1] + np.hypot(v[-1, 0], v[-1, 1]) * dt_save > r_stop:
                # the stop is tested after every step, the state is stored every dt_save: the
                # last stored sample is less than one storage interval short of the stop distance
                end = (f"automatic stop after the sample at {t[-1] * 1e3:.1f} ms (last stored distance {rxy[-1] * 1e3:.3f} mm, "
                       f"lateral speed {np.hypot(v[-1, 0], v[-1, 1]):.2f} m/s)")
            else:
                end = (f"ends at {t[-1] * 1e3:.1f} ms, before the automatic stop (distance {rxy[-1] * 1e3:.3f} mm = "
                       f"{rxy[-1] / w0:.2f} w0): interrupted by hand")
            lines.append(f"{name}: d = {stored['particle_spacing'] * 1e6:.2f} um, theta = {-np.degrees(stored['theta']):.0f} deg, "
                         f"N = {n}, config = note7_lib.sail_config: True, dt = {dt_sim * 1e6:g} us, stored every "
                         f"{dt_save * 1e6:g} us; {n_steps} steps, {len(t)} stored samples, first at {t[0] * 1e3:.1f} ms; {end}")
            lines.append(f"    first stored sample (t = {t[0] * 1e3:.1f} ms): x = {r[0, 0] * 1e6:.2f} um, |y| = {abs(r[0, 1]) * 1e6:.1e} um, "
                         f"beta = {beta[0]:+.2f} deg")
            if left:
                t45 = first_time(t, tilt > TILT_THRESHOLD_DEG)
                rows = [("tilt > 45 deg", t45), ("tilt > 90 deg", first_time(t, tilt > 90.0)),
                        ("distance > R", first_time(t, rxy > r_sail)), ("distance > 2R", first_time(t, rxy > 2 * r_sail)),
                        ("distance > 3R", first_time(t, rxy > 3 * r_sail)), ("distance > w0", first_time(t, rxy > w0))]
                lines.append("    first stored sample beyond each threshold, time since launch [time since the first stored sample]: "
                             + "; ".join(f"{lab}: {fmt_ms(tv)} [{fmt_ms(None if tv is None else tv - t[0])}]" for lab, tv in rows))
                i = int(np.argmax(tilt > TILT_THRESHOLD_DEG))
                lines.append(f"    at the first sample with tilt > 45 deg: tilt = {tilt[i]:.1f} deg, distance = {rxy[i] * 1e6:.1f} um "
                             f"= {rxy[i] / r_sail:.2f} R; previous sample: tilt = {tilt[i - 1]:.1f} deg")
                lines.append(f"    largest |x| = {abs(r[:, 0]).max() * 1e6:.0f} um, largest |y| = {abs(r[:, 1]).max() * 1e6:.1e} um over the stored run")
            else:
                lines.append(f"    over {t[-1] * 1e3:.0f} ms: max |x| = {abs(r[:, 0]).max() * 1e6:.2f} um, max |y| = {abs(r[:, 1]).max() * 1e6:.1e} um, "
                             f"max tilt = {tilt.max():.2f} deg; axial travel z = {r[-1, 2]:.2f} m, final axial speed = {v[-1, 2]:.0f} m/s")
    lines.append("")
    return verdict


def boundaries(lines: list, run_verdict: dict):
    m = np.load(L.FIG3_DATA / "stability_boundaries.npz")
    lines.append("== Stability boundaries of Fig. 3c (../Fig3/Data/stability_boundaries.npz) ==")
    lines.append(f"tilt step of the stiffness = {float(m['dtheta_deg']):g} deg; displacement step = 0.01 w0 = {0.01 * L.W0_UM:.1f} um; "
                 f"tolerance on max Re(lambda)/max|lambda| = {L.STABILITY_TOL:g}")
    for key, axis, unit, scale in (("theta_c", "theta", "deg", 1.0), ("d_hi", "d", "nm", 1e3), ("d_lo", "d", "nm", 1e3)):
        h = m[f"history_{key}"]                           # (lines, steps, [value, stable, measure])
        steps = h.shape[1]
        first_width = 4.0 * np.abs(h[:, 1, 0] - h[:, 0, 0])
        final_width = first_width / 2 ** steps
        stable_seen, unstable_seen = h[:, :, 1].any(axis=1), (h[:, :, 1] == 0).any(axis=1)
        lines.append(f"{key}: {h.shape[0]} bisections of {steps} halvings; first bracket {first_width.max() * scale:g} {unit} wide, "
                     f"final bracket {final_width.max() * scale:.4g} {unit} (reported value = its centre, +-{0.5 * final_width.max() * scale:.3g} {unit}); "
                     f"both verdicts met inside every bracket: {bool((stable_seen & unstable_seen).all())}")
    th_c = m["theta_c"]
    lines.append(f"without coupling: theta_c = {', '.join(f'{v:.4f}' for v in th_c)} deg at d = "
                 f"{', '.join(f'{v:.3f}' for v in m['d_cols'])} um (stable above); to two decimals {th_c.mean():.2f} deg")
    h = m["history_theta_c"]
    inward = -h[:, :, 0]                                  # the solver's theta is minus the inward tilt
    lo = np.where(h[:, :, 1] == 0, inward, -np.inf).max(axis=1)           # largest unstable inward tilt
    hi = np.where(h[:, :, 1] == 1, inward, np.inf).min(axis=1)            # smallest stable inward tilt
    lines.append(f"    final bracket at every d: unstable at {lo.max():.3f} deg, stable at {hi.min():.3f} deg "
                 f"(all columns identical: {bool(np.ptp(lo) == 0 and np.ptp(hi) == 0)})")
    lines.append(f"with coupling, theta = {', '.join(f'{v:.0f}' for v in m['theta_rows'])} deg:")
    lines.append(f"    upper edge d_hi = {', '.join(f'{v:.4f}' for v in m['d_hi'])} um  (range {m['d_hi'].min():.4f}-{m['d_hi'].max():.4f})")
    lines.append(f"    lower edge d_lo = {', '.join(f'{v:.4f}' for v in m['d_lo'])} um  (range {m['d_lo'].min():.4f}-{m['d_lo'].max():.4f})")
    lines.append(f"    band width d_hi - d_lo = {(m['d_hi'] - m['d_lo']).min() * 1e3:.1f}-{(m['d_hi'] - m['d_lo']).max() * 1e3:.1f} nm; "
                 f"plotted window d = {m['d_range'][0]:.3f}-{m['d_range'][1]:.3f} um, theta = {m['theta_range'][0]:.0f}-{m['theta_range'][1]:.0f} deg")
    lines.append("verdict of the map (boundaries interpolated linearly) against the outcome of the runs:")
    agree = 0
    for sail, (d, th) in L.SAILS.items():
        unc = th > np.interp(d, m["d_cols"], th_c)
        cpl = np.interp(th, m["theta_rows"], m["d_lo"]) < d < np.interp(th, m["theta_rows"], m["d_hi"])
        for coupled, stable_map in ((False, unc), (True, cpl)):
            ok = bool(stable_map) == run_verdict[(sail, coupled)]
            agree += ok
            lines.append(f"    sail {sail} (d = {d:.2f} um, theta = {th:.0f} deg) {'with' if coupled else 'without'} coupling: map "
                         f"{'stable' if stable_map else 'unstable'}, run {'stays' if run_verdict[(sail, coupled)] else 'leaves'}: "
                         f"{'agree' if ok else 'DISAGREE'}")
    lines += [f"agreement: {agree} of 8", ""]


def fig1e(lines: list):
    """Settings of the Fig. 1e runs (from the scripts that define them) and the numbers of the stored motion."""
    folder = L.REPO / "manuscript" / "Fig1"
    sys.path.insert(0, str(folder / "data_generation"))
    import run_sail_dynamics as G
    M = G.M
    pos = M.lattice()
    mass, _ = M.inertia(len(pos))
    lines += ["== Fig. 1e (rigid sail of coupled thrusters under a uniform unpolarized plane wave) ==",
              "source: ../Fig1/panel_e_sail_dynamics.py, ../Fig1/data_generation/run_sail_dynamics.py",
              f"uniform intensity = {M.INTENSITY:.1e} W/m^2 (E0 = sqrt(2 I / (eps0 c)) = {M.E0:.3e} V/m); collimated Gaussian beam "
              f"with a waist of {G.WAIST:g} m: relative intensity drop at the rim = {2 * (M.R_UM * 1e-6 / G.WAIST) ** 2:.1e}",
              f"R = {M.R_UM:g} um; d = {M.D_UM:g} um, lattice shifted by d/2: N = {len(pos)}; thruster tilt = {M.TILT_DEG:g} deg; m = {mass:.4e} kg",
              f"RK4 step = {G.DT * 1e9:g} ns; duration = {G.T_END * 1e6:g} us ({int(round(G.T_END / G.DT))} steps); stored every {G.SAVE * 1e6:g} us"]
    with np.load(M.TRACES) as z:
        for name in M.MAIN:
            for key, label in (("s", "with coupling"), ("s_uncoupled", "without coupling")):
                r, rot = z[f"{name}_{key}"][:, :3] * 1e6, np.degrees(M.rotvec(z[f"{name}_{key}"][:, 6:10]))
                lines.append(f"{name}, {label}: at the end x = {r[-1, 0]:.2f} um, z = {r[-1, 2]:.1f} um, theta_z = {rot[-1, 2]:.2f} deg; largest "
                             f"|x|, |y| = {abs(r[:, 0]).max():.1e}, {abs(r[:, 1]).max():.1e} um; largest |theta_x|, |theta_y|, |theta_z| = "
                             + ", ".join(f"{v:.1e}" for v in abs(rot).max(0)) + " deg")
            ds = z[f"{name}_s_dt1us"] - z[f"{name}_s"]
            drot = np.degrees(M.rotvec(z[f"{name}_s_dt1us"][:, 6:10]) - M.rotvec(z[f"{name}_s"][:, 6:10]))
            lines.append(f"    with a step of 1 us instead: largest change {abs(ds[:, :3]).max() * 1e6:.1e} um, {abs(drot).max():.1e} deg")
            F0, tau0 = z[f"{name}_F0"], z[f"{name}_tau0"]
            Fu, tu, _ = M.wrench(np.array([0, 0, 0, 1.0]), M.designs(pos)[name], pos)
            lines.append(f"    at launch, with / without coupling: F_x = {F0[0]:.3e} / {Fu[0]:.3e} N, F_z = {F0[2]:.3e} / {Fu[2]:.3e} N, "
                         f"tau_y = {tau0[1]:.2e} / {tu[1]:.2e} N m, tau_z = {tau0[2]:.3e} / {tu[2]:.3e} N m")
            # the mean in-plane force of each zone against the arrow drawn on it (the direction without coupling)
            f0 = z[f"{name}_f0"]
            for mask, axis, _, lab in M.designs(pos)[name]:
                f, g = f0[mask].mean(0)[:2], M.disk_force_torque(axis)[0][:2]
                ang = np.degrees(np.arccos(np.clip(f @ g / np.linalg.norm(f) / np.linalg.norm(g), -1, 1)))
                lines.append(f"    zone {lab}: mean in-plane force per thruster {np.linalg.norm(f):.2e} N ({np.linalg.norm(g):.2e} N without "
                             f"coupling), {ang:.1f} deg from its direction without coupling")
    lines.append("")


def fig4(lines: list):
    """Grid of the tilt maps of Fig. 4, from the coupled torque-map file."""
    lines.append("== Fig. 4 (tilt-response maps) ==")
    files = sorted(p for p in (L.REPO / "manuscript" / "Fig4" / "Data").glob("*.npz")
                   if "unc" not in p.name and "torque" in p.name)
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            if not {"spacings_um", "tilts_deg", "tau_total"} <= set(z.files):
                continue
            d, b, tau = z["spacings_um"], z["tilts_deg"], z["tau_total"]
            meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        used = d >= 1.8 - 1e-9
        lines += [f"source: ../Fig4/Data/{path.name}",
                  f"stored lattice constants: {len(d)} from {d.min():.4f} to {d.max():.4f} um, step {np.diff(d).mean() * 1e3:.2f} nm; "
                  f"drawn (d >= 1.80 um): {int(used.sum())}",
                  f"sail tilts: {len(b)} from {b.min():g} to {b.max():g} deg, step {np.diff(b).mean():.3f} deg",
                  f"net torque array: shape {tau.shape}, dtype {tau.dtype}",
                  "metadata: " + json.dumps({k: meta[k] for k in sorted(meta) if isinstance(meta[k], (int, float, str))})[:600],
                  "per-thruster output of the scan (diagnostics_runner.run_tilt_force_scan, save_path): forces float32, "
                  "dipoles complex64; net force and torque float64", ""]
        return
    lines += ["(the torque-map file was not found in ../Fig4/Data)", ""]


def main():
    lines = ["Supplementary Note 7: model settings and run statistics (model_settings.py)", ""]
    beam_and_sail(lines)
    verdict = runs(lines)
    boundaries(lines, verdict)
    fig1e(lines)
    fig4(lines)
    L.RESULTS.mkdir(exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
