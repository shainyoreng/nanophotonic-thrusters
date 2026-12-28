"""Main simulation loop, progress reporting, early-stop handling (MODEL.md Section 16.2)."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

from constants import C0, EPS0
from config import SimulationConfig
from particles import init_particles
from fields import gaussian_beam_fields, beam_waist_at
from integrator import pack, unpack, integrator_step, compute_diagnostics
from cda_solver import build_cda_matrix_cache
from storage import SimulationWriter

PROGRESS_INTERVAL = 10


def report_progress(stage, step, total, eta_seconds, beam_escape_ratio, beam_escaped):
    print(json.dumps({
        "stage": stage,
        "step": step,
        "total": total,
        "pct": 100.0 * step / total if total else 100.0,
        "eta_s": eta_seconds,
        "beam_escape_ratio": beam_escape_ratio,
        "beam_escaped": beam_escaped,
    }), flush=True)


def should_stop_early(job_dir, r, config) -> bool:
    if job_dir is not None and os.path.exists(os.path.join(job_dir, "stop_requested.flag")):
        return True
    if config.auto_stop_sail_when_escaping:
        return r > 10 * config.beam_waist + config.sail_radius
    return False


def _extinction_cross_section(p, m, E_inc, B_inc, omega, e0_sq) -> float:
    """MODEL.md Section 11: sigma_ext = (k/(EPS0*|E0|^2)) *
    sum_i [Im(p_i . E_inc_i*) + Im(m_i . B_inc_i*)]."""
    if e0_sq == 0:
        return 0.0
    k = omega / C0
    contributions = np.sum(np.imag(p * np.conj(E_inc)), axis=1) + np.sum(np.imag(m * np.conj(B_inc)), axis=1)
    return float((k / (EPS0 * e0_sq)) * np.sum(contributions))


def kinetic_energy(v_com, omega_body, config) -> float:
    trans = 0.5 * config.mass * float(v_com @ v_com)
    rot = 0.5 * float(omega_body @ (config.moment_of_inertia @ omega_body))
    return trans + rot


def run_simulation(config: SimulationConfig, output_path: str, job_dir: str = None,
                    dt_save: float = None, simulation_name: str = ""):
    particles = init_particles(config)
    n_particles = particles["pos_body"].shape[0]

    dt = config.dt
    n_steps = int(round(config.simulation_time / dt))
    # Explicit argument wins; then the config field; then "every step".
    dt_save = dt_save or config.dt_save or dt
    save_every = max(1, int(round(dt_save / dt)))

    # MODEL.md Section 6.5: config.enable_cda_matrix_precomputation caches the body-frame CDA
    # matrix once (instead of rebuilding + solving the full 6N x 6N system every step) --
    # invalid (and silently ignored downstream, in integrator._particle_pipeline) whenever
    # Doppler-shifted polarizability is also on, since that breaks the rotation-covariance the
    # cache relies on. Skip building it here too, since it would just be wasted O(N^3) work.
    # The build itself (in particular the O(N^3) factorization) is reported through the same
    # progress channel as the main loop below, with step=0: a client should show this as an
    # indeterminate/busy phase, not a percentage.
    matrix_cache = None
    if config.enable_cda_matrix_precomputation and not config.enable_doppler_shifted_polarizability:
        def _matrix_cache_progress(stage):
            report_progress(f"Building CDA matrix cache: {stage}...", 0, n_steps, None, 0.0, False)
        matrix_cache = build_cda_matrix_cache(particles, config, progress_callback=_matrix_cache_progress)

    rng = np.random.default_rng(config.random_seed)
    beam_center = np.array([0.0, 0.0])

    state = pack(
        np.asarray(config.initial_position, dtype=float),
        np.asarray(config.initial_velocity, dtype=float),
        np.asarray(config.initial_orientation_quat, dtype=float),
        np.asarray(config.initial_angular_velocity, dtype=float),
    )

    writer = SimulationWriter(output_path, config, particles, dt_sim=dt, dt_save=dt_save,
                               simulation_name=simulation_name)
    e0_sq_at_focus = np.max(np.sum(np.abs(gaussian_beam_fields(
        np.zeros((1, 3)), 0.0, config, tuple(beam_center))[0]) ** 2, axis=1))

    t0 = time.time()
    report_progress("Initializing particles...", 0, n_steps, None, 0.0, False)

    escape_threshold = config.escape_beam_threshold_waists
    escape_clear = escape_threshold * config.escape_beam_hysteresis_ratio
    beam_escaped = False
    PROGRESS_MAX_SILENCE_S = 1.0  # report at least this often regardless of step count, so a
                                  # slow (e.g. fully-coupled) step never looks like a frozen UI
    last_report_time = t0

    try:
        for step in range(1, n_steps + 1):
            t = step * dt

            if config.beam_pointing_jitter_std > 0:
                beam_center = beam_center + rng.normal(0.0, config.beam_pointing_jitter_std, size=2)

            state = integrator_step(t, state, dt, config, particles, tuple(beam_center), matrix_cache)
            r_com, v_com, q, omega_body = unpack(state)

            delta_xy = r_com[0:2] - beam_center
            r_offset = float(np.linalg.norm(delta_xy))
            w_z = float(beam_waist_at(r_com[2], config))
            escape_ratio = r_offset / w_z if w_z > 0 else 0.0
            if escape_ratio > escape_threshold:
                beam_escaped = True
            elif escape_ratio < escape_clear:
                beam_escaped = False

            if step % save_every == 0:
                diag = compute_diagnostics(t, state, config, particles, tuple(beam_center), matrix_cache)
                E_inc, B_inc, _, _ = gaussian_beam_fields(diag["r_particle_lab"], t, config, tuple(beam_center))
                sigma_ext = _extinction_cross_section(
                    diag["p"], diag["m"], E_inc, B_inc, config.omega, e0_sq_at_focus)
                energy = kinetic_energy(v_com, omega_body, config)
                writer.append_step(
                    t, r_com, v_com, q, omega_body,
                    diag["F_total"], diag["tau_total"], diag["F_particle"],
                    diag["p"], diag["m"], energy, sigma_ext,
                )

            now = time.time()
            if (step % PROGRESS_INTERVAL == 0 or step == n_steps
                    or now - last_report_time >= PROGRESS_MAX_SILENCE_S):
                elapsed = now - t0
                eta = elapsed / step * (n_steps - step)
                report_progress(
                    f"CDA step {step}/{n_steps}", step, n_steps, eta, escape_ratio, beam_escaped)
                last_report_time = now

            r_full = float(np.linalg.norm(r_com[0:2] - beam_center))
            if should_stop_early(job_dir, r_full, config):
                break
    finally:
        writer.close()

    report_progress("Saving output...", n_steps, n_steps, 0.0, escape_ratio if n_steps else 0.0, beam_escaped)
    print(json.dumps({"status": "done", "output_path": output_path, "duration_s": time.time() - t0}), flush=True)
    return output_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--job-dir", default=None)
    parser.add_argument("--config-json", default=None,
                         help="Inline JSON config overrides. On Windows/PowerShell, prefer "
                              "--config-json-file instead -- shell quoting of embedded double "
                              "quotes to a native .exe is unreliable (see README.md Section 2).")
    parser.add_argument("--config-json-file", default=None,
                         help="Path to a JSON file of config overrides. Avoids all shell-"
                              "quoting issues; this is the recommended option on Windows.")
    parser.add_argument("--name", default="",
                         help="Simulation name, stored in the output HDF5's metadata and used "
                              "by the GUI for plot titles and default filenames.")
    args = parser.parse_args()

    cfg = SimulationConfig()
    overrides = None
    if args.config_json_file:
        # utf-8-sig strips a leading BOM if present -- Windows PowerShell's `Out-File
        # -Encoding utf8` writes one, and plain utf-8 decoding would otherwise choke on it.
        with open(args.config_json_file, "r", encoding="utf-8-sig") as f:
            overrides = json.load(f)
    elif args.config_json:
        overrides = json.loads(args.config_json)
    if overrides:
        overrides.pop("omega", None)
        overrides.pop("num_particles", None)
        cfg = cfg.with_updates(**overrides)

    run_simulation(cfg, args.output, job_dir=args.job_dir, simulation_name=args.name)
