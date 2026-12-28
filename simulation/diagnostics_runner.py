"""Diagnostics jobs (MODEL.md Section 18): calculations with the full physics pipeline at one
or a few sail states, without time stepping -- stiffnesses and stability verdicts, per-thruster
responses, tilt scans, bisection for a stability boundary, and others. Each job kind is a
run_* function that can be called directly, and this file is also a command-line program that
runs one job as a standalone process -- the same way simulator.py runs a time-domain
simulation -- so that the O(N^3) CDA factorization a job needs (N can be in the thousands,
i.e. a 6N x 6N matrix more than ten thousand wide) happens on whichever machine executes this
process (the job server, when one is used -- MODEL.md Section 16.1).

Headless: writes progress as the same JSON-lines-on-stdout protocol as simulator.py
(server/job_manager.py tails this generically by looking for a "status": "done" key) and its
final result as JSON, not HDF5 -- a result holds forces, torques, stiffnesses and small arrays,
never the dense (6N)x(6N) matrix.

The job kinds used for the paper are run_stiffness_point, run_disk_response_point,
run_critical_bisection (with _bisection_measure) and run_tilt_force_scan. The local-periodic
variants (method="lpa", run_lpa_tilt_force_scan) need a module, periodic_cda, that is not
part of this repository.
"""
from __future__ import annotations

import json
import time

import numpy as np

from config import SimulationConfig
from particles import init_particles
from integrator import pack, compute_diagnostics, compute_diagnostics_batched_fixed_orientation
from cda_solver import (build_cda_matrix_cache, compute_green_functions,
                        _assemble_g6, flatten_g6, green_gradient_flat)
from quaternion import quat_multiply
from constants import C0, EPS0

# Default grids of the force-field and stability-streamline diagnostics, and the finite-
# difference steps of the stiffness / Jacobian calculations.
FORCE_FIELD_DEFAULT_GRID_SIZE = 12
STREAMLINE_DEFAULT_GRID_SIZE = 250
STREAMLINE_X_RANGE_FRACTION_OF_WAIST = 0.3
STREAMLINE_ANGLE_RANGE_DEG = 15.0
JACOBIAN_DX_FRACTION_OF_WAIST = 0.01
JACOBIAN_DTHETA_RAD = np.radians(1.0)
JACOBIAN_STEP_CHECK_MULTIPLIER = 3.0
JACOBIAN_CONVERGENCE_REL_TOL = 0.3


def report_progress(stage: str, step: int, total: int) -> None:
    print(json.dumps({
        "stage": stage, "step": step, "total": total,
        "pct": 100.0 * step / total if total else 100.0,
    }), flush=True)


# ---- JSON round-tripping for numpy arrays (real and complex) -----------------------------------

def to_jsonable(obj):
    """Recursively converts a result dict that may contain numpy arrays (including complex ones,
    which json.dumps cannot serialize at all) into plain JSON-safe types. See from_jsonable for
    the exact inverse."""
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        if np.iscomplexobj(obj):
            return {"__ndarray__": True, "complex": True, "real": obj.real.tolist(), "imag": obj.imag.tolist()}
        return {"__ndarray__": True, "complex": False, "data": obj.tolist()}
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def from_jsonable(obj):
    """Exact inverse of to_jsonable -- every array (real or complex) comes back as an actual
    np.ndarray, not a plain nested list, so callers can keep doing normal numpy operations
    (.real, np.max, matrix ops, ...) on a result that traveled through JSON/a subprocess/an SSH
    tunnel exactly as if it had never left the process that computed it."""
    if isinstance(obj, dict):
        if obj.get("__ndarray__"):
            if obj.get("complex"):
                return np.array(obj["real"]) + 1j * np.array(obj["imag"])
            return np.array(obj["data"])
        return {k: from_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [from_jsonable(v) for v in obj]
    return obj


# ---- Force field over a grid of sail positions ----------------------------------------------------

def run_force_field(config: SimulationConfig, n_grid: int, extent_um: float) -> dict:
    """Force field over the sail position: a full CDA solve (vectorized across the whole grid
    via the MODEL.md Section 6.5 matrix cache) at a grid of candidate sail COM (x,y) positions,
    orientation held fixed at initial_orientation_quat."""
    particles = init_particles(config)

    xs_um = np.linspace(-extent_um, extent_um, n_grid)
    ys_um = np.linspace(-extent_um, extent_um, n_grid)
    X_um, Y_um = np.meshgrid(xs_um, ys_um)
    total = n_grid * n_grid

    z0 = float(config.initial_position[2])
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)

    matrix_cache = None
    if not config.enable_doppler_shifted_polarizability:
        matrix_cache = build_cda_matrix_cache(
            particles, config,
            progress_callback=lambda stage: report_progress(f"Building CDA matrix cache: {stage}...", 0, total))

    if matrix_cache is not None:
        report_progress(f"Computing {total} grid points (vectorized)...", 0, total)
        r_com_batch = np.stack(
            [X_um.ravel() * 1e-6, Y_um.ravel() * 1e-6, np.full(total, z0)], axis=1)
        batched = compute_diagnostics_batched_fixed_orientation(
            0.0, r_com_batch, q0, omega0, config, particles, (0.0, 0.0), matrix_cache)
        F = batched["F_total"].reshape(n_grid, n_grid, 3)
        report_progress("Done", total, total)
    else:
        # Doppler shifting on: no matrix cache to batch against (MODEL.md Section 6.5) --
        # ordinary per-point loop.
        F = np.zeros((n_grid, n_grid, 3))
        report_every = max(1, total // 25)
        done = 0
        report_progress(f"Computing {total} grid points (Doppler shifting on -- no matrix cache)...", 0, total)
        for i in range(n_grid):
            for j in range(n_grid):
                r_com = np.array([X_um[i, j] * 1e-6, Y_um[i, j] * 1e-6, z0])
                state = pack(r_com, np.zeros(3), q0, omega0)
                diag = compute_diagnostics(0.0, state, config, particles, matrix_cache=None)
                F[i, j] = diag["F_total"]
                done += 1
                if done % report_every == 0:
                    report_progress(f"Computing {total} grid points (Doppler shifting on)...", done, total)
        report_progress("Done", total, total)

    return {"X_um": X_um, "Y_um": Y_um, "F": F}


# ---- Force/torque over (x, tilt about y), and the linearized Jacobian ----------------------------

def _single_point_diagnostics(cfg, particles, r_com, q, omega_body):
    state = pack(r_com, np.zeros(3), q, omega_body)
    diag = compute_diagnostics(0.0, state, cfg, particles, matrix_cache=None)
    return float(diag["F_total"][0]), float(diag["tau_total"][0]), float(diag["tau_total"][1])


def _tilted_q(axis_index: int, theta: float, q0: np.ndarray) -> np.ndarray:
    half = theta / 2.0
    q_tilt = np.zeros(4)
    q_tilt[axis_index] = np.sin(half)
    q_tilt[3] = np.cos(half)
    q = quat_multiply(q_tilt, q0)
    return q / np.linalg.norm(q)


def _eval_pair_same_q(cfg, particles, omega0, q, r_com_pair, cache):
    if cache is not None:
        batched = compute_diagnostics_batched_fixed_orientation(
            0.0, r_com_pair, q, omega0, cfg, particles, (0.0, 0.0), cache)
        Fx, tau_x, tau_y = batched["F_total"][:, 0], batched["tau_total"][:, 0], batched["tau_total"][:, 1]
        return (float(Fx[0]), float(tau_x[0]), float(tau_y[0])), (float(Fx[1]), float(tau_x[1]), float(tau_y[1]))
    return (_single_point_diagnostics(cfg, particles, r_com_pair[0], q, omega0),
            _single_point_diagnostics(cfg, particles, r_com_pair[1], q, omega0))


def _eval_single_q(cfg, particles, omega0, q, r_com, cache):
    if cache is not None:
        batched = compute_diagnostics_batched_fixed_orientation(
            0.0, r_com[None, :], q, omega0, cfg, particles, (0.0, 0.0), cache)
        return float(batched["F_total"][0, 0]), float(batched["tau_total"][0, 0]), float(batched["tau_total"][0, 1])
    return _single_point_diagnostics(cfg, particles, r_com, q, omega0)


def _evaluate_partials_at_step(cfg, particles, q0, omega0, y0, z0, dx, dtheta, cache):
    mass = cfg.mass
    i_xx = cfg.moment_of_inertia[0, 0]
    i_yy = cfg.moment_of_inertia[1, 1]
    r_com_0 = np.array([0.0, y0, z0])

    r_com_x = np.array([[dx, y0, z0], [-dx, y0, z0]])
    (Fx_p, taux_p, tauy_p), (Fx_m, taux_m, tauy_m) = _eval_pair_same_q(
        cfg, particles, omega0, q0, r_com_x, cache)

    Fx_typ, taux_typ, tauy_typ = _eval_single_q(cfg, particles, omega0, _tilted_q(1, dtheta, q0), r_com_0, cache)
    Fx_tym, taux_tym, tauy_tym = _eval_single_q(cfg, particles, omega0, _tilted_q(1, -dtheta, q0), r_com_0, cache)

    Fx_txp, taux_txp, tauy_txp = _eval_single_q(cfg, particles, omega0, _tilted_q(0, dtheta, q0), r_com_0, cache)
    Fx_txm, taux_txm, tauy_txm = _eval_single_q(cfg, particles, omega0, _tilted_q(0, -dtheta, q0), r_com_0, cache)

    return {
        "fxx":            (Fx_p - Fx_m) / (2 * dx) / mass,
        "fthetax_x":      (taux_p - taux_m) / (2 * dx) / i_xx,
        "fthetay_x":      (tauy_p - tauy_m) / (2 * dx) / i_yy,

        "fx_thetay":      (Fx_typ - Fx_tym) / (2 * dtheta) / mass,
        "fthetax_thetay": (taux_typ - taux_tym) / (2 * dtheta) / i_xx,
        "fthetay_thetay": (tauy_typ - tauy_tym) / (2 * dtheta) / i_yy,

        "fx_thetax":      (Fx_txp - Fx_txm) / (2 * dtheta) / mass,
        "fthetax_thetax": (taux_txp - taux_txm) / (2 * dtheta) / i_xx,
        "fthetay_thetax": (tauy_txp - tauy_txm) / (2 * dtheta) / i_yy,
    }


def compute_stability_jacobian(cfg, particles, q0, omega0, y0, z0, cache) -> dict:
    """Linearized stability Jacobian at the equilibrium (x = 0, untilted), from central
    differences of F_x, tau_x, tau_y in x, tilt_x and tilt_y, normalized by the mass and the
    moments of inertia. Every derivative is computed twice, with the base steps and with steps
    JACOBIAN_STEP_CHECK_MULTIPLIER times larger, and flagged in "unconverged" when the two
    disagree. Returned: the spin-free 4x4 first-order system of the (x, tilt_y) motion and
    the 6x6 system of (x, tilt_x, tilt_y) with the gyroscopic coupling of a sail spinning at
    omega_z, each with its eigenvalues."""
    dx = JACOBIAN_DX_FRACTION_OF_WAIST * cfg.beam_waist
    dtheta = JACOBIAN_DTHETA_RAD

    base = _evaluate_partials_at_step(cfg, particles, q0, omega0, y0, z0, dx, dtheta, cache)
    wide = _evaluate_partials_at_step(
        cfg, particles, q0, omega0, y0, z0,
        dx * JACOBIAN_STEP_CHECK_MULTIPLIER, dtheta * JACOBIAN_STEP_CHECK_MULTIPLIER, cache)

    unconverged = {}
    for key in base:
        v1, v2 = base[key], wide[key]
        denom = max(abs(v1), abs(v2), 1e-300)
        rel_diff = abs(v1 - v2) / denom
        sign_flip = (v1 > 0) != (v2 > 0) and abs(v1) > 0 and abs(v2) > 0
        unconverged[key] = bool(sign_flip or rel_diff > JACOBIAN_CONVERGENCE_REL_TOL)

    fxx, fxtheta = base["fxx"], base["fx_thetay"]
    fthetax, fthetatheta = base["fthetay_x"], base["fthetay_thetay"]
    jacobian_no_spin = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [fxx, fxtheta, 0.0, 0.0],
        [fthetax, fthetatheta, 0.0, 0.0],
    ])
    eig_no_spin = np.linalg.eigvals(jacobian_no_spin)
    c1 = (fxx - fthetatheta) ** 2 + 4 * fthetax * fxtheta
    c2 = -(fxx + fthetatheta)
    c3 = fxx * fthetatheta - fthetax * fxtheta

    i_xx = cfg.moment_of_inertia[0, 0]
    i_yy = cfg.moment_of_inertia[1, 1]
    i_zz = cfg.moment_of_inertia[2, 2]
    omega_z = float(omega0[2])
    g_x = (i_zz - i_yy) / i_xx * omega_z
    g_y = (i_xx - i_zz) / i_yy * omega_z

    jacobian_spin = np.array([
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [fxx, base["fx_thetax"], base["fx_thetay"], 0.0, 0.0, 0.0],
        [base["fthetax_x"], base["fthetax_thetax"], base["fthetax_thetay"], 0.0, 0.0, -g_x],
        [base["fthetay_x"], base["fthetay_thetax"], base["fthetay_thetay"], 0.0, -g_y, 0.0],
    ])
    eig_spin = np.linalg.eigvals(jacobian_spin)

    return {
        "base": base, "wide_step": wide, "unconverged": unconverged,
        "dx": dx, "dtheta": dtheta,
        "no_spin": {
            "fxx": fxx, "fxtheta": fxtheta, "fthetax": fthetax, "fthetatheta": fthetatheta,
            "jacobian": jacobian_no_spin, "eigenvalues": eig_no_spin, "c1": c1, "c2": c2, "c3": c3,
        },
        "spin": {
            "jacobian": jacobian_spin, "eigenvalues": eig_spin,
            "g_x": g_x, "g_y": g_y, "omega_z": omega_z,
        },
    }


def run_stability_streamline(config: SimulationConfig, n_grid: int) -> dict:
    """F_x and tau_y over a grid of (lateral offset x, tilt about the lab y axis), with ONE
    shared CDA matrix cache for the whole grid (the cache is body-frame data, independent of
    orientation, so it is built once, not once per row), plus the linearized stability
    Jacobian at the origin."""
    particles = init_particles(config)

    x_range_m = STREAMLINE_X_RANGE_FRACTION_OF_WAIST * config.beam_waist
    xs_m = np.linspace(-x_range_m, x_range_m, n_grid)
    angles_deg = np.linspace(-STREAMLINE_ANGLE_RANGE_DEG, STREAMLINE_ANGLE_RANGE_DEG, n_grid)
    angles_rad = np.radians(angles_deg)

    y0 = float(config.initial_position[1])
    z0 = float(config.initial_position[2])
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)

    Fx = np.zeros((n_grid, n_grid))
    Torque_y = np.zeros((n_grid, n_grid))
    total = n_grid * n_grid

    matrix_cache = None
    if not config.enable_doppler_shifted_polarizability:
        matrix_cache = build_cda_matrix_cache(
            particles, config,
            progress_callback=lambda stage: report_progress(f"Building CDA matrix cache: {stage}...", 0, total))

    report_progress(f"Computing {n_grid} rows...", 0, total)
    for i in range(n_grid):
        angle = angles_rad[i]
        half = angle / 2.0
        q_tilt = np.array([0.0, np.sin(half), 0.0, np.cos(half)])
        q_row = quat_multiply(q_tilt, q0)
        q_row = q_row / np.linalg.norm(q_row)

        r_com_row = np.stack([xs_m, np.full(n_grid, y0), np.full(n_grid, z0)], axis=1)

        if matrix_cache is not None:
            batched = compute_diagnostics_batched_fixed_orientation(
                0.0, r_com_row, q_row, omega0, config, particles, (0.0, 0.0), matrix_cache)
            Fx[i, :] = batched["F_total"][:, 0]
            Torque_y[i, :] = batched["tau_total"][:, 1]
        else:
            for j, x in enumerate(xs_m):
                r_com = np.array([x, y0, z0])
                state = pack(r_com, np.zeros(3), q_row, omega0)
                diag = compute_diagnostics(0.0, state, config, particles, matrix_cache=None)
                Fx[i, j] = diag["F_total"][0]
                Torque_y[i, j] = diag["tau_total"][1]
        report_progress(f"Computing row {i + 1}/{n_grid}...", (i + 1) * n_grid, total)

    report_progress("Computing linearized stability Jacobian (x, tilt_y) at the origin...", total, total)
    jacobian_result = compute_stability_jacobian(config, particles, q0, omega0, y0, z0, matrix_cache)

    # d(Torque_y)/d(tilt_y), RAW (no /i_yy) -- the same physical quantity as compute_stability_
    # jacobian's own "fthetay_thetay" entry (a first derivative of torque, i.e. a second
    # derivative of the effective potential w.r.t. tilt_y -- Torque = -dV/dtheta, so
    # d(Torque)/dtheta = -d2V/dtheta2), but evaluated at EVERY (x, tilt_y) grid point instead of
    # only at the origin, and left un-normalized by mass/moment_of_inertia. Free to compute:
    # Torque_y is already sampled at every grid point above, so this is a plain finite
    # difference over data already in hand, not a new CDA evaluation -- np.gradient's central
    # differences along the angle axis (axis=0, matching how rows are indexed by angles_rad
    # above), with one-sided differences at the two edge rows.
    #
    # This is COARSER than compute_stability_jacobian's own "fthetay_thetay" (a dedicated,
    # convergence-checked finite difference at JACOBIAN_DTHETA_RAD = 1 degree): the step size
    # here is the grid's own angle spacing, 2*STREAMLINE_ANGLE_RANGE_DEG/(n_grid-1). The two
    # agree in sign and order of magnitude, not to high precision. Use
    # compute_stability_jacobian's origin value (returned under "jacobian") when precision at
    # the origin matters; use this grid for the large-scale trend across (x, tilt_y).
    d2Ty_dthetay2 = np.gradient(Torque_y, angles_rad, axis=0)

    return {
        "x_um": xs_m * 1e6, "angle_deg": angles_deg, "Fx": Fx, "Torque_y": Torque_y,
        "d2Ty_dthetay2": d2Ty_dthetay2,
        "jacobian": jacobian_result,
    }


# ---- Reduced (no-matrix-inversion) Jacobian for a single (particle_spacing, theta) design ------
# This kind runs ONE (particle_spacing, theta) design's 5-evaluation reduced Jacobian as its
# own job, so that a parameter sweep can dispatch many of them concurrently to a job server.
REDUCED_JACOBIAN_D_LATERAL_FRACTION_OF_WAIST = 0.01
REDUCED_JACOBIAN_D_TILT_RAD = np.radians(1.0)


def _evaluate_point_full(cfg, particles, r_com, q, omega_body):
    """Like _single_point_diagnostics, but also returns Fy (needed for the y/phi_x pair below,
    which _single_point_diagnostics's own 3-value contract -- Fx, tau_x, tau_y -- doesn't
    carry)."""
    state = pack(r_com, np.zeros(3), q, omega_body)
    diag = compute_diagnostics(0.0, state, cfg, particles, matrix_cache=None)
    F, tau = diag["F_total"], diag["tau_total"]
    return float(F[0]), float(F[1]), float(tau[0]), float(tau[1])


def run_reduced_jacobian(config: SimulationConfig) -> dict:
    """5 uncached CDA solves (matrix_cache=None -- no Section 6.5 matrix cache is built, since
    each Jacobian needs only a few force evaluations): 1 shared equilibrium reference (x=0,
    phi_x=0, phi_y=0 -- this config's own
    initial_position/initial_orientation_quat) plus 2 perturbed points for the x-lateral-motion/
    tilt-about-lab-y-axis Jacobian and 2 more for the y-lateral-motion/tilt-about-lab-x-axis one.

    The reference point is measured (not assumed to be exactly zero), and both Jacobians use
    a forward difference against that measured value. Each Jacobian is the 4-value reduction
    of Ilic & Atwater, Nat. Photon. 13, 289 (2019):

        fxx = d(Fx/m)/dx, fx_phiy = d(Fx/m)/dphi_y,
        fphiy_x = d(tau_y/Iyy)/dx, fphiy_phiy = d(tau_y/Iyy)/dphi_y

    and symmetrically for (y, phi_x). Comparing the two across a (particle_spacing, theta)
    sweep is itself a check on the sail's assumed azimuthal symmetry, not just doubled work.
    """
    particles = init_particles(config)
    r0 = np.asarray(config.initial_position, dtype=float)
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)

    mass = config.mass
    i_xx = config.moment_of_inertia[0, 0]
    i_yy = config.moment_of_inertia[1, 1]
    d_lat = REDUCED_JACOBIAN_D_LATERAL_FRACTION_OF_WAIST * config.beam_waist
    d_tilt = REDUCED_JACOBIAN_D_TILT_RAD

    report_progress("Reference point (x=0, phi_x=0, phi_y=0)...", 0, 5)
    Fx0, Fy0, taux0, tauy0 = _evaluate_point_full(config, particles, r0, q0, omega0)
    report_progress("x-perturbation...", 1, 5)
    Fx1, _, _, tauy1 = _evaluate_point_full(
        config, particles, r0 + np.array([d_lat, 0.0, 0.0]), q0, omega0)
    report_progress("phi_y-perturbation...", 2, 5)
    Fx2, _, _, tauy2 = _evaluate_point_full(
        config, particles, r0, _tilted_q(1, d_tilt, q0), omega0)
    report_progress("y-perturbation...", 3, 5)
    _, Fy3, taux3, _ = _evaluate_point_full(
        config, particles, r0 + np.array([0.0, d_lat, 0.0]), q0, omega0)
    report_progress("phi_x-perturbation...", 4, 5)
    _, Fy4, taux4, _ = _evaluate_point_full(
        config, particles, r0, _tilted_q(0, d_tilt, q0), omega0)
    report_progress("Done", 5, 5)

    xphi = {
        "fxx": (Fx1 - Fx0) / d_lat / mass,
        "fx_phiy": (Fx2 - Fx0) / d_tilt / mass,
        "fphiy_x": (tauy1 - tauy0) / d_lat / i_yy,
        "fphiy_phiy": (tauy2 - tauy0) / d_tilt / i_yy,
    }
    yphi = {
        "fyy": (Fy3 - Fy0) / d_lat / mass,
        "fy_phix": (Fy4 - Fy0) / d_tilt / mass,
        "fphix_y": (taux3 - taux0) / d_lat / i_xx,
        "fphix_phix": (taux4 - taux0) / d_tilt / i_xx,
    }
    return {"xphi": xphi, "yphi": yphi,
            "ref": {"Fx0": Fx0, "Fy0": Fy0, "taux0": taux0, "tauy0": tauy0}}


def run_spacing_point(config: SimulationConfig) -> dict:
    """A single CDA solve at the config's initial state (no time stepping), plus the linearized
    stability Jacobian at the equilibrium.
    Returns the mean/spread over particles of |F_total| / |F_inc| (F_total = beam + every other
    particle's field, vector sum; |F| = sqrt(|E|^2 + c^2|B|^2)), the extinction cross section
    (simulator._extinction_cross_section, the same formula a real run saves), and the largest
    eigenvalue real part relative to the largest eigenvalue magnitude for both Jacobian models."""
    from constants import C0
    from fields import gaussian_beam_fields
    from relativity import lorentz_boost_fields
    from cda_solver import compute_green_functions, _assemble_g6
    from simulator import _extinction_cross_section

    def norm(v):
        return np.sqrt(np.sum(np.abs(v) ** 2, axis=1))

    def max_real_rel(eigenvalues):
        scale = max(float(np.max(np.abs(eigenvalues))), 1e-30)
        return float(np.max(np.real(eigenvalues))) / scale

    particles = init_particles(config)
    v_com = np.asarray(config.initial_velocity, dtype=float)
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    report_progress("Solving CDA...", 0, 2)
    state = pack(np.asarray(config.initial_position, dtype=float), v_com, q0, omega0)
    diag = compute_diagnostics(0.0, state, config, particles)
    p, m, pos_lab = diag["p"], diag["m"], diag["r_particle_lab"]

    E_inc, B_inc, _, _ = gaussian_beam_fields(pos_lab, 0.0, config)
    e0_sq = float(np.max(np.sum(np.abs(
        gaussian_beam_fields(np.zeros((1, 3)), 0.0, config)[0]) ** 2, axis=1)))
    sigma_ext = _extinction_cross_section(p, m, E_inc, B_inc, config.omega, e0_sq)

    # The solved dipoles live in the sail rest frame, so compare fields in that frame too
    # (identity for v_com = 0).
    if config.enable_relativistic_boost:
        E_inc, B_inc = lorentz_boost_fields(E_inc, B_inc, v_com)
    E_tot, B_tot = E_inc, B_inc
    if config.enable_particle_coupling:
        G_EE, G_cross = compute_green_functions(pos_lab, config.omega, config.cda_field_regime)
        scat6 = np.einsum("ijkl,jl->ik", _assemble_g6(G_EE, G_cross),
                          np.concatenate([p, m], axis=1))
        E_tot, B_tot = E_inc + scat6[:, 0:3], B_inc + scat6[:, 3:6]
    ratio = np.hypot(norm(E_tot), C0 * norm(B_tot)) / np.hypot(norm(E_inc), C0 * norm(B_inc))

    report_progress("Computing stability Jacobian...", 1, 2)
    cache = (None if config.enable_doppler_shifted_polarizability
             else build_cda_matrix_cache(particles, config))
    jac = compute_stability_jacobian(config, particles, q0, omega0,
                                     float(config.initial_position[1]),
                                     float(config.initial_position[2]), cache)
    return {"ratio_mean": float(ratio.mean()), "ratio_std": float(ratio.std()),
            "sigma_ext": float(sigma_ext), "n_particles": int(len(pos_lab)),
            "max_real_spin": max_real_rel(jac["spin"]["eigenvalues"]),
            "max_real_no_spin": max_real_rel(jac["no_spin"]["eigenvalues"]),
            "unconverged": bool(any(jac["unconverged"].values()))}


def run_stiffness_point(config: SimulationConfig, measure_reference: bool = False,
                         matrix_cache=None, particles: dict = None,
                         dtheta_rad: float = None, method: str = "cda") -> dict:
    """The linear stiffnesses of the sail at the equilibrium (x = 0, the config's own y, z and
    orientation). The (x, tilt_y) block,
        k_dd = d(Fx/m)/dx,      k_db = d(Fx/m)/dtilt_y,
        k_bd = d(tau_y/Iyy)/dx, k_bb = d(tau_y/Iyy)/dtilt_y,
    comes from two solves of the full pipeline (x displaced by +dx; tilted by +dtilt about the
    lab y axis), and the (y, tilt_x) block,
        k_yy = d(Fy/m)/dy,      k_ya = d(Fy/m)/dtilt_x,
        k_ay = d(tau_x/Ixx)/dy, k_aa = d(tau_x/Ixx)/dtilt_x,
    from two more (y displaced by +dx; tilted by +dtilt about the lab x axis). Each block's
    stability measure is the largest real part of the eigenvalues of its first-order system
    [[0, I], [K, 0]] divided by the largest eigenvalue magnitude ("max_real_no_spin" for
    (x, tilt_y), "max_real_out_of_plane" for (y, tilt_x), "max_real_both" the larger of the
    two): the block is stable when it is zero up to rounding (<= 1e-6 is used).

    One solve per derivative suffices because at the equilibrium Fx and tau_y vanish and are
    odd in x and in tilt_y (the lattice, beam and particle orientations are mirror-symmetric
    under x -> -x), so F(+h)/h equals the central difference (F(+h) - F(-h))/(2h); likewise
    for the (y, tilt_x) block under y -> -y. measure_reference=True adds a solve at the
    equilibrium and subtracts it (a forward difference), for configs where that symmetry does
    not hold (jitter, a tilted initial orientation, ...); it is switched on automatically when
    the polarization breaks the mirror symmetries (see below). The lateral step is
    JACOBIAN_DX_FRACTION_OF_WAIST times the beam radius; the tilt step is dtheta_rad.

    matrix_cache: a CDAMatrixCache (cda_solver.build_cda_matrix_cache) covering THIS config's
    body-frame geometry and polarizabilities, shared by both solves instead of each one
    factorizing its own 6N x 6N matrix from scratch. Valid here because neither perturbation
    changes the body frame: displacing x translates the whole sail (relative positions, and so
    the Green's tensors, are untouched) and tilting only changes q, which the cache handles by
    its own rotation-covariance shortcut (MODEL.md Section 6.5). Measured at N=640: 2.18 s per
    uncached solve against 1.20 s to build the cache plus 0.03 s per solve through it. Pass
    one when several points share a matrix. When None, a cache is built here if
    config.include_scattered_field_gradient is set (with coupling on and no Doppler shift), so
    that the gradient operators are built once for all the solves; otherwise every solve is a
    direct np.linalg.solve.
    particles: init_particles(config) if None -- passed in only to avoid recomputing an
    identical layout when a caller already has one for this exact config.

    dtheta_rad: the tilt step, JACOBIAN_DTHETA_RAD (1 deg) if None. 1 deg is NOT small for a
    coupled sail of radius R: the collective response to a tilt cycles once every lambda/R of
    tilt (2.44 deg at R = 25 um, 1064 nm), so a 1 deg step measures a chord across a good part
    of that cycle. Measured for the paper's thruster at theta = 60 deg: the coupled
    d(tau_y)/d(tilt)
    from +-1 deg is off by +84% at d = 2.05 um, -43% at 1.98 um and a factor 10 at 2.10 um,
    while +-0.1 deg agrees with +-0.02 deg to 1.6% (the uncoupled sail is linear at 1 deg to
    0.05%).

    method="lpa": every force and torque from the local-periodic approximation instead
    (_lpa_force_torque, MODEL.md Section 6.7) -- same perturbations, steps, symmetry shortcuts
    and returned keys; no interaction matrix, so matrix_cache must be None. Note what the LPA
    leaves out here: each cell sees the beam as a plane wave of its local amplitude, so the
    transverse gradient force on a disk is absent and k_dd comes only from the intensity
    difference across the sail. Needs the module periodic_cda, which is not part of this
    repository."""
    if method not in ("cda", "lpa"):
        raise ValueError(f"method must be 'cda' or 'lpa', not {method!r}")
    if method == "lpa" and matrix_cache is not None:
        raise ValueError("method='lpa' solves no interaction matrix; pass matrix_cache=None")
    particles = init_particles(config) if particles is None else particles
    # With the rescattered field's gradient switched on, an uncached solve would rebuild the
    # (3, 6N, 6N) gradient operators for EACH of the four solves below; one cache (one LU
    # factorization plus one set of body-frame operators) serves all four instead -- the same
    # rotation covariance every cached path relies on (MODEL.md Section 6.5).
    if (method == "cda" and matrix_cache is None and config.include_scattered_field_gradient
            and config.enable_particle_coupling and not config.enable_doppler_shifted_polarizability):
        matrix_cache = build_cda_matrix_cache(particles, config)
    y0, z0 = float(config.initial_position[1]), float(config.initial_position[2])
    r0 = np.array([0.0, y0, z0])
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    dx = JACOBIAN_DX_FRACTION_OF_WAIST * config.beam_waist
    dtheta = JACOBIAN_DTHETA_RAD if dtheta_rad is None else float(dtheta_rad)
    # The two- and four-solve shortcuts below rest on the beam being mirror-symmetric under
    # x -> -x and y -> -y, which for a linear polarization in the xy-plane holds only when E
    # lies along one of those axes. At a general config.field_angle it does not: E_hat =
    # (cos a, sin a, 0) maps to (-cos a, sin a, 0), which is neither +E_hat nor -E_hat, so
    # F_x, tau_y, F_y and tau_x no longer vanish at the equilibrium and must be measured.
    # sin(2a) == 0 exactly at every multiple of 90 deg, which is the condition we need.
    if abs(np.sin(2.0 * float(config.field_angle))) > 1e-12:
        measure_reference = True
    # A circularly polarized beam (config.polarization) has no mirror
    # symmetry at all, so the same applies -- and beyond that the two 2x2 blocks returned here
    # no longer decouple; use run_full_jacobian_angles / run_stability_map_column_full for the
    # full 4x4 stiffness in that case. The blocks are still reported for comparison.
    if getattr(config, "polarization", "linear") != "linear":
        measure_reference = True

    # Two more solves for the OUT-OF-PLANE (y, tilt_x) block, below.
    n_solves = (3 if measure_reference else 2) + 2

    if method == "lpa":
        alpha6 = _lpa_alpha6(config, particles)

        def solve(r_com, q):
            res = _lpa_force_torque(config, particles["pos_body"], alpha6, q, r_com)
            return np.asarray(res["F_total"], dtype=float), np.asarray(res["tau_total"], dtype=float)
    else:
        def solve(r_com, q):
            diag = compute_diagnostics(0.0, pack(r_com, np.zeros(3), q, omega0), config,
                                       particles, matrix_cache=matrix_cache)
            return (np.asarray(diag["F_total"], dtype=float),
                    np.asarray(diag["tau_total"], dtype=float))

    report_progress("x-perturbation...", 0, n_solves)
    F1, tau1 = solve(r0 + np.array([dx, 0.0, 0.0]), q0)
    report_progress("tilt_y-perturbation...", 1, n_solves)
    F2, tau2 = solve(r0, _tilted_q(1, dtheta, q0))
    report_progress("y-perturbation...", 2, n_solves)
    F3, tau3 = solve(r0 + np.array([0.0, dx, 0.0]), q0)
    report_progress("tilt_x-perturbation...", 3, n_solves)
    F4, tau4 = solve(r0, _tilted_q(0, dtheta, q0))
    Fx1, tauy1, Fx2, tauy2 = F1[0], tau1[1], F2[0], tau2[1]
    Fy3, taux3, Fy4, taux4 = F3[1], tau3[0], F4[1], tau4[0]
    Fx0 = tauy0 = 0.0
    Fy0 = taux0 = 0.0
    # Axial force at the equilibrium: exact with the reference solve; otherwise from the
    # x-displaced solve, since Fz is even in x (equal to the equilibrium value up to O(dx^2)).
    Fz = F1[2]
    # F_y and tau_x vanish at the equilibrium by the y -> -y mirror symmetry, exactly as Fx
    # and tau_y do under x -> -x -- but ONLY when the reference sits on the beam axis in y.
    # The x-symmetry holds for any y0 (reflecting x maps the configuration to itself whatever
    # y0 is); the y-symmetry does not, so a config with initial_position[1] != 0 needs the
    # reference solve for the out-of-plane block even when the in-plane one does without it.
    need_reference = measure_reference or abs(y0) > 0.0  # see the field_angle note above
    if need_reference:
        report_progress("Reference point...", 4, n_solves)
        F0, tau0 = solve(r0, q0)
        Fy0, taux0 = F0[1], tau0[0]
        if measure_reference:
            Fx0, tauy0, Fz = F0[0], tau0[1], F0[2]

    mass = config.mass
    i_xx = config.moment_of_inertia[0, 0]
    i_yy = config.moment_of_inertia[1, 1]
    k_dd = (Fx1 - Fx0) / dx / mass
    k_db = (Fx2 - Fx0) / dtheta / mass
    k_bd = (tauy1 - tauy0) / dx / i_yy
    k_bb = (tauy2 - tauy0) / dtheta / i_yy
    # Out-of-plane counterparts, same construction with (y, tilt about x) in place of
    # (x, tilt about y). Note i_xx, not i_yy: tilting about x turns the disk about its own
    # x axis, so it is I_xx that resists. (For a uniform-disk inertia the two are
    # equal, but they need not be, and using the wrong one would be invisible there.)
    k_yy = (Fy3 - Fy0) / dx / mass
    k_ya = (Fy4 - Fy0) / dtheta / mass
    k_ay = (taux3 - taux0) / dx / i_xx
    k_aa = (taux4 - taux0) / dtheta / i_xx

    def _max_real(a, b, c, d):
        jac = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
                        [a, b, 0.0, 0.0], [c, d, 0.0, 0.0]])
        ev = np.linalg.eigvals(jac)
        return float(np.max(np.real(ev))) / max(float(np.max(np.abs(ev))), 1e-30)

    max_real_in = _max_real(k_dd, k_db, k_bd, k_bb)
    max_real_out = _max_real(k_yy, k_ya, k_ay, k_aa)
    return {"k_dd": k_dd, "k_db": k_db, "k_bd": k_bd, "k_bb": k_bb,
            "max_real_no_spin": max_real_in,
            # Out-of-plane (y, tilt about x) block. At the equilibrium the 4-DOF problem
            # splits into these two 2x2 blocks, and for a linearly polarized beam they are
            # NOT equivalent -- so "stable" means both (max_real_both). max_real_no_spin
            # above is the (x, tilt_y) block alone.
            "k_yy": k_yy, "k_ya": k_ya, "k_ay": k_ay, "k_aa": k_aa,
            "max_real_out_of_plane": max_real_out,
            "max_real_both": max(max_real_in, max_real_out),
            "Fx0": float(Fx0), "tauy0": float(tauy0), "Fz": float(Fz),
            "Fy0": float(Fy0), "taux0": float(taux0),
            "Fz_tilted": float(F2[2]), "dx": dx, "dtheta": dtheta,
            "n_particles": int(len(particles["pos_body"]))}


def run_disk_response_point(config: SimulationConfig, x_offset: float = 0.0,
                            with_stiffness: bool = True) -> dict:
    """Everything run_stiffness_point
    returns (with the equilibrium reference solve), plus the per-disk response at the
    equilibrium (x = 0, the config's own y, z and orientation): each disk's force, its designed
    axis f_hat (body frame), and the incident and scattered (rescattered by every other disk)
    fields at its position. With coupling off, the scattered field is exactly zero -- the same
    rule solve_cda/total_fields apply (MODEL.md Section 10.1 item 1).

    x_offset [m]: evaluate the per-disk response with the sail displaced this far along x
    instead of at x = 0 (the stiffnesses, if computed, are still the equilibrium's).
    with_stiffness=False skips run_stiffness_point -- its five solves -- for callers that only
    need the per-disk response."""
    from fields import gaussian_beam_fields
    from cda_solver import compute_green_functions, _assemble_g6

    out = run_stiffness_point(config, measure_reference=True) if with_stiffness else {}
    particles = init_particles(config)
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    r0 = np.array([float(x_offset), float(config.initial_position[1]),
                   float(config.initial_position[2])])
    diag = compute_diagnostics(0.0, pack(r0, np.zeros(3), q0, omega0), config, particles,
                               matrix_cache=None)
    p, m, pos_lab = diag["p"], diag["m"], diag["r_particle_lab"]
    E_inc, B_inc, _, _ = gaussian_beam_fields(pos_lab, 0.0, config)
    E_scat, B_scat = np.zeros_like(E_inc), np.zeros_like(B_inc)
    if config.enable_particle_coupling:
        G_EE, G_cross = compute_green_functions(pos_lab, config.omega, config.cda_field_regime)
        scat6 = np.einsum("ijkl,jl->ik", _assemble_g6(G_EE, G_cross),
                          np.concatenate([p, m], axis=1))
        E_scat, B_scat = scat6[:, 0:3], scat6[:, 3:6]
    out.update({"pos_body": particles["pos_body"], "f_hat": particles["f_hat"],
                "q": q0, "F_particle": np.asarray(diag["F_particle"], dtype=float),
                "E_inc": E_inc, "B_inc": B_inc, "E_scat": E_scat, "B_scat": B_scat})
    return out


HYPOTHESIS_C_S_VALUES = (0.25, 0.5, 0.75, 1.0)


def _hypothesis_c_patches(source_mask=None, anisotropy_s=0.0, uniform_incident_phase=False):
    """Context manager for controlled numerical experiments on the coupling mechanism.
    Each switch replaces ONE hook, only inside this (job) process and only for the duration of
    the `with` block, so the production solver code is never modified:

      source_mask="no_normal" | "normal_only": the field each disk SENDS to the others uses its
          dipoles with the sail-normal component removed (p - (p.n)n, m - (m.n)n) or kept alone
          ((p.n)n, (m.n)n), n = the sail normal at that solve's orientation. Applied to the
          source index of the Green's tensor (cda_solver._assemble_g6), so it acts identically in
          the CDA matrix and in the total field each disk's force sees; every disk's own dipoles
          (and hence its force) stay the full solved ones.
      anisotropy_s in [0, 1]: alpha_e_parallel -> alpha_e_parallel + s (alpha_e_perp -
          alpha_e_parallel) in polarizability.si_huygens_disk_alpha6 (s = 1: electrically
          isotropic disk, no tilt-induced p_z); the magnetic response is unchanged.
      uniform_incident_phase: the incident beam is evaluated with every disk moved onto the
          plane z = z_com (integrator.gaussian_beam_fields), so a sail tilt changes each disk's
          orientation but adds no incident phase gradient q = k beta across the sail.
    """
    import contextlib
    import cda_solver
    import integrator
    import polarizability

    @contextlib.contextmanager
    def patched():
        saved = (cda_solver._assemble_g6, polarizability.si_huygens_disk_alpha6,
                 integrator.gaussian_beam_fields, integrator._particle_pipeline)
        state = {"n": np.array([0.0, 0.0, 1.0]), "z_com": 0.0}
        orig_g6, orig_alpha6, orig_fields, orig_pipeline = saved

        def pipeline(t, r_com, v_com, q, *args, **kwargs):
            state["n"] = quat_rotate_fn(q, np.array([0.0, 0.0, 1.0]))
            state["z_com"] = float(r_com[2])
            return orig_pipeline(t, r_com, v_com, q, *args, **kwargs)

        def g6_masked(G_EE, G_cross):
            g6 = orig_g6(G_EE, G_cross)
            n = state["n"]
            nn = np.outer(n, n)
            proj = nn if source_mask == "normal_only" else np.eye(3) - nn
            src = np.zeros((6, 6))
            src[0:3, 0:3] = proj
            src[3:6, 3:6] = proj
            return g6 @ src  # acts on the source (column) index: g6[i, j] @ P d_j

        def alpha6_interp(config, f_hat, omega):
            out = orig_alpha6(config, f_hat, omega)
            perp = polarizability._lorentz_prefactor(
                omega, config.huygens_ee_perp_omega0, config.huygens_ee_perp_gamma,
                config.huygens_ee_perp_A)
            par = polarizability._lorentz_prefactor(
                omega, config.huygens_ee_parallel_omega0, config.huygens_ee_parallel_gamma,
                config.huygens_ee_parallel_A)
            par_s = par + anisotropy_s * (perp - par)
            f_outer = np.einsum("ni,nj->nij", f_hat, f_hat).astype(complex)
            out[:, 0:3, 0:3] = perp * np.eye(3, dtype=complex) + (par_s - perp) * f_outer
            return out

        def fields_flat(pos, t, config, *args, **kwargs):
            pos = np.array(pos, dtype=float, copy=True)
            pos[..., 2] = state["z_com"]
            return orig_fields(pos, t, config, *args, **kwargs)

        try:
            integrator._particle_pipeline = pipeline
            if source_mask is not None:
                cda_solver._assemble_g6 = g6_masked
            if anisotropy_s != 0.0:
                polarizability.si_huygens_disk_alpha6 = alpha6_interp
            if uniform_incident_phase:
                integrator.gaussian_beam_fields = fields_flat
            yield
        finally:
            (cda_solver._assemble_g6, polarizability.si_huygens_disk_alpha6,
             integrator.gaussian_beam_fields, integrator._particle_pipeline) = saved

    from quaternion import quat_rotate as quat_rotate_fn
    return patched()


def run_hypothesis_c_point(config: SimulationConfig, s_values=HYPOTHESIS_C_S_VALUES) -> dict:
    """The four (x, tilt_y) stiffnesses
    (run_stiffness_point, with the equilibrium reference solve) for every variant of four
    controlled experiments (_hypothesis_c_patches), each variant a separate set of CDA solves:
        unc / full                 -- coupling off / on (the baseline pair)
        t1                         -- coupled, sail-normal dipole components removed from the
                                      field each disk sends (_hypothesis_c_patches)
        t2                         -- coupled, only the sail-normal components sent
        t3_c_{s} / t3_u_{s}        -- coupled / uncoupled with alpha_e_parallel moved toward
                                      alpha_e_perp by s (s = 0 is full / unc)
        t4_c / t4_u                -- coupled / uncoupled with no tilt-induced incident phase
    Returns {variant: {k_dd, k_db, k_bd, k_bb, Fz, max_real_no_spin}}."""
    keys = ("k_dd", "k_db", "k_bd", "k_bb", "Fz", "max_real_no_spin")
    cfg_c = config.with_updates(enable_particle_coupling=True)
    cfg_u = config.with_updates(enable_particle_coupling=False)
    variants = [("unc", cfg_u, {}), ("full", cfg_c, {}),
                ("t1", cfg_c, {"source_mask": "no_normal"}),
                ("t2", cfg_c, {"source_mask": "normal_only"}),
                ("t4_c", cfg_c, {"uniform_incident_phase": True}),
                ("t4_u", cfg_u, {"uniform_incident_phase": True})]
    for s in s_values:
        variants += [(f"t3_c_{s:g}", cfg_c, {"anisotropy_s": float(s)}),
                     (f"t3_u_{s:g}", cfg_u, {"anisotropy_s": float(s)})]
    out = {}
    for i, (name, cfg, patch) in enumerate(variants):
        report_progress(f"variant {name}...", i, len(variants))
        with _hypothesis_c_patches(**patch):
            res = run_stiffness_point(cfg, measure_reference=True)
        out[name] = {k: res[k] for k in keys}
    out["n_particles"] = res["n_particles"]
    out["s_values"] = list(s_values)
    return out


STABILITY_MAP_VARIANTS = {  # name: (enable_particle_coupling, _hypothesis_c_patches kwargs)
    "unc": (False, {}),
    "full": (True, {}),
    "uniform_phase": (True, {"uniform_incident_phase": True}),
}
# Not in the dict above, which lists the full-solve variants: the coupled sail in the
# local-periodic approximation (run_stiffness_point(method="lpa")), which solves no
# interaction matrix and so takes no part in the column's Green's tensor or caches.
STABILITY_MAP_LPA_VARIANT = "lpa"



def run_full_jacobian_angles(config: SimulationConfig, field_angles_rad, matrix_cache=None,
                             particles: dict = None, dtheta_rad: float = None) -> dict:
    """The FULL 4x4 linearized stiffness of the sail at the equilibrium, at each polarization
    angle in field_angles_rad (config.field_angle, MODEL.md Section 3), by central differences:

        K[a] = d(Fx/m, Fy/m, tau_x/Ixx, tau_y/Iyy) / d(x, y, tilt_x, tilt_y)      (4 x 4)

    Unlike run_stiffness_point this makes no use of the mirror symmetries, so it is valid at
    any field angle -- at 45 deg a displacement along x produces F_y and tau_x, and the two
    2x2 blocks of Section 5.7.1a no longer decouple. Intended for a spinning sail,
    whose lattice turns relative to the fixed polarization: the time-dependent stiffness
    K(omega_z t) has period 90 deg in the lattice angle, and K at several angles over one
    period is what a Floquet (or fast-spin average) analysis needs. Nine solves per angle
    (reference plus +-x, +-y, +-tilt_x, +-tilt_y), all back-substitutions through the one
    matrix_cache (the field angle only changes the incident field, never the matrix).
    Returns {"angles_rad", "K" (n_angles, 4, 4), "F0" (n_angles, 3), "tau0" (n_angles, 3),
    "dx", "dtheta"}."""
    particles = init_particles(config) if particles is None else particles
    if (matrix_cache is None and config.enable_particle_coupling
            and not config.enable_doppler_shifted_polarizability):
        matrix_cache = build_cda_matrix_cache(particles, config)
    r0 = np.asarray(config.initial_position, dtype=float)
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    dx = JACOBIAN_DX_FRACTION_OF_WAIST * config.beam_waist
    dtheta = JACOBIAN_DTHETA_RAD if dtheta_rad is None else float(dtheta_rad)
    norm = np.array([config.mass, config.mass, config.moment_of_inertia[0, 0],
                     config.moment_of_inertia[1, 1]])
    angles = [float(a) for a in field_angles_rad]
    K = np.zeros((len(angles), 4, 4))
    F0s = np.zeros((len(angles), 3))
    tau0s = np.zeros((len(angles), 3))
    n_solves = 9 * len(angles)
    for ia, a in enumerate(angles):
        cfg_a = config.with_updates(field_angle=a)

        def solve(r_com, q):
            diag = compute_diagnostics(0.0, pack(r_com, np.zeros(3), q, omega0), cfg_a,
                                       particles, matrix_cache=matrix_cache)
            F, tau = np.asarray(diag["F_total"], dtype=float), np.asarray(diag["tau_total"], dtype=float)
            return F, tau, np.array([F[0], F[1], tau[0], tau[1]]) / norm

        report_progress(f"field angle {np.degrees(a):g} deg, reference...", 9 * ia, n_solves)
        F0s[ia], tau0s[ia], _ = solve(r0, q0)
        states = [
            (r0 + np.array([dx, 0.0, 0.0]), q0, r0 - np.array([dx, 0.0, 0.0]), q0, dx),
            (r0 + np.array([0.0, dx, 0.0]), q0, r0 - np.array([0.0, dx, 0.0]), q0, dx),
            (r0, _tilted_q(0, dtheta, q0), r0, _tilted_q(0, -dtheta, q0), dtheta),
            (r0, _tilted_q(1, dtheta, q0), r0, _tilted_q(1, -dtheta, q0), dtheta),
        ]
        for j, (rp, qp, rm, qm, h) in enumerate(states):
            report_progress(f"field angle {np.degrees(a):g} deg, perturbation {j + 1}/4...",
                            9 * ia + 1 + 2 * j, n_solves)
            _, _, vp = solve(rp, qp)
            _, _, vm = solve(rm, qm)
            K[ia, :, j] = (vp - vm) / (2 * h)
    return {"angles_rad": np.array(angles), "K": K, "F0": F0s, "tau0": tau0s,
            "dx": dx, "dtheta": dtheta}


def run_full_jacobian_column(config: SimulationConfig, thetas_deg, field_angles_deg,
                             coupled: bool = True, dtheta_deg: float = None) -> dict:
    """One spacing column of run_full_jacobian_angles over disk tilts, sharing the column's
    Green's operator (and its gradient) across tilts exactly as run_stability_map_column does.
    Returns {"thetas_deg", "angles_deg", "K" (n_theta, n_angles, 4, 4), "F0", "tau0",
    "n_particles", "dtheta_deg"}."""
    dtheta_rad = None if dtheta_deg is None else float(np.radians(dtheta_deg))
    angles = [float(np.radians(a)) for a in field_angles_deg]
    cfg0 = config.with_updates(enable_particle_coupling=bool(coupled))
    particles0 = init_particles(cfg0)
    pos_body = particles0["pos_body"]
    g6_flat = grad_flat = None
    if coupled:
        report_progress("Green's functions (once for the column)...", 0, len(thetas_deg))
        g6_flat = flatten_g6(_assemble_g6(*compute_green_functions(
            pos_body, cfg0.omega, field_regime=cfg0.cda_field_regime)))
        if cfg0.include_scattered_field_gradient:
            report_progress("Green's-function gradients (once for the column)...", 0, len(thetas_deg))
            grad_flat = green_gradient_flat(pos_body, cfg0.omega, cfg0.cda_field_regime)
    Ks, F0s, tau0s = [], [], []
    for it, theta in enumerate(thetas_deg):
        report_progress(f"theta {theta:g} deg...", it, len(thetas_deg))
        cfg_t = cfg0.with_updates(theta=float(np.radians(theta)))
        particles_t = init_particles(cfg_t)
        cache_t = (build_cda_matrix_cache(particles_t, cfg_t, g6_flat=g6_flat, grad_flat=grad_flat)
                   if coupled else None)
        res = run_full_jacobian_angles(cfg_t, angles, matrix_cache=cache_t, particles=particles_t,
                                       dtheta_rad=dtheta_rad)
        del cache_t
        Ks.append(res["K"]); F0s.append(res["F0"]); tau0s.append(res["tau0"])
    return {"thetas_deg": np.array([float(t) for t in thetas_deg]),
            "angles_deg": np.array([float(a) for a in field_angles_deg]),
            "K": np.array(Ks), "F0": np.array(F0s), "tau0": np.array(tau0s),
            "n_particles": int(pos_body.shape[0]), "dtheta_deg": float(np.degrees(res["dtheta"]))}


def max_real_from_stiffness(K) -> float:
    """The spin-free stability measure of an n x n stiffness K (accelerations per unit
    displacement, the normalization of run_full_jacobian_angles' K): the largest real part of
    the eigenvalues of the 2n x 2n first-order system [[0, I], [K, 0]], divided by the largest
    eigenvalue magnitude -- run_stiffness_point's _max_real generalized to any n, and equal to
    it for n = 2. Stable iff every eigenvalue of K is real and negative (then every lambda is
    imaginary and this is ~0 up to rounding; the maps use <= 1e-6)."""
    K = np.asarray(K, dtype=float)
    n = K.shape[0]
    jac = np.zeros((2 * n, 2 * n))
    jac[:n, n:] = np.eye(n)
    jac[n:, :n] = K
    ev = np.linalg.eigvals(jac)
    return float(np.max(np.real(ev))) / max(float(np.max(np.abs(ev))), 1e-30)


def run_stability_map_column_full(config: SimulationConfig, thetas_deg, variants,
                                  dtheta_deg: float = None) -> dict:
    """run_stability_map_column with the FULL 4x4 stiffness at every point (nine solves per
    point through run_full_jacobian_column instead of run_stiffness_point's four or five), for
    beams without the mirror symmetries that let the (x, tilt_y) and (y, tilt_x) blocks
    decouple -- config.polarization != "linear" (e.g. a circularly polarized
    beam), or a general field_angle. Same return structure and keys as run_stability_map_column
    so the same collectors and plots apply: the block entries k_dd .. k_aa are read off the
    4x4 matrix, max_real_no_spin / max_real_out_of_plane are the two 2x2 blocks' own measures
    (what the decoupled analysis would have said), and max_real_both is REPLACED by the true
    4-DOF measure max_real_from_stiffness(K), also returned as max_real_4dof; the matrix itself
    is returned as K4 (list over theta of 4x4, rows F_x/m, F_y/m, tau_x/Ixx, tau_y/Iyy, columns
    x, y, tilt_x, tilt_y). Variants: "full" (coupled) and "unc" (uncoupled) only."""
    keys = ("k_dd", "k_db", "k_bd", "k_bb", "max_real_no_spin",
            "k_yy", "k_ya", "k_ay", "k_aa", "max_real_out_of_plane", "max_real_both",
            "max_real_4dof")
    out = {v: {k: [] for k in keys} for v in variants}
    for v in variants:
        if v not in ("full", "unc"):
            raise ValueError(f"run_stability_map_column_full: variant {v!r} not supported")
        res = run_full_jacobian_column(config, thetas_deg, [np.degrees(config.field_angle)],
                                       coupled=(v == "full"), dtheta_deg=dtheta_deg)
        K = res["K"][:, 0]                                    # (n_theta, 4, 4)
        out[v]["K4"] = [k.tolist() for k in K]
        for k in K:
            # (x, tilt_y) block: rows F_x, tau_y; columns x, tilt_y.  (y, tilt_x): rows F_y, tau_x.
            kx = np.array([[k[0, 0], k[0, 3]], [k[3, 0], k[3, 3]]])
            ky = np.array([[k[1, 1], k[1, 2]], [k[2, 1], k[2, 2]]])
            m4 = max_real_from_stiffness(k)
            for name, val in (("k_dd", kx[0, 0]), ("k_db", kx[0, 1]), ("k_bd", kx[1, 0]), ("k_bb", kx[1, 1]),
                              ("max_real_no_spin", max_real_from_stiffness(kx)),
                              ("k_yy", ky[0, 0]), ("k_ya", ky[0, 1]), ("k_ay", ky[1, 0]), ("k_aa", ky[1, 1]),
                              ("max_real_out_of_plane", max_real_from_stiffness(ky)),
                              ("max_real_both", m4), ("max_real_4dof", m4)):
                out[v][name].append(float(val))
        out["n_particles"] = res["n_particles"]
        out["dtheta_deg"] = res["dtheta_deg"]
    return out


def run_stability_map_column(config: SimulationConfig, thetas_deg, variants,
                             dtheta_deg: float = None) -> dict:
    """One lattice-constant column of a stability map: for every disk tilt theta
    and every variant in STABILITY_MAP_VARIANTS, the stiffnesses and the spin-free
    stability measures from run_stiffness_point (no reference solve unless the polarization
    requires one: Fx and tau_y vanish at the equilibrium by mirror symmetry).
    "uniform_phase" removes the tilt-induced incident phase differences (_hypothesis_c_patches).
    Returns {variant: {key: list over theta}} plus n_particles.

    Two levels of matrix reuse, which between them cut the cost ~5x (MODEL.md Section 6.5):

      * The Green's tensor depends only on the body-frame particle POSITIONS and omega. theta
        turns each disk on the spot; it never moves one. So g6_flat is built ONCE for the whole
        column and handed to every cache built below.
      * Everything else in the 6N x 6N matrix -- the per-particle polarizability -- is a fixed
        function of body-frame orientation, so at one theta a SINGLE factorization serves all
        four coupled solves here: both variants ("full" and "uniform_phase" differ only in the
        incident field each sees, never in the matrix) times both perturbations (displacing x
        does not change the body frame at all; tilting changes only q, which the cache absorbs
        through its rotation covariance).

    The "unc" variant runs uncoupled, where solve_cda/total_fields skip the linear system
    entirely (Section 10.1 item 1), so it neither needs nor is given a cache. The "lpa"
    variant (STABILITY_MAP_LPA_VARIANT) is the coupled sail in the local-periodic
    approximation, which has no interaction matrix at all.

    dtheta_deg: the tilt step handed to run_stiffness_point (None = its 1 deg default, which is
    too coarse for the coupled tilt stiffness of a large sail -- see its docstring)."""
    dtheta_rad = None if dtheta_deg is None else float(np.radians(dtheta_deg))
    keys = ("k_dd", "k_db", "k_bd", "k_bb", "max_real_no_spin",
            "k_yy", "k_ya", "k_ay", "k_aa", "max_real_out_of_plane", "max_real_both")
    unknown = [v for v in variants if v not in STABILITY_MAP_VARIANTS and v != STABILITY_MAP_LPA_VARIANT]
    if unknown:
        raise ValueError(f"unknown stability-map variant(s) {unknown}")
    full_solve = [v for v in variants if v != STABILITY_MAP_LPA_VARIANT]
    out = {v: {k: [] for k in keys} for v in variants}
    n_total = len(thetas_deg) * len(variants)
    step = 0

    g6_flat = None
    if any(STABILITY_MAP_VARIANTS[v][0] for v in full_solve):
        report_progress("Green's functions (once for the column)...", 0, n_total)
        pos_body = init_particles(config)["pos_body"]
        g6_flat = flatten_g6(_assemble_g6(*compute_green_functions(
            pos_body, config.omega, config.cda_field_regime)))
    # likewise the rescattered field's gradient operators: positions only, once per column
    grad_flat = None
    if g6_flat is not None and config.include_scattered_field_gradient:
        report_progress("Green's-function gradients (once for the column)...", 0, n_total)
        grad_flat = green_gradient_flat(pos_body, config.omega, config.cda_field_regime)

    for theta in thetas_deg:
        cfg_t = config.with_updates(theta=float(np.radians(theta)))
        particles_t = init_particles(cfg_t)
        cache_t = None
        for v in variants:
            report_progress(f"theta {theta:g} deg, {v}...", step, n_total)
            if v == STABILITY_MAP_LPA_VARIANT:
                res = run_stiffness_point(cfg_t.with_updates(enable_particle_coupling=True),
                                          particles=particles_t, dtheta_rad=dtheta_rad,
                                          method="lpa")
            else:
                coupled, patch = STABILITY_MAP_VARIANTS[v]
                cfg_v = cfg_t.with_updates(enable_particle_coupling=coupled)
                if coupled and cache_t is None:
                    cache_t = build_cda_matrix_cache(particles_t, cfg_v, g6_flat=g6_flat,
                                                     grad_flat=grad_flat)
                with _hypothesis_c_patches(**patch):
                    res = run_stiffness_point(cfg_v, matrix_cache=cache_t if coupled else None,
                                              particles=particles_t, dtheta_rad=dtheta_rad)
            for k in keys:
                out[v][k].append(float(res[k]))
            step += 1
        del cache_t  # its LU factors are ~236 MB at N=640; don't hold two at once
    out["n_particles"] = res["n_particles"]
    out["dtheta_deg"] = float(np.degrees(res["dtheta"]))   # the step actually used
    return out


def run_dipole_tilt_scan(config: SimulationConfig, tilts_deg, x_offset_um: float = 0.0,
                         tilt_axis: str = "y") -> dict:
    """How the induced electric dipole is split
    between the two halves of the sail as the SAIL is tilted about the lab y axis (or, with
    tilt_axis="x", about the lab x axis).

    At each tilt the sail is placed at (x_offset_um, the config's own y and z) and the full
    pipeline is run; the returned numbers are the mean |p_i| over the disks on each side of the
    sail, split by their BODY-frame x (the physical half of the disk, which does not itself
    move when the sail tilts -- the lab-frame split would conflate "which half" with "how far
    the tilt has swung it"). The split is by x whatever tilt_axis is.

    Also returned, for the lever-arm (torque-like) figures: the sail means of x_i |p_i| and
    y_i |p_i| over ALL disks, with (x_i, y_i) the body-frame position [m], in C m^2
    ("mean_x_abs_p", "mean_y_abs_p"). Body frame on purpose: at zero tilt the two frames
    coincide, and the lab lever arm differs from the body one only at second order in the tilt.

    Tilting changes only q, and a CDAMatrixCache is body-frame data, so ONE factorization
    serves the whole scan (MODEL.md Section 6.5) -- each tilt after the first costs a
    back-substitution, not an O((6N)^3) solve. Uncoupled configs need no cache at all, since
    solve_cda skips the linear system entirely (Section 10.1 item 1).
    """
    axis_index = {"x": 0, "y": 1}[tilt_axis]
    particles = init_particles(config)
    pos_body = particles["pos_body"]
    right = pos_body[:, 0] > 0
    left = pos_body[:, 0] < 0
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    r0 = np.array([x_offset_um * 1e-6, float(config.initial_position[1]),
                   float(config.initial_position[2])])
    cache = None
    if config.enable_particle_coupling:
        report_progress("factorizing the interaction matrix...", 0, len(tilts_deg) + 1)
        cache = build_cda_matrix_cache(particles, config)

    out = {k: [] for k in ("mean_right", "mean_left", "mean_all", "mean_x_abs_p",
                           "mean_y_abs_p")}
    for i, tilt in enumerate(tilts_deg):
        report_progress(f"tilt {tilt:g} deg...", i + 1, len(tilts_deg) + 1)
        q = _tilted_q(axis_index, float(np.radians(tilt)), q0)
        diag = compute_diagnostics(0.0, pack(r0, np.zeros(3), q, omega0), config, particles,
                                   matrix_cache=cache)
        mag = np.linalg.norm(np.asarray(diag["p"]), axis=1)
        out["mean_right"].append(float(mag[right].mean()))
        out["mean_left"].append(float(mag[left].mean()))
        out["mean_all"].append(float(mag.mean()))
        out["mean_x_abs_p"].append(float(np.mean(pos_body[:, 0] * mag)))
        out["mean_y_abs_p"].append(float(np.mean(pos_body[:, 1] * mag)))
    out["tilts_deg"] = [float(t) for t in tilts_deg]
    out["tilt_axis"] = tilt_axis
    out["x_offset_um"] = float(x_offset_um)
    out["n_particles"] = int(len(pos_body))
    out["n_right"] = int(right.sum())
    out["n_left"] = int(left.sum())
    return out


def run_direction_split_point(config: SimulationConfig, x_stretch: float = 0.0,
                              per_disk: bool = False) -> dict:
    """The rescattered field at each disk of
    the coupled sail (at the config's own position and orientation), split by WHERE the light
    comes from along the sail's body x axis, as ratios to the incident field along the incident
    polarization e:

        a_L  from disks at smaller body x  (light travelling +x along the sail)
        a_R  from disks at larger body x   (travelling -x)
        a_0  from disks in the same column (no travel along x)

    a_L + a_R + a_0 is the whole rescattered field (E_loc/E_inc - 1 along e; checked, returned as
    "split_mismatch"). A tilt about y detunes light travelling +x and -x in opposite directions
    (like a spacing d(1 + sin b) and d(1 - sin b)), so this split is what a phase picture that
    includes light scattered BOTH toward the centre and outward needs.

    Returned per half (body x > 0, "lowered" for a tilt about +y; x < 0, "raised"), as complex
    arrays [a_L, a_R, a_0] of the half-averaged ratios, plus f = <|1 + a_L + a_R + a_0|> over all
    disks. One factorization; no tilt.

    x_stretch: multiply every disk's body x coordinate by (1 + x_stretch), leaving y, the set of
    disks and their orientations unchanged -- the lattice spacing along x becomes
    d (1 + x_stretch) while the spacing along y stays d. This is the geometric counterpart of
    what a tilt about y does (it re-phases light travelling along x only; the (0, n) diffraction
    orders are untouched), so derivatives for the phase picture are taken along x alone. Same
    disks, not a re-clipped rectangular lattice: a disk entering or leaving the circle would put
    a step into a finite-difference derivative.

    per_disk: also return every disk's own three ratios ("aL_disk", "aR_disk", "a0_disk",
    complex, shape (N,)) and the body-frame positions they belong to ("pos_body", (N, 3) m), plus
    the same three directions summed WITHOUT phase, as real ratios to |e.E_inc| (shape (N,)):
        "absL_disk" ...  sum_j |e.E_ij|         (the incoherent counterpart of |a_L|)
        "vecL_disk" ...  |sum_j E_ij|           (coherent, the whole vector, not just along e)
        "vabsL_disk" ... sum_j |E_ij|           (incoherent, the whole vector)
    with E_ij the field disk j's dipoles produce at disk i."""
    if not config.enable_particle_coupling:
        raise ValueError("run_direction_split_point needs enable_particle_coupling=True")
    from cda_solver import total_fields
    from fields import gaussian_beam_fields
    from quaternion import quat_rotate_inverse

    particles = init_particles(config)
    if x_stretch:
        particles = dict(particles)
        particles["pos_body"] = particles["pos_body"] * np.array([1.0 + x_stretch, 1.0, 1.0])
    pos_body = particles["pos_body"]
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    r0 = np.asarray(config.initial_position, dtype=float)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    report_progress("factorizing the interaction matrix...", 0, 2)
    cache = build_cda_matrix_cache(particles, config)
    report_progress("splitting the rescattered field...", 1, 2)
    diag = compute_diagnostics(0.0, pack(r0, np.zeros(3), q0, omega0), config, particles,
                               matrix_cache=cache)
    r_lab = np.asarray(diag["r_particle_lab"])
    p, m = np.asarray(diag["p"]), np.asarray(diag["m"])
    E_inc, B_inc, gE, gB = gaussian_beam_fields(r_lab, 0.0, config)
    E_tot = total_fields(r_lab, p, m, E_inc, B_inc, gE, gB, config, matrix_cache=cache, q=q0)[0]

    a = float(config.field_angle)
    e_lab = np.array([np.cos(a), np.sin(a), 0.0])
    e_body = quat_rotate_inverse(q0, e_lab)
    # Field at disk i from disk j, in the body frame (where the cached Green's operator lives),
    # projected on e: T[i, j]. Rotating both the dipoles and e into the body frame leaves the
    # projection unchanged.
    d_body = np.concatenate([quat_rotate_inverse(q0, p), quat_rotate_inverse(q0, m)], axis=1)
    E_ij = np.einsum("ijab,jb->ija", cache.g6_body[:, :, 0:3, :], d_body)   # (N, N, 3), body
    T = E_ij @ e_body
    inc = E_inc @ e_lab
    x = pos_body[:, 0]
    dx = x[None, :] - x[:, None]                          # x_j - x_i
    tol = 1e-3 * float(config.particle_spacing)
    masks = (dx < -tol, dx > tol, np.abs(dx) <= tol)      # from the left, the right, same column
    parts = [(T * mk).sum(axis=1) / inc for mk in masks]  # a_L (travelling +x), a_R, a_0
    total = ((E_tot - E_inc) @ e_lab) / inc
    lowered, raised = x > 0, x < 0
    out = {"a_lowered": np.array([pt[lowered].mean() for pt in parts]),
           "a_raised": np.array([pt[raised].mean() for pt in parts]),
           "f": float(np.mean(np.abs(1 + sum(parts)))),
           "split_mismatch": float(np.max(np.abs(sum(parts) - total))),
           "n_particles": int(len(pos_body)), "x_stretch": float(x_stretch)}
    if per_disk:
        out.update({"aL_disk": parts[0], "aR_disk": parts[1], "a0_disk": parts[2],
                    "pos_body": pos_body})
        abs_inc = np.abs(inc)
        abs_T, abs_E = np.abs(T), np.linalg.norm(E_ij, axis=2)
        for side, mk in zip("LR0", masks):
            out[f"abs{side}_disk"] = (abs_T * mk).sum(axis=1) / abs_inc
            out[f"vec{side}_disk"] = np.linalg.norm((E_ij * mk[:, :, None]).sum(axis=1),
                                                    axis=1) / abs_inc
            out[f"vabs{side}_disk"] = (abs_E * mk).sum(axis=1) / abs_inc
    return out


NEIGHBOUR_RADII = (1, 2, 3, 5, 10)


def run_neighbour_share_point(config: SimulationConfig, radii=NEIGHBOUR_RADII) -> dict:
    """How much of each disk's rescattered field comes from its near neighbours, at the config's
    own position and orientation (coupled sail, one factorization, no tilt).

    The neighbours within lattice radius K of disk i are the disks j != i with
    max(|x_j - x_i|, |y_j - y_i|) <= K d in the body frame: the (2K+1) x (2K+1) square around it
    (K = 2: the 24 disks within +-2 along each axis), fewer near the rim or the empty centre.
    Per disk, as ratios to the incident field along the incident polarization e (the same
    normalization as run_direction_split_point):

        "total"      sum over all j of e.E_ij           (complex; = E_loc/E_inc - 1 along e)
        "near"       the same over the neighbours only, one row per radius (len(radii), N)
        "abs_total"  sum over all j of |e.E_ij|         (each disk's field counted without phase)
        "abs_near"   ... over the neighbours only
        "pow_total"  sum over all j of |E_ij|^2 / |e.E_inc|^2   (whole vector, intensity, no phase)
        "pow_near"   ... over the neighbours only
        "n_near"     how many neighbours each disk actually has, (len(radii), N)

    with E_ij the field disk j's dipoles produce at disk i. Plus "pos_body" (N, 3) [m], so the
    caller can keep only the disks whose whole neighbourhood exists."""
    if not config.enable_particle_coupling:
        raise ValueError("run_neighbour_share_point needs enable_particle_coupling=True")
    from fields import gaussian_beam_fields
    from quaternion import quat_rotate_inverse

    particles = init_particles(config)
    pos_body = particles["pos_body"]
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    r0 = np.asarray(config.initial_position, dtype=float)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    report_progress("factorizing the interaction matrix...", 0, 2)
    cache = build_cda_matrix_cache(particles, config)
    report_progress("splitting the rescattered field by distance...", 1, 2)
    diag = compute_diagnostics(0.0, pack(r0, np.zeros(3), q0, omega0), config, particles,
                               matrix_cache=cache)
    p, m = np.asarray(diag["p"]), np.asarray(diag["m"])
    E_inc = gaussian_beam_fields(np.asarray(diag["r_particle_lab"]), 0.0, config)[0]

    a = float(config.field_angle)
    e_lab = np.array([np.cos(a), np.sin(a), 0.0])
    e_body = quat_rotate_inverse(q0, e_lab)
    # As in run_direction_split_point: the cached Green's operator is body-frame data (its
    # diagonal, the self term, is zero), so the dipoles and e are rotated into the body frame.
    d_body = np.concatenate([quat_rotate_inverse(q0, p), quat_rotate_inverse(q0, m)], axis=1)
    E_ij = np.einsum("ijab,jb->ija", cache.g6_body[:, :, 0:3, :], d_body)   # (N, N, 3), body
    T = E_ij @ e_body
    inc = E_inc @ e_lab
    abs_T, pow_E = np.abs(T), np.sum(np.abs(E_ij) ** 2, axis=2)
    xy = pos_body[:, :2] / float(config.particle_spacing)
    ring = np.rint(np.max(np.abs(xy[None, :, :] - xy[:, None, :]), axis=2))   # 0 = disk i itself
    masks = [(ring >= 1) & (ring <= k) for k in radii]
    return {"total": T.sum(axis=1) / inc,
            "near": np.array([(T * mk).sum(axis=1) for mk in masks]) / inc,
            "abs_total": abs_T.sum(axis=1) / np.abs(inc),
            "abs_near": np.array([(abs_T * mk).sum(axis=1) for mk in masks]) / np.abs(inc),
            "pow_total": pow_E.sum(axis=1) / np.abs(inc) ** 2,
            "pow_near": np.array([(pow_E * mk).sum(axis=1) for mk in masks]) / np.abs(inc) ** 2,
            "n_near": np.array([mk.sum(axis=1) for mk in masks]),
            "radii": [int(k) for k in radii], "pos_body": pos_body,
            "n_particles": int(len(pos_body))}


def run_tilt_response_point(config: SimulationConfig, betas_deg) -> dict:
    """The response of the two halves of the coupled sail when it is ACTUALLY tilted by beta about
    +y (which lowers body x > 0): positions, disk orientations and the beam at the tilted disks,
    the full pipeline -- what the phase picture of run_direction_split_point(x_stretch) and the
    phase-only run_phase_response_point approximate.

    The response of disk i is r_i = |e . E_loc(r_i)| / |e . E_inc(r_i)| along the incident
    polarization e, both at the disk's tilted lab position. Returned per tilt: the mean r over
    the lowered (body x > 0) and the raised (x < 0) half. Tilting changes only q, so ONE
    factorization serves every tilt (MODEL.md Section 6.5)."""
    if not config.enable_particle_coupling:
        raise ValueError("run_tilt_response_point needs enable_particle_coupling=True")
    from cda_solver import total_fields
    from fields import gaussian_beam_fields

    particles = init_particles(config)
    x = particles["pos_body"][:, 0]
    lowered, raised = x > 0, x < 0
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    r0 = np.asarray(config.initial_position, dtype=float)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    a = float(config.field_angle)
    e = np.array([np.cos(a), np.sin(a), 0.0])
    report_progress("factorizing the interaction matrix...", 0, len(betas_deg) + 1)
    cache = build_cda_matrix_cache(particles, config)
    out = {"f_lowered": [], "f_raised": []}
    for i, beta in enumerate(betas_deg):
        report_progress(f"tilt {beta:g} deg...", i + 1, len(betas_deg) + 1)
        q = _tilted_q(1, float(np.radians(beta)), q0)
        diag = compute_diagnostics(0.0, pack(r0, np.zeros(3), q, omega0), config, particles,
                                   matrix_cache=cache)
        r_lab = np.asarray(diag["r_particle_lab"])
        E, B, gE, gB = gaussian_beam_fields(r_lab, 0.0, config)
        Et = total_fields(r_lab, diag["p"], diag["m"], E, B, gE, gB, config,
                          matrix_cache=cache, q=q)[0]
        r = np.abs(Et @ e) / np.abs(E @ e)
        out["f_lowered"].append(float(r[lowered].mean()))
        out["f_raised"].append(float(r[raised].mean()))
    out["betas_deg"] = [float(b) for b in betas_deg]
    out["n_particles"] = int(len(x))
    return out


def run_phase_response_point(config: SimulationConfig, betas_deg) -> dict:
    """How the tilt's PHASE alone changes the
    local-field response of the two halves of the coupled sail.

    The sail is held untilted, every disk keeping its designed orientation (config.theta, the
    tilt toward the centre that makes each disk scatter preferentially inward), and the same
    interaction matrix. Only the incident field changes: E and B are multiplied by the phase a
    sail tilt of beta about +y imprints, exp(-i k x_i sin beta) -- a disk at body x sits at
    z = -x sin(beta) when the sail is tilted. This is the complement of the uniform-phase
    ablation (_hypothesis_c_patches), which keeps the tilt's rotation of the disks and removes
    this phase; together they separate the two things a tilt does.

    The response of disk i is r_i = |e . E_loc(r_i)| / |e . E_inc'(r_i)| along the incident
    polarization e (E_inc' the phased incident field), which includes the light every other
    disk rescatters toward it from both sides, to all orders. Returned per tilt: the mean r over
    the lowered (body x > 0) and the raised (x < 0) half, and the lever-arm moment <x r>/R. One
    factorization; one back-substitution per tilt."""
    if not config.enable_particle_coupling:
        raise ValueError("run_phase_response_point needs enable_particle_coupling=True")
    from cda_solver import solve_cda, total_fields
    from fields import gaussian_beam_fields
    from polarizability import get_dynamic_alpha_blocks
    from constants import C0

    particles = init_particles(config)
    pos = particles["pos_body"]
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    k = config.omega / C0
    report_progress("factorizing the interaction matrix...", 0, len(betas_deg) + 1)
    cache = build_cda_matrix_cache(particles, config)
    blocks = get_dynamic_alpha_blocks(config, particles["n_e"], particles["n_m"],
                                      particles["f_hat"], config.omega, k)
    E, B, gE, gB = gaussian_beam_fields(pos, 0.0, config)
    a = float(config.field_angle)
    e = np.array([np.cos(a), np.sin(a), 0.0])
    lowered, raised = pos[:, 0] > 0, pos[:, 0] < 0
    out = {key: [] for key in ("f_lowered", "f_raised", "moment")}
    for i, beta in enumerate(betas_deg):
        report_progress(f"phase of a {beta:g} deg tilt...", i + 1, len(betas_deg) + 1)
        ph = np.exp(-1j * k * pos[:, 0] * np.sin(np.radians(beta)))[:, None]
        Ep, Bp = E * ph, B * ph
        p, m = solve_cda(pos, Ep, Bp, blocks, config, matrix_cache=cache, q=q0)
        Et = total_fields(pos, p, m, Ep, Bp, gE, gB, config, matrix_cache=cache, q=q0)[0]
        r = np.abs(Et @ e) / np.abs(Ep @ e)
        out["f_lowered"].append(float(r[lowered].mean()))
        out["f_raised"].append(float(r[raised].mean()))
        out["moment"].append(float(np.mean(pos[:, 0] * r) / config.sail_radius))
    out["betas_deg"] = [float(b) for b in betas_deg]
    out["n_particles"] = int(len(pos))
    return out


ORDER_SCAN_PARTICLES = ("inward", "right", "isotropic")


def _isotropic_uniaxial_config(config: SimulationConfig) -> SimulationConfig:
    """The uniaxial_constant particle replaced by its orientation average: every component of the
    electric and of the magnetic polarizability set to (2 alpha_perp + alpha_parallel) / 3, the
    trace average, so the particle has no preferred axis at all. A passive particle stays passive
    (Im alpha >= (2/3) k^3 |alpha|^2 survives averaging), but the average of components that sit
    ON the lossless bound lies slightly inside it, so this particle absorbs a little."""
    if config.polarizability_model != "uniaxial_constant":
        raise ValueError("the isotropic order-scan particle is defined for uniaxial_constant only")
    upd = {}
    for kind in ("ee", "mm"):
        for part in ("re", "im"):
            avg = (2.0 * getattr(config, f"uniaxial_alpha_{kind}_perp_{part}")
                   + getattr(config, f"uniaxial_alpha_{kind}_parallel_{part}")) / 3.0
            upd[f"uniaxial_alpha_{kind}_perp_{part}"] = avg
            upd[f"uniaxial_alpha_{kind}_parallel_{part}"] = avg
    return config.with_updates(**upd)


def _square_sail_particles(config: SimulationConfig, n_side: int, particle: str,
                           tilt_deg: float) -> dict:
    """A SQUARE sail: n_side x n_side disks at config.particle_spacing, centred on the origin.
    n_side must be even, so no column sits at x = 0 and every disk belongs to one half. Each
    disk's symmetry axis f lies in the xz plane at tilt_deg from z:
        "inward"     right half (x > 0) tilted toward -x, left half toward +x -- the x-only
                     version of the circular sail's inward design (theta < 0, f toward the centre)
        "right"      every disk tilted toward +x
        "isotropic"  f = z (irrelevant: the caller makes the polarizability isotropic)
    Positions are ordered row-major in (x index, y index), so they reshape to (n, n, 3).
    For uniaxial models only f_hat is used; n_e, n_m are filled to complete the frame."""
    if n_side % 2:
        raise ValueError("n_side must be even (no column at x = 0)")
    if particle not in ORDER_SCAN_PARTICLES:
        raise ValueError(f"particle must be one of {ORDER_SCAN_PARTICLES}, not {particle!r}")
    d = float(config.particle_spacing)
    c = (np.arange(n_side) - (n_side - 1) / 2.0) * d
    xs, ys = np.meshgrid(c, c, indexing="ij")
    pos = np.stack([xs.ravel(), ys.ravel(), np.zeros(n_side * n_side)], axis=1)
    t = np.radians(tilt_deg)
    if particle == "inward":
        sx = -np.sign(pos[:, 0]) * np.sin(t)
    elif particle == "right":
        sx = np.full(len(pos), np.sin(t))
    else:
        sx = np.zeros(len(pos))
    cz = np.sqrt(1.0 - sx ** 2)
    f_hat = np.stack([sx, np.zeros_like(sx), cz], axis=1)
    n_e = np.tile([0.0, 1.0, 0.0], (len(pos), 1))      # f is in the xz plane, so y is normal to it
    n_m = np.cross(f_hat, n_e)
    n = len(pos)
    return {"pos_body": pos, "n_e": n_e, "n_m": n_m, "f_hat": f_hat,
            "alpha_ee": np.full(n, config.default_alpha_ee, dtype=complex),
            "alpha_mm": np.full(n, config.default_alpha_mm, dtype=complex),
            "alpha_em": np.zeros(n, dtype=complex), "alpha_me": np.zeros(n, dtype=complex)}


def _order_powers(x, y, p, m, k: float, d: float, u_inc, grid_step: float, max_order: int,
                  chunk: int = 48) -> dict:
    """Far-field power [W] the dipoles radiate, sorted by diffraction order. Body frame.

    x (n,), y (n,): the lattice coordinates; p, m: (n, n, 3) complex dipoles on that grid
    (index [a, b] at (x_a, y_b), z = 0). The far field in direction u is
        E = k^2 e^{ikr} / (4 pi eps0 r) [ (I - u u) P(u) - u x M(u) / c ],
        P(u) = sum_ab p_ab exp(-i k (u_x x_a + u_y y_b))   (M likewise),
    so dP/dOmega = c k^4 |...|^2 / (32 pi^2 eps0). The sphere is parametrized about the y axis,
    u = (s cos psi, u_y, s sin psi) with s = sqrt(1 - u_y^2): then dOmega = du_y dpsi exactly,
    a uniform grid in (u_y, psi) carries equal weights, and the grazing directions along +-x
    (where the m = +-2 orders open) are ordinary interior points -- in the usual (theta, phi)
    or (u_x, u_y) parametrizations they sit on a coordinate singularity. P(u) factorizes on the
    lattice: the sum over y is done once per u_y.

    A direction belongs to order (m, n) = (round((u_x - u_inc_x) / g), round((u_y - u_inc_y) / g)),
    g = 2 pi / (k d): the Brillouin-zone partition around each order direction, so the power of a
    finite sail's order includes its whole lobe, and an order that is just evanescent still
    collects the edge of its lobe that leaks into real directions. Also returned: the PEAK
    radiant intensity dP/dOmega [W/sr] in each (m, 0) zone and hemisphere -- what a detector at
    the lobe's centre sees, independent of how widely the lobe is spread. Returned: power into (m, 0)
    for |m| <= max_order, transmitted (u_z > 0, the side the beam travels to) and reflected;
    the same summed over every n ("column" m); the whole sphere."""
    g = 2.0 * np.pi / (k * d)
    # Even / multiple-of-4 counts keep the grid itself symmetric under x -> -x and z -> -z.
    n_uy = 2 * int(np.ceil(1.0 / grid_step))
    n_psi = 4 * int(np.ceil(np.pi / (2.0 * grid_step)))
    uy = -1.0 + (np.arange(n_uy) + 0.5) * (2.0 / n_uy)
    psi = (np.arange(n_psi) + 0.5) * (2.0 * np.pi / n_psi)
    cpsi, spsi = np.cos(psi), np.sin(psi)
    w = (2.0 / n_uy) * (2.0 * np.pi / n_psi)
    pref = C0 * k ** 4 / (32.0 * np.pi ** 2 * EPS0)
    dip = np.concatenate([p, m / C0], axis=2)                       # (n, n, 6)
    orders = np.arange(-max_order, max_order + 1)
    n0_t, n0_r = np.zeros(len(orders)), np.zeros(len(orders))
    pk_t, pk_r = np.zeros(len(orders)), np.zeros(len(orders))   # peak dP/dOmega [W/sr]
    col = np.zeros(len(orders))
    total = 0.0
    for i0 in range(0, n_uy, chunk):
        uyc = uy[i0:i0 + chunk]
        s = np.sqrt(1.0 - uyc ** 2)
        Ty = np.einsum("yb,abc->yac", np.exp(-1j * k * np.outer(uyc, y)), dip)   # (ny, a, 6)
        ux = s[:, None] * cpsi[None, :]                                          # (ny, npsi)
        uz = s[:, None] * spsi[None, :]
        D = np.einsum("ypa,yac->ypc", np.exp(-1j * k * ux[:, :, None] * x[None, None, :]), Ty)
        P, M = D[..., :3], D[..., 3:]
        u = np.stack([ux, np.broadcast_to(uyc[:, None], ux.shape), uz], axis=-1)
        V = P - u * np.sum(u * P, axis=-1, keepdims=True) - np.cross(u, M)
        dP = pref * w * np.sum(np.abs(V) ** 2, axis=-1)                         # (ny, npsi) [W]
        total += float(dP.sum())
        mi = np.rint((ux - u_inc[0]) / g).astype(int)
        ni = np.rint((uyc[:, None] - u_inc[1]) / g).astype(int)
        for j, mo in enumerate(orders):
            in_m = mi == mo
            col[j] += float(dP[in_m].sum())
            sel = in_m & (ni == 0)
            n0_t[j] += float(dP[sel & (uz > 0)].sum())
            n0_r[j] += float(dP[sel & (uz <= 0)].sum())
            for pk, side in ((pk_t, uz > 0), (pk_r, uz <= 0)):
                if np.any(sel & side):
                    pk[j] = max(pk[j], float(dP[sel & side].max()) / w)
    return {"orders": orders, "n0_trans": n0_t, "n0_refl": n0_r, "column": col, "total": total,
            "peak_trans": pk_t, "peak_refl": pk_r}


def run_order_scan(config: SimulationConfig, tilts_deg, n_side: int, particle: str,
                   tilt_deg: float, grid_step: float = 0.003, max_order: int = 2) -> dict:
    """Diffraction orders of a SQUARE sail (_square_sail_particles) as the whole sail is tilted
    by each of tilts_deg about +y (which lowers body x > 0), at the config's spacing, beam and
    polarizability; "isotropic" replaces the particle with its orientation average
    (_isotropic_uniaxial_config). At every tilt the full coupled problem is solved (positions,
    disk orientations and the beam at the tilted disks; one factorization for the whole scan,
    MODEL.md Section 6.5) and the power the dipoles radiate is sorted into orders in the sail's
    own frame (_order_powers): order m lies at u_x = u_inc_x + m lambda / d, with
    u_inc = (-sin beta, 0, cos beta) the beam direction in the sail frame.

    Every power is returned as an efficiency, divided by the beam intensity at the sail centre
    times the sail's area N d^2. "eta_ext" is the extinction from the dipoles,
    (omega / 2) sum [Im(p . E_inc*) + Im(m . B_inc*)], on the same scale: for the lossless
    tilted-disk particles it must equal "eta_total" (the check on the far-field integration)."""
    if not config.enable_particle_coupling:
        raise ValueError("run_order_scan needs enable_particle_coupling=True")
    from fields import gaussian_beam_fields
    from quaternion import quat_rotate_inverse

    cfg = _isotropic_uniaxial_config(config) if particle == "isotropic" else config
    particles = _square_sail_particles(cfg, int(n_side), particle, float(tilt_deg))
    pos = particles["pos_body"]
    n = int(n_side)
    d = float(cfg.particle_spacing)
    k = cfg.omega / C0
    axis = (np.arange(n) - (n - 1) / 2.0) * d
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    r0 = np.zeros(3)
    E0 = gaussian_beam_fields(np.zeros((1, 3)), 0.0, cfg)[0][0]
    I0 = 0.5 * EPS0 * C0 * float(np.sum(np.abs(E0) ** 2))
    norm = I0 * len(pos) * d * d
    report_progress("factorizing the interaction matrix...", 0, len(tilts_deg) + 1)
    cache = build_cda_matrix_cache(particles, cfg)
    keys = ("eta_trans", "eta_refl", "eta_column", "eta_total", "eta_ext", "u_inc_x",
            "peak_trans", "peak_refl")
    out = {key: [] for key in keys}
    for i, beta in enumerate(tilts_deg):
        report_progress(f"tilt {beta:g} deg...", i + 1, len(tilts_deg) + 1)
        q = _tilted_q(1, float(np.radians(beta)), q0)
        diag = compute_diagnostics(0.0, pack(r0, np.zeros(3), q, np.zeros(3)), cfg, particles,
                                   matrix_cache=cache)
        p_lab, m_lab = np.asarray(diag["p"]), np.asarray(diag["m"])
        E, B, _, _ = gaussian_beam_fields(np.asarray(diag["r_particle_lab"]), 0.0, cfg)
        ext = 0.5 * cfg.omega * float(np.sum(np.imag(np.sum(p_lab * np.conj(E), axis=1)
                                                     + np.sum(m_lab * np.conj(B), axis=1))))
        u_inc = quat_rotate_inverse(q, np.array([0.0, 0.0, 1.0]))
        pw = _order_powers(axis, axis, quat_rotate_inverse(q, p_lab).reshape(n, n, 3),
                           quat_rotate_inverse(q, m_lab).reshape(n, n, 3), k, d, u_inc,
                           float(grid_step), int(max_order))
        out["eta_trans"].append(pw["n0_trans"] / norm)
        out["eta_refl"].append(pw["n0_refl"] / norm)
        out["eta_column"].append(pw["column"] / norm)
        out["peak_trans"].append(pw["peak_trans"] / norm)        # [1/sr]
        out["peak_refl"].append(pw["peak_refl"] / norm)
        out["eta_total"].append(pw["total"] / norm)
        out["eta_ext"].append(ext / norm)
        out["u_inc_x"].append(float(u_inc[0]))
    for key in ("eta_trans", "eta_refl", "eta_column", "peak_trans", "peak_refl"):
        out[key] = np.array(out[key])
    out.update({"tilts_deg": [float(b) for b in tilts_deg], "orders": pw["orders"],
                "n_particles": int(len(pos)), "n_side": n, "side_um": float(n * d * 1e6),
                "particle": particle, "disk_tilt_deg": float(tilt_deg),
                "grid_step": float(grid_step), "lambda_over_d": float(2 * np.pi / (k * d))})
    return out


TILT_FORCE_SAILS = ("disk", "square", "half_plus", "half_minus")


def _tilt_force_particles(config: SimulationConfig, sail: str, n_side: int, particle: str,
                          disk_tilt_deg: float) -> dict:
    """The sail of run_tilt_force_scan / run_lpa_tilt_force_scan:
        "disk"        the config's own circular sail (init_particles, disks set by config.theta)
        "square"      _square_sail_particles(config, n_side, particle, disk_tilt_deg)
        "half_plus"   the body x > 0 half of the circular sail, alone -- same disks, same
        "half_minus"  orientations, same positions (so the torque is still about the full
                      sail's centre); the two halves solved separately and summed give the sail
                      WITHOUT the light that crosses between them"""
    if sail == "square":
        return _square_sail_particles(config, int(n_side), particle, float(disk_tilt_deg))
    particles = init_particles(config)
    if sail == "disk":
        return particles
    if sail in ("half_plus", "half_minus"):
        x = particles["pos_body"][:, 0]
        keep = x > 0 if sail == "half_plus" else x < 0
        return {k: v[keep] for k, v in particles.items()}
    raise ValueError(f"sail must be one of {TILT_FORCE_SAILS}, not {sail!r}")


def run_tilt_force_scan(config: SimulationConfig, tilts_deg, sail: str = "disk", n_side: int = 24,
                        particle: str = "right", disk_tilt_deg: float = 45.0,
                        per_disk: bool = False, per_half: bool = False,
                        save_path: str | None = None, field_angles_deg=None) -> dict:
    """field_angles_deg (for the unpolarized beam): a list of polarization angles
    (config.field_angle, in deg). The interaction matrix -- and with
    include_scattered_field_gradient its gradient operators -- does not depend on the
    polarization, so ONE factorization serves every angle: the tilt scan below is repeated per
    angle through the same cache. save_path must then contain "{fa}", replaced by the angle
    (e.g. ".../fa{fa}/d2.0900.npz"); the result is {"by_field_angle": {"<angle>": <the usual
    result dict>}, "n_particles"}. None keeps the single-scan behaviour exactly.

    The total force and torque on the sail as the whole sail is tilted by each of tilts_deg
    about +y (which lowers body x > 0), at the config's own position and orientation, the full
    pipeline at every tilt (positions, disk orientations and the beam at the tilted disks).

        sail="disk"    the config's own circular sail (init_particles, disks set by config.theta)
        sail="square"  _square_sail_particles(config, n_side, particle, disk_tilt_deg)

    Returned in the lab frame: "F_total" (T, 3) [N] and "tau_total" (T, 3) [N m], the torque
    about the sail centre. per_disk adds every disk's dipoles per tilt, "p" and "m" (T, N, 3)
    complex, lab frame, and "pos_body" (N, 3). per_half adds the force summed over the disks of
    each half of the WHOLE solved sail, "F_half_plus" (body x > 0, the half a positive tilt
    lowers) and "F_half_minus" (body x < 0), (T, 3) [N] each, with their disk counts
    "n_half_plus" / "n_half_minus"; disks ON x = 0 belong to neither, so the two sums add up to
    F_total minus that column. It also adds each half's torque about the sail centre,
    "tau_half_plus" / "tau_half_minus" (T, 3) [N m].

    save_path writes EVERY disk's lab-frame force and dipoles at every tilt to that .npz on the
    machine running this job (for big scans kept on that machine, not sent back as JSON):
    "F_particle" (T, N, 3) float32 [N], "p" (T, N, 3) complex64 [C m], "m" (T, N, 3) complex64
    [A m^2], plus "pos_body" (N, 3) and "f_hat" (N, 3) float64, "tilts_deg" (T,), "q" (T, 4)
    (scalar-last, positions in the lab frame are quat_rotate(q, pos_body) + initial_position),
    and "F_total" / "tau_total" (T, 3) float64, written atomically (temp file + os.replace).
    Single precision is ~7 digits, beyond what this ill-conditioned solve resolves anyway
    (MODEL.md Section 6.5). Tilting changes only q, so ONE factorization serves the whole
    scan (MODEL.md Section 6.5); uncoupled configs need no cache (Section 10.1 item 1)."""
    particles = _tilt_force_particles(config, sail, n_side, particle, disk_tilt_deg)
    cache = None
    if config.enable_particle_coupling:
        report_progress("factorizing the interaction matrix...", 0, len(tilts_deg) + 1)
        cache = build_cda_matrix_cache(particles, config)
    if field_angles_deg is None:
        return _tilt_force_scan_one(config, tilts_deg, sail, n_side, particle, disk_tilt_deg,
                                    per_disk, per_half, save_path, particles, cache)
    if save_path and "{fa}" not in save_path:
        raise ValueError('with field_angles_deg, save_path must contain "{fa}"')
    by = {}
    for a in field_angles_deg:
        cfg_a = config.with_updates(field_angle=float(np.radians(float(a))))
        sp_a = save_path.replace("{fa}", f"{float(a):g}") if save_path else None
        by[f"{float(a):g}"] = _tilt_force_scan_one(cfg_a, tilts_deg, sail, n_side, particle,
                                                   disk_tilt_deg, per_disk, per_half, sp_a,
                                                   particles, cache)
    return {"by_field_angle": by, "n_particles": int(len(particles["pos_body"])),
            "field_angles_deg": [float(a) for a in field_angles_deg]}


def _tilt_force_scan_one(config, tilts_deg, sail, n_side, particle, disk_tilt_deg, per_disk,
                         per_half, save_path, particles, cache) -> dict:
    """run_tilt_force_scan's tilt loop at one polarization, through a given cache."""
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    r0 = np.asarray(config.initial_position, dtype=float)
    omega0 = np.asarray(config.initial_angular_velocity, dtype=float)
    x_body = np.asarray(particles["pos_body"], dtype=float)[:, 0]
    plus, minus = x_body > 0, x_body < 0
    F, tau, ps, ms, Fp, Fm, Tp, Tm, qs = [], [], [], [], [], [], [], [], []
    n_part, n_tilt = len(x_body), len(tilts_deg)
    if save_path:
        sF = np.empty((n_tilt, n_part, 3), dtype=np.float32)
        sp = np.empty((n_tilt, n_part, 3), dtype=np.complex64)
        sm = np.empty((n_tilt, n_part, 3), dtype=np.complex64)
    for i, beta in enumerate(tilts_deg):
        report_progress(f"tilt {beta:g} deg...", i + 1, len(tilts_deg) + 1)
        q = _tilted_q(1, float(np.radians(beta)), q0)
        qs.append(q)
        diag = compute_diagnostics(0.0, pack(r0, np.zeros(3), q, omega0), config, particles,
                                   matrix_cache=cache)
        F.append(np.asarray(diag["F_total"], dtype=float))
        tau.append(np.asarray(diag["tau_total"], dtype=float))
        if per_disk:
            ps.append(np.asarray(diag["p"]))
            ms.append(np.asarray(diag["m"]))
        if per_half:
            Fpart = np.asarray(diag["F_particle"], dtype=float)
            arm = np.asarray(diag["r_particle_lab"], dtype=float) - r0
            Fp.append(Fpart[plus].sum(axis=0))
            Fm.append(Fpart[minus].sum(axis=0))
            Tp.append(np.cross(arm[plus], Fpart[plus]).sum(axis=0))
            Tm.append(np.cross(arm[minus], Fpart[minus]).sum(axis=0))
        if save_path:
            sF[i] = diag["F_particle"]
            sp[i] = diag["p"]
            sm[i] = diag["m"]
    if save_path:
        import os
        path = os.path.expanduser(save_path)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, F_particle=sF, p=sp, m=sm,
                     pos_body=np.asarray(particles["pos_body"], dtype=float),
                     f_hat=np.asarray(particles["f_hat"], dtype=float),
                     tilts_deg=np.asarray(tilts_deg, dtype=float), q=np.array(qs),
                     F_total=np.array(F), tau_total=np.array(tau),
                     initial_position=r0, config_json=np.array(json.dumps(config.to_json_dict())))
        os.replace(tmp, path)
    out = {"F_total": np.array(F), "tau_total": np.array(tau),
           "tilts_deg": [float(b) for b in tilts_deg], "sail": sail,
           "n_particles": int(len(particles["pos_body"]))}
    if per_disk:
        out.update({"p": np.array(ps), "m": np.array(ms), "pos_body": particles["pos_body"]})
    if per_half:
        out.update({"F_half_plus": np.array(Fp), "F_half_minus": np.array(Fm),
                    "tau_half_plus": np.array(Tp), "tau_half_minus": np.array(Tm),
                    "n_half_plus": int(plus.sum()), "n_half_minus": int(minus.sum())})
    if save_path:
        out["saved_path"] = path
    if sail == "square":
        out.update({"n_side": int(n_side), "particle": particle,
                    "disk_tilt_deg": float(disk_tilt_deg)})
    return out


def _lpa_alpha6(config: SimulationConfig, particles: dict) -> np.ndarray:
    """Every disk's 6x6 polarizability (N, 6, 6), body frame, for the local-periodic cells."""
    from polarizability import get_dynamic_alpha_blocks

    if config.enable_doppler_shifted_polarizability:
        raise ValueError("local-periodic approximation: a Doppler-shifted polarizability is not "
                         "a fixed property of the cell")
    k = config.omega / C0
    blocks = get_dynamic_alpha_blocks(config, particles["n_e"], particles["n_m"],
                                      particles["f_hat"], config.omega, k)
    alpha6 = np.zeros((len(particles["pos_body"]), 6, 6), dtype=complex)
    alpha6[:, 0:3, 0:3] = blocks["alpha_ee"]
    alpha6[:, 0:3, 3:6] = blocks["alpha_em"]
    alpha6[:, 3:6, 0:3] = blocks["alpha_me"]
    alpha6[:, 3:6, 3:6] = blocks["alpha_mm"]
    return alpha6


def _lpa_force_torque(config: SimulationConfig, pos_body, alpha6, q, r_com) -> dict:
    """The sail's force and torque in the local-periodic approximation (MODEL.md Section 6.7;
    needs the module periodic_cda, which is not part of this repository)
    with the sail at orientation q and centre r_com: one Ewald lattice sum (the cells share a
    lattice and a beam direction), N 6x6 Bloch solves, the cells' momentum-balance forces.
    Returned in the lab frame: "F_total" (3,), "tau_total" (3,) about r_com, plus
    "energy_mismatch" (the largest |absorbed fraction| over the cells), "n_orders" and the
    cells' Bloch dipoles "d6_body" (N, 6), body frame."""
    import periodic_cda as pc
    from fields import gaussian_beam_fields
    from quaternion import quat_rotate, quat_rotate_inverse

    k = config.omega / C0
    d = float(config.particle_spacing)
    r_lab = quat_rotate(q, pos_body) + r_com
    E_lab, B_lab, _, _ = gaussian_beam_fields(r_lab, 0.0, config)
    E_body, B_body = quat_rotate_inverse(q, E_lab), quat_rotate_inverse(q, B_lab)
    k_hat = quat_rotate_inverse(q, np.array([0.0, 0.0, 1.0]))
    S = (pc.lattice_green6(k, k * k_hat[:2], d) if config.enable_particle_coupling
         else np.zeros((6, 6), dtype=complex))
    d6 = pc.lattice_dipoles(alpha6, S, np.concatenate([E_body, B_body], axis=1))
    F_body, absorbed = pc.cell_forces(d6[:, 0:3], d6[:, 3:6], E_body, k_hat, k, d)
    F_lab = quat_rotate(q, F_body)
    return {"F_total": F_lab.sum(axis=0), "tau_total": np.cross(r_lab - r_com, F_lab).sum(axis=0),
            "energy_mismatch": float(np.abs(absorbed).max()),
            "n_orders": int(len(pc.propagating_orders(k, k * k_hat[:2], d)[1])),
            "d6_body": d6}


def run_lpa_tilt_force_scan(config: SimulationConfig, tilts_deg, sail: str = "disk",
                            n_side: int = 24, particle: str = "right",
                            disk_tilt_deg: float = 45.0, per_disk: bool = False) -> dict:
    """run_tilt_force_scan's scan in the LOCAL-PERIODIC APPROXIMATION (MODEL.md Section 6.7;
    needs the module periodic_cda, which is not part of this repository): every disk is a
    cell of an infinite lattice of copies of itself (same tensor,
    same orientation, the sail's spacing), the cells do not interact, each one's dipoles are
    the Bloch solution of its lattice under the plane wave the beam presents to it (its local
    amplitude, the beam direction in the sail frame), and its force is the momentum balance of
    that lattice's diffraction orders. F_total = sum of the cell forces, tau_total = sum of
    r x F about the sail centre, lab frame, same keys as run_tilt_force_scan, plus
    "energy_mismatch" (T,): the largest |absorbed fraction of the incident power| over the
    cells at each tilt -- ~0 for the lossless disk, the check on the lattice sum -- and
    "n_orders" (T,): how many orders propagate; per_disk adds the cells' Bloch dipoles "p" and
    "m" (T, N, 3) complex, rotated to the lab frame, and "pos_body" (N, 3), as
    run_tilt_force_scan does. With enable_particle_coupling=False the lattice sum is dropped (a
    sheet of isolated dipoles -- NOT energy conserving, and not the same model as the uncoupled
    full solve)."""
    from quaternion import quat_rotate

    particles = _tilt_force_particles(config, sail, n_side, particle, disk_tilt_deg)
    pos_body = particles["pos_body"]
    n = len(pos_body)
    alpha6 = _lpa_alpha6(config, particles)
    q0 = np.asarray(config.initial_orientation_quat, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    r0 = np.asarray(config.initial_position, dtype=float)
    F, tau, mismatch, n_orders, ps, ms = [], [], [], [], [], []
    for i, beta in enumerate(tilts_deg):
        report_progress(f"tilt {beta:g} deg...", i, len(tilts_deg))
        q = _tilted_q(1, float(np.radians(beta)), q0)
        res = _lpa_force_torque(config, pos_body, alpha6, q, r0)
        F.append(res["F_total"])
        tau.append(res["tau_total"])
        mismatch.append(res["energy_mismatch"])
        n_orders.append(res["n_orders"])
        if per_disk:
            ps.append(quat_rotate(q, res["d6_body"][:, 0:3]))
            ms.append(quat_rotate(q, res["d6_body"][:, 3:6]))
    out = {"F_total": np.array(F), "tau_total": np.array(tau),
           "energy_mismatch": np.array(mismatch), "n_orders": np.array(n_orders),
           "tilts_deg": [float(b) for b in tilts_deg], "sail": sail, "n_particles": int(n)}
    if per_disk:
        out.update({"p": np.array(ps), "m": np.array(ms), "pos_body": pos_body})
    if sail == "square":
        out.update({"n_side": int(n_side), "particle": particle,
                    "disk_tilt_deg": float(disk_tilt_deg)})
    return out


def _bisection_measure(res: dict, criterion: str) -> float:
    """The stability measure a bisection step is judged by (stable iff <= tol):
    "in_plane" -- the (x, tilt_y) block alone (max_real_no_spin, the default);
    "both" -- the worse of the two blocks (max_real_both, MODEL.md Section 5.7.1a);
    "unpolarized" -- the single block of an UNPOLARIZED beam (the criterion used for the
    paper): the incoherent
    average of the E-along-x and E-along-y responses, whose (x, tilt_y) block is
    [[(k_dd + k_yy)/2, (k_db - k_ya)/2], [(k_bd - k_ay)/2, (k_bb + k_aa)/2]] (the 90-degree
    rotation that exchanges the polarizations maps (x, tilt_y) onto (y, -tilt_x)), its
    (y, tilt_x) block being identical by the four-fold symmetry."""
    if criterion == "in_plane":
        return float(res["max_real_no_spin"])
    if criterion == "both":
        return float(res["max_real_both"])
    if criterion == "unpolarized":
        a = 0.5 * (res["k_dd"] + res["k_yy"])
        b = 0.5 * (res["k_db"] - res["k_ya"])
        c = 0.5 * (res["k_bd"] - res["k_ay"])
        d = 0.5 * (res["k_bb"] + res["k_aa"])
        jac = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
                        [a, b, 0.0, 0.0], [c, d, 0.0, 0.0]])
        ev = np.linalg.eigvals(jac)
        return float(np.max(np.real(ev))) / max(float(np.max(np.abs(ev))), 1e-30)
    raise ValueError(f"unknown bisection criterion {criterion!r}")


def run_critical_bisection(config: SimulationConfig, axis: str, lo: float, hi: float, steps: int,
                           stable_above: bool = True, tol: float = 1e-6,
                           criterion: str = "in_plane", dtheta_deg: float = None) -> dict:
    """Bisection for the stability boundary along one parameter: `axis` is "spacing" (the
    lattice constant, values in um) or "theta" (the thruster tilt, values in deg, config
    sign); everything else comes from `config`. Assumes a single crossing
    inside [lo, hi] with the stable side above the crossing (`stable_above`, else below) -- the
    endpoints themselves are not evaluated. Each step is one spin-free stability verdict from
    run_stiffness_point (with tilt step dtheta_deg), judged by `criterion`
    (_bisection_measure): stable = the measure, the largest eigenvalue real part relative to
    the largest |eigenvalue|, is <= tol.
    Returns the final bracket, its midpoint as the critical value, and every step's
    (value, stable, measure)."""
    history = []
    for k in range(int(steps)):
        mid = 0.5 * (lo + hi)
        if axis == "spacing":
            cfg = config.with_updates(particle_spacing=mid * 1e-6)
        elif axis == "theta":
            cfg = config.with_updates(theta=float(np.radians(mid)))
        else:
            raise ValueError(f"unknown bisection axis {axis!r}")
        report_progress(f"bisection step {k + 1}/{steps}: {axis} = {mid:.6g}", k, int(steps))
        res = run_stiffness_point(cfg, dtheta_rad=None if dtheta_deg is None
                                  else float(np.radians(dtheta_deg)))
        measure = _bisection_measure(res, criterion)
        stable = bool(measure <= tol)
        history.append([float(mid), stable, measure])
        if stable == stable_above:   # mid is on the stable side -> the crossing lies below it
            hi = mid
        else:
            lo = mid
    return {"critical": 0.5 * (lo + hi), "lo": lo, "hi": hi, "history": history,
            "n_particles": int(res["n_particles"])}


def _config_from_cli(config_json: str) -> SimulationConfig:
    cfg = SimulationConfig()
    overrides = json.loads(config_json) if config_json else None
    if overrides:
        overrides.pop("omega", None)
        overrides.pop("num_particles", None)
        cfg = cfg.with_updates(**overrides)
    return cfg


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True,
                         choices=["force_field", "stability_streamline", "reduced_jacobian",
                                  "spacing_point", "stiffness_point",
                                  "disk_response_point", "hypothesis_c_point",
                                  "stability_map_column", "critical_bisection",
                                  "dipole_tilt_scan", "direction_split_point",
                                  "phase_response_point", "tilt_response_point",
                                  "order_scan", "neighbour_share_point",
                                  "tilt_force_scan", "lpa_tilt_force_scan"])
    parser.add_argument("--output", required=True, help="Where to write the JSON result.")
    parser.add_argument("--job-dir", default=None)  # accepted for CLI-shape parity with
                                                      # simulator.py; unused (no early-stop here)
    parser.add_argument("--config-json", default=None)
    parser.add_argument("--config-json-file", default=None)
    parser.add_argument("--params-json", default="{}",
                         help='Kind-specific parameters, e.g. {"n_grid": 25, "extent_um": 30.0}.')
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    if args.config_json_file:
        with open(args.config_json_file, "r", encoding="utf-8-sig") as f:
            config_json_text = f.read()
    else:
        config_json_text = args.config_json
    cfg = _config_from_cli(config_json_text)
    params = json.loads(args.params_json)

    t0 = time.time()
    if args.kind == "force_field":
        n_grid = int(params.get("n_grid", FORCE_FIELD_DEFAULT_GRID_SIZE))
        extent_um = float(params["extent_um"])
        result = run_force_field(cfg, n_grid, extent_um)
    elif args.kind == "stability_streamline":
        n_grid = int(params.get("n_grid", STREAMLINE_DEFAULT_GRID_SIZE))
        result = run_stability_streamline(cfg, n_grid)
    elif args.kind == "spacing_point":
        result = run_spacing_point(cfg)
    elif args.kind == "stiffness_point":
        result = run_stiffness_point(cfg, bool(params.get("measure_reference", False)))
    elif args.kind == "disk_response_point":
        result = run_disk_response_point(cfg, float(params.get("x_offset_um", 0.0)) * 1e-6,
                                         bool(params.get("with_stiffness", True)))
    elif args.kind == "hypothesis_c_point":
        result = run_hypothesis_c_point(cfg, tuple(params.get("s_values", HYPOTHESIS_C_S_VALUES)))
    elif args.kind == "stability_map_column":
        result = run_stability_map_column(cfg, params["thetas_deg"],
                                          params.get("variants", list(STABILITY_MAP_VARIANTS)),
                                          params.get("dtheta_deg"))
    elif args.kind == "dipole_tilt_scan":
        result = run_dipole_tilt_scan(cfg, params["tilts_deg"],
                                      float(params.get("x_offset_um", 0.0)),
                                      str(params.get("tilt_axis", "y")))
    elif args.kind == "direction_split_point":
        result = run_direction_split_point(cfg, float(params.get("x_stretch", 0.0)),
                                           bool(params.get("per_disk", False)))
    elif args.kind == "phase_response_point":
        result = run_phase_response_point(cfg, params["betas_deg"])
    elif args.kind == "tilt_response_point":
        result = run_tilt_response_point(cfg, params["betas_deg"])
    elif args.kind == "tilt_force_scan":
        result = run_tilt_force_scan(cfg, params["tilts_deg"], str(params.get("sail", "disk")),
                                     int(params.get("n_side", 24)),
                                     str(params.get("particle", "right")),
                                     float(params.get("disk_tilt_deg", 45.0)),
                                     bool(params.get("per_disk", False)),
                                     bool(params.get("per_half", False)),
                                     params.get("save_path"),
                                     params.get("field_angles_deg"))
    elif args.kind == "lpa_tilt_force_scan":
        result = run_lpa_tilt_force_scan(cfg, params["tilts_deg"], str(params.get("sail", "disk")),
                                         int(params.get("n_side", 24)),
                                         str(params.get("particle", "right")),
                                         float(params.get("disk_tilt_deg", 45.0)),
                                         bool(params.get("per_disk", False)))
    elif args.kind == "neighbour_share_point":
        result = run_neighbour_share_point(cfg, tuple(params.get("radii", NEIGHBOUR_RADII)))
    elif args.kind == "order_scan":
        result = run_order_scan(cfg, params["tilts_deg"], int(params["n_side"]),
                                str(params["particle"]), float(params["disk_tilt_deg"]),
                                float(params.get("grid_step", 0.003)),
                                int(params.get("max_order", 2)))
    elif args.kind == "critical_bisection":
        result = run_critical_bisection(cfg, params["axis"], float(params["lo"]),
                                        float(params["hi"]), int(params["steps"]),
                                        bool(params.get("stable_above", True)),
                                        float(params.get("tol", 1e-6)),
                                        str(params.get("criterion", "in_plane")),
                                        params.get("dtheta_deg"))
    else:
        result = run_reduced_jacobian(cfg)

    with open(args.output, "w") as f:
        json.dump(to_jsonable(result), f)

    print(json.dumps({"status": "done", "output_path": args.output, "duration_s": time.time() - t0}), flush=True)
