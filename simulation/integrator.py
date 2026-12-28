"""Quaternion helpers, RK4 integrator, rigid-body dynamics (MODEL.md Section 8).

Quaternion convention: scalar-LAST [qx, qy, qz, qw] throughout (Section 0 Rule 6).
"""
from __future__ import annotations

import numpy as np

from constants import C0
from fields import gaussian_beam_fields
from cda_solver import solve_cda, total_fields
from relativity import lorentz_boost_fields, lorentz_boost_gradients, lorentz_unboost_force, doppler_shifted_omega
from forces import compute_forces, dipole_torque, total_force_and_torque
from polarizability import get_dynamic_alpha_blocks
from quaternion import quat_to_rotmat, quat_rotate, quat_rotate_inverse, quat_multiply

STATE_SIZE = 13
BEAM_K_HAT = np.array([0.0, 0.0, 1.0])  # beam propagates along +z (Section 3, 4)


def pack(r_com, v_com, q, omega_body) -> np.ndarray:
    return np.concatenate([r_com, v_com, q, omega_body])


def unpack(state: np.ndarray):
    return state[0:3], state[3:6], state[6:10], state[10:13]


_UNPOL_CFG_CACHE: dict = {}


def _unpolarized_pair(config):
    """The two orthogonal linear configs whose mean is the unpolarized response (cached per config
    object: with_updates re-runs the dataclass validation, too slow to repeat every RK4 stage)."""
    hit = _UNPOL_CFG_CACHE.get(id(config))
    if hit is None or hit[0] is not config:
        a = config.field_angle
        hit = (config, config.with_updates(polarization="linear", field_angle=a),
               config.with_updates(polarization="linear", field_angle=a + 0.5 * np.pi))
        _UNPOL_CFG_CACHE.clear()
        _UNPOL_CFG_CACHE[id(config)] = hit
    return hit[1], hit[2]


def _particle_pipeline(t, r_com, v_com, q, omega_body, config, particles, beam_center,
                        matrix_cache=None):
    """Unpolarized beam (config.polarization == "unpolarized"): the incoherent mean of the
    field_angle and field_angle + pi/2 linear responses -- forces and torques averaged, the
    dipoles of the first returned. The matrix cache is polarization-independent and is shared."""
    if getattr(config, "polarization", "linear") == "unpolarized":
        ca, cb = _unpolarized_pair(config)
        Fa, ta, p, m, Fpa, r_lab = _particle_pipeline_one(t, r_com, v_com, q, omega_body, ca, particles,
                                                          beam_center, matrix_cache)
        Fb, tb, _p, _m, Fpb, _r = _particle_pipeline_one(t, r_com, v_com, q, omega_body, cb, particles,
                                                         beam_center, matrix_cache)
        return 0.5 * (Fa + Fb), 0.5 * (ta + tb), p, m, 0.5 * (Fpa + Fpb), r_lab
    return _particle_pipeline_one(t, r_com, v_com, q, omega_body, config, particles, beam_center,
                                  matrix_cache)


def _particle_pipeline_one(t, r_com, v_com, q, omega_body, config, particles, beam_center,
                           matrix_cache=None):
    """Runs the full per-timestep physics pipeline (fields -> boost -> CDA -> forces ->
    unboost -> torque). Shared by state_derivative() and compute_diagnostics().
    Returns (F_total, tau_lab, p, m, F_particle, r_lab).

    matrix_cache: optional CDAMatrixCache (cda_solver.build_cda_matrix_cache), used to short-
    circuit the O((6N)^3) CDA solve/Green's-function rebuild via the rotation-covariance trick
    (MODEL.md Section 6.5) when config.enable_cda_matrix_precomputation is set. Ignored
    whenever config.enable_doppler_shifted_polarizability is also set -- Doppler-shifted alpha
    depends on each particle's instantaneous velocity, not just its fixed body-frame
    orientation, which breaks the rotation-covariance the cache relies on. This override is
    enforced HERE (not just by whoever built/passed matrix_cache) so it can never be bypassed.
    """
    r_lab = quat_rotate(q, particles["pos_body"]) + r_com
    n_e_lab = quat_rotate(q, particles["n_e"])
    n_m_lab = quat_rotate(q, particles["n_m"])
    f_hat_lab = quat_rotate(q, particles["f_hat"])

    E_inc, B_inc, grad_E_inc, grad_B_inc = gaussian_beam_fields(r_lab, t, config, beam_center)

    omega_nominal = config.omega
    if config.enable_doppler_shifted_polarizability:
        omega_lab = quat_rotate(q, omega_body)
        r_rel_lab = r_lab - r_com
        v_particle = v_com + np.cross(omega_lab, r_rel_lab)
        omega_used = doppler_shifted_omega(omega_nominal, v_particle, BEAM_K_HAT)
        effective_cache = None
    else:
        omega_used = omega_nominal
        effective_cache = matrix_cache

    k_used = omega_used / C0
    alpha_blocks = get_dynamic_alpha_blocks(config, n_e_lab, n_m_lab, f_hat_lab, omega_used, k_used)

    if config.enable_relativistic_boost:
        E_inc_p, B_inc_p = lorentz_boost_fields(E_inc, B_inc, v_com)
        grad_E_inc_p, grad_B_inc_p = lorentz_boost_gradients(grad_E_inc, grad_B_inc, v_com)
    else:
        E_inc_p, B_inc_p, grad_E_inc_p, grad_B_inc_p = E_inc, B_inc, grad_E_inc, grad_B_inc

    p, m = solve_cda(r_lab, E_inc_p, B_inc_p, alpha_blocks, config,
                      matrix_cache=effective_cache, q=q)
    E_total_p, B_total_p, grad_E_total_p, grad_B_total_p = total_fields(
        r_lab, p, m, E_inc_p, B_inc_p, grad_E_inc_p, grad_B_inc_p, config,
        matrix_cache=effective_cache, q=q, alpha_blocks=alpha_blocks)
    F_particle_p = compute_forces(
        p, m, config.omega, E_total_p, B_total_p, grad_E_total_p, grad_B_total_p, config)

    if config.enable_relativistic_boost:
        F_particle = lorentz_unboost_force(F_particle_p, v_com)
    else:
        F_particle = F_particle_p

    F_total, tau_lab = total_force_and_torque(F_particle, r_lab, r_com)
    if config.include_dipole_torque:
        # Each dipole's own torque, in the frame the dipoles were solved in. Torque is not
        # transformed by the (here identity, v << c) boost: it is applied only without it.
        if config.enable_relativistic_boost:
            raise NotImplementedError("include_dipole_torque with enable_relativistic_boost")
        tau_lab = tau_lab + dipole_torque(p, m, E_total_p, B_total_p, config.omega).sum(axis=0)
    return F_total, tau_lab, p, m, F_particle, r_lab


def state_derivative(t, state, config, particles, beam_center=(0.0, 0.0),
                      matrix_cache=None) -> np.ndarray:
    """Pure function: full state vector -> its time derivative (MODEL.md Section 8.3)."""
    r_com, v_com, q, omega_body = unpack(state)
    q = q / np.linalg.norm(q)

    F_total, tau_lab, _p, _m, _F_particle, _r_lab = _particle_pipeline(
        t, r_com, v_com, q, omega_body, config, particles, beam_center, matrix_cache)
    tau_body = quat_rotate_inverse(q, tau_lab)

    dv = F_total / config.mass
    dr = v_com
    dq = 0.5 * quat_multiply(q, np.append(omega_body, 0.0))
    domega = np.linalg.solve(
        config.moment_of_inertia,
        tau_body - np.cross(omega_body, config.moment_of_inertia @ omega_body),
    )

    if config.lock_translation:
        dv = np.zeros(3)
        dr = np.zeros(3)
    if config.lock_rotation:
        dq = np.zeros(4)
        domega = np.zeros(3)

    return pack(dr, dv, dq, domega)


def rk4_step(t: float, state: np.ndarray, dt: float, config, particles, beam_center=(0.0, 0.0),
             matrix_cache=None) -> np.ndarray:
    """One RK4 step, followed by quaternion renormalization and the lock_spin_axis projection
    (both applied post-step, per MODEL.md Section 8.2/10.1)."""
    k1 = state_derivative(t, state, config, particles, beam_center, matrix_cache)
    k2 = state_derivative(t + dt / 2, state + dt / 2 * k1, config, particles, beam_center, matrix_cache)
    k3 = state_derivative(t + dt / 2, state + dt / 2 * k2, config, particles, beam_center, matrix_cache)
    k4 = state_derivative(t + dt, state + dt * k3, config, particles, beam_center, matrix_cache)
    new_state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    r_com, v_com, q, omega_body = unpack(new_state)
    q = q / np.linalg.norm(q)
    if config.lock_spin_axis:
        omega_body = np.array([0.0, 0.0, omega_body[2]])
    return pack(r_com, v_com, q, omega_body)


def euler_step(t: float, state: np.ndarray, dt: float, config, particles, beam_center=(0.0, 0.0),
               matrix_cache=None) -> np.ndarray:
    deriv = state_derivative(t, state, config, particles, beam_center, matrix_cache)
    new_state = state + dt * deriv
    r_com, v_com, q, omega_body = unpack(new_state)
    q = q / np.linalg.norm(q)
    if config.lock_spin_axis:
        omega_body = np.array([0.0, 0.0, omega_body[2]])
    return pack(r_com, v_com, q, omega_body)


def leapfrog_step(t: float, state: np.ndarray, dt: float, config, particles, beam_center=(0.0, 0.0),
                   matrix_cache=None) -> np.ndarray:
    """Kick-drift-kick leapfrog: two force/torque evaluations per step instead of RK4's four --
    the main reason to pick it is speed when the CDA solve (enable_particle_coupling=True) is
    the dominant cost. lock_translation/lock_rotation/lock_spin_axis are honored explicitly
    here (not inferred from state_derivative's zeroed derivatives), since the quaternion drift
    below is computed directly from omega_half rather than from state_derivative's dq."""
    r_com, v_com, q, omega_body = unpack(state)
    q = q / np.linalg.norm(q)

    _, dv1, _, domega1 = unpack(state_derivative(t, state, config, particles, beam_center, matrix_cache))
    v_half = v_com if config.lock_translation else v_com + 0.5 * dt * dv1
    omega_half = omega_body if config.lock_rotation else omega_body + 0.5 * dt * domega1

    r_new = r_com if config.lock_translation else r_com + dt * v_half
    if config.lock_rotation:
        q_new = q
    else:
        dq = 0.5 * quat_multiply(q, np.append(omega_half, 0.0))
        q_new = q + dt * dq
        q_new = q_new / np.linalg.norm(q_new)

    mid_state = pack(r_new, v_half, q_new, omega_half)
    _, dv2, _, domega2 = unpack(
        state_derivative(t + dt, mid_state, config, particles, beam_center, matrix_cache))
    v_new = v_half if config.lock_translation else v_half + 0.5 * dt * dv2
    omega_new = omega_half if config.lock_rotation else omega_half + 0.5 * dt * domega2

    if config.lock_spin_axis:
        omega_new = np.array([0.0, 0.0, omega_new[2]])
    return pack(r_new, v_new, q_new, omega_new)


def integrator_step(t, state, dt, config, particles, beam_center=(0.0, 0.0), matrix_cache=None):
    if config.integrator == "rk4":
        return rk4_step(t, state, dt, config, particles, beam_center, matrix_cache)
    elif config.integrator == "euler":
        return euler_step(t, state, dt, config, particles, beam_center, matrix_cache)
    elif config.integrator == "leapfrog":
        return leapfrog_step(t, state, dt, config, particles, beam_center, matrix_cache)
    else:
        raise ValueError(f"Unknown integrator: {config.integrator!r}")


def compute_diagnostics(t, state, config, particles, beam_center=(0.0, 0.0), matrix_cache=None) -> dict:
    """Re-runs the physics pipeline once at the given state to extract per-particle
    quantities for storage (Section 11) -- not part of the RK4 hot loop."""
    r_com, v_com, q, omega_body = unpack(state)
    q = q / np.linalg.norm(q)
    F_total, tau_lab, p, m, F_particle, r_lab = _particle_pipeline(
        t, r_com, v_com, q, omega_body, config, particles, beam_center, matrix_cache)
    return {
        "F_total": F_total,
        "tau_total": tau_lab,
        "p": p,
        "m": m,
        "F_particle": F_particle,
        "r_particle_lab": r_lab,
    }


def _rotate6_batched(q: np.ndarray, x6: np.ndarray) -> np.ndarray:
    """Like cda_solver._rotate6, but broadcasts over any leading batch shape (...,6) -- e.g.
    (M,N,6), not just (N,6) -- since quat_rotate's `v @ R.T` already broadcasts over any leading
    shape as long as the last axis is 3."""
    out = np.empty_like(x6)
    out[..., 0:3] = quat_rotate(q, x6[..., 0:3])
    out[..., 3:6] = quat_rotate(q, x6[..., 3:6])
    return out


def _rotate6_inverse_batched(q: np.ndarray, x6: np.ndarray) -> np.ndarray:
    out = np.empty_like(x6)
    out[..., 0:3] = quat_rotate_inverse(q, x6[..., 0:3])
    out[..., 3:6] = quat_rotate_inverse(q, x6[..., 3:6])
    return out


def compute_diagnostics_batched_fixed_orientation(t, r_com_batch: np.ndarray, q: np.ndarray,
                                                    omega_body: np.ndarray, config, particles,
                                                    beam_center, matrix_cache) -> dict:
    """Vectorized sibling of compute_diagnostics() for evaluating MANY candidate sail COM
    positions (r_com_batch, shape (M,3)) all at the SAME fixed orientation q and v_com=0 --
    the use case of diagnostics_runner.run_force_field and (within one row of its grid)
    run_stability_streamline. Since q is fixed across the whole batch here, alpha6 and the CDA
    matrix cache (MODEL.md Section 6.5) are not just reusable across TIME (the cache's original
    purpose) but reusable across every r_com in this batch too, and the per-point CDA solve +
    scattered-field sum collapse into exactly TWO (6N,6N) @ (6N,M) matrix products -- one BLAS
    GEMM call each, handling all M points at once -- instead of M separate (6N,6N) @ (6N,)
    matrix-vector products. This removes the Python-level per-point loop rather than merely
    distributing it over threads or processes: GEMM has much better arithmetic intensity than
    many GEMVs, and BLAS parallelizes it internally without any IPC/pickling/process-spawn
    overhead at all.

    Preconditions (both enforced by the scenario this is built for, not fully general like
    compute_diagnostics): v_com=0 for every point (so the Section 6.6 Lorentz boost is exactly
    the identity, skipped rather than paid for as a no-op) and a single fixed q, omega_body
    shared by the whole batch (so alpha6/the matrix cache need computing only once). Requires
    matrix_cache (raises if None) -- the caller decides whether to build one, matching
    enable_doppler_shifted_polarizability's override elsewhere: even though Doppler shifting IS
    well-defined here (every grid point's particles share the same v_particle = omega_body x
    r_rel_lab, since v_com=0 and r_rel_lab is identical across the batch), building a matrix
    cache under Doppler shifting is still wrong in general (MODEL.md Section 6.5) and this
    function does not attempt to special-case it -- callers should fall back to the ordinary
    per-point compute_diagnostics loop instead when enable_doppler_shifted_polarizability is on.

    config.enable_particle_coupling=False is honored the same way solve_cda/total_fields
    (cda_solver.py) honor it: N independent single-particle solves (d_i = alpha_i . inc_i, no
    linear solve at all) and NO scattered-field contribution to E_total/B_total whatsoever, so
    this function and the unbatched compute_diagnostics() agree at an identical (r_com, q)
    with the flag on or off.

    Returns the same keys as compute_diagnostics(), each with a leading M axis: F_total (M,3),
    tau_total (M,3), p (M,N,3), m (M,N,3), F_particle (M,N,3), r_particle_lab (M,N,3).
    """
    if matrix_cache is None:
        raise ValueError("compute_diagnostics_batched_fixed_orientation requires a matrix_cache "
                          "(build one with cda_solver.build_cda_matrix_cache)")

    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    r_com_batch = np.asarray(r_com_batch, dtype=float)
    m_points = r_com_batch.shape[0]
    pos_body = particles["pos_body"]
    n_particles = pos_body.shape[0]

    pos_lab_rotated = quat_rotate(q, pos_body)  # (N,3), same for every grid point
    r_lab = pos_lab_rotated[None, :, :] + r_com_batch[:, None, :]  # (M,N,3)

    n_e_lab = quat_rotate(q, particles["n_e"])
    n_m_lab = quat_rotate(q, particles["n_m"])
    f_hat_lab = quat_rotate(q, particles["f_hat"])

    omega_nominal = config.omega
    if config.enable_doppler_shifted_polarizability:
        omega_lab = quat_rotate(q, omega_body)
        v_particle = np.cross(omega_lab, pos_lab_rotated)  # (N,3); v_com=0 precondition
        omega_used = doppler_shifted_omega(omega_nominal, v_particle, BEAM_K_HAT)
    else:
        omega_used = omega_nominal
    k_used = omega_used / C0
    alpha_blocks = get_dynamic_alpha_blocks(config, n_e_lab, n_m_lab, f_hat_lab, omega_used, k_used)

    r_lab_flat = r_lab.reshape(m_points * n_particles, 3)
    E_inc_flat, B_inc_flat, grad_E_inc_flat, grad_B_inc_flat = gaussian_beam_fields(
        r_lab_flat, t, config, beam_center)
    E_inc = E_inc_flat.reshape(m_points, n_particles, 3)
    B_inc = B_inc_flat.reshape(m_points, n_particles, 3)
    grad_E_inc = grad_E_inc_flat.reshape(m_points, n_particles, 3, 3)
    grad_B_inc = grad_B_inc_flat.reshape(m_points, n_particles, 3, 3)
    # v_com=0 (precondition) => the Section 6.6 Lorentz boost is exactly the identity (gamma=1)
    # regardless of enable_relativistic_boost -- skip the no-op transform.

    alpha6 = np.zeros((n_particles, 6, 6), dtype=complex)
    alpha6[:, 0:3, 0:3] = alpha_blocks["alpha_ee"]
    alpha6[:, 0:3, 3:6] = alpha_blocks["alpha_em"]
    alpha6[:, 3:6, 0:3] = alpha_blocks["alpha_me"]
    alpha6[:, 3:6, 3:6] = alpha_blocks["alpha_mm"]

    inc6 = np.concatenate([E_inc, B_inc], axis=-1)  # (M,N,6)

    if not config.enable_particle_coupling:
        # MODEL.md Section 10.1 item 1, matching solve_cda's/total_fields' own bypass exactly:
        # off-diagonal blocks of M forced to zero -- N independent single-particle solves, no
        # linear solve needed, and no scattered-field contribution to the total field at all.
        d = np.einsum("nij,mnj->mni", alpha6, inc6)
        p = d[..., 0:3]
        m = d[..., 3:6]
        E_total = E_inc
        B_total = B_inc
    else:
        b = np.einsum("nij,mnj->mni", alpha6, inc6)  # (M,N,6)
        b_body = _rotate6_inverse_batched(q, b)

        # (6N,M): column m is grid point m's flattened (particle-major, then component) 6N
        # vector, matching build_cda_matrix_cache's M_body row/col convention exactly.
        b_body_matrix = b_body.reshape(m_points, 6 * n_particles).T
        w_matrix = matrix_cache.solve(b_body_matrix)  # one back-substitution per column
        w = w_matrix.T.reshape(m_points, n_particles, 6)
        d = _rotate6_batched(q, w)
        p = d[..., 0:3]
        m = d[..., 3:6]

        d_body = _rotate6_inverse_batched(q, d)
        d_body_matrix = d_body.reshape(m_points, 6 * n_particles).T  # (6N,M)
        # g6_body[i,j,k,l] maps particle j's component l to particle i's component k --
        # transpose to (i,k,j,l) before flattening so reshape's row/col land on
        # (particle*6+component), the same convention as M_body, turning the (N,N,6,6)
        # contraction into one (6N,6N) @ (6N,M) GEMM.
        scat6_body_matrix = matrix_cache.g6_flat @ d_body_matrix  # ONE GEMM for the whole batch
        scat6_body = scat6_body_matrix.T.reshape(m_points, n_particles, 6)
        scat6 = _rotate6_batched(q, scat6_body)

        E_total = E_inc + scat6[..., 0:3]
        B_total = B_inc + scat6[..., 3:6]

    # The total-field gradient is the incident-field gradient only here (MODEL.md Section 7.3,
    # the default of the unbatched path). include_scattered_field_gradient and
    # include_dipole_torque are not implemented on this batched path: refuse rather than
    # silently leave them out.
    if config.include_scattered_field_gradient or config.include_dipole_torque:
        raise NotImplementedError("compute_diagnostics_batched_fixed_orientation does not "
                                  "implement include_scattered_field_gradient / include_dipole_torque; "
                                  "use compute_diagnostics per point")
    grad_E_total = grad_E_inc
    grad_B_total = grad_B_inc

    F_particle = compute_forces(
        p.reshape(m_points * n_particles, 3), m.reshape(m_points * n_particles, 3), config.omega,
        E_total.reshape(m_points * n_particles, 3), B_total.reshape(m_points * n_particles, 3),
        grad_E_total.reshape(m_points * n_particles, 3, 3), grad_B_total.reshape(m_points * n_particles, 3, 3),
        config,
    ).reshape(m_points, n_particles, 3)
    # v_com=0 (precondition) => lorentz_unboost_force is the identity regardless of
    # enable_relativistic_boost.

    F_total = np.sum(F_particle, axis=1)
    r_rel = r_lab - r_com_batch[:, None, :]
    tau_total = np.sum(np.cross(r_rel, F_particle), axis=1)

    return {
        "F_total": F_total,
        "tau_total": tau_total,
        "p": p,
        "m": m,
        "F_particle": F_particle,
        "r_particle_lab": r_lab,
    }
