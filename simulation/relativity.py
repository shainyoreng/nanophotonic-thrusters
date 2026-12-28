"""Lorentz boost into / out of the sail's instantaneous rest frame (MODEL.md Section 6.6).

All field/force arrays here are shape (N, 3) (SOA convention, N particles), matching the rest
of the codebase. `v_com` is a single (3,) vector shared by every particle at a given timestep.
"""
from __future__ import annotations

import numpy as np

from constants import C0


def _gamma_and_vhat(v_com: np.ndarray):
    speed = np.linalg.norm(v_com)
    if speed == 0.0:
        return 1.0, np.zeros(3)
    v_hat = v_com / speed
    beta = speed / C0
    gamma = 1.0 / np.sqrt(1.0 - beta ** 2)
    return gamma, v_hat


def lorentz_boost_fields(E: np.ndarray, B: np.ndarray, v_com: np.ndarray):
    """E, B: shape (N, 3). Returns (E_prime, B_prime), same shape, boosted into the frame
    comoving with v_com (MODEL.md Section 6.6, Step 1). Identity when v_com = 0.
    """
    gamma, v_hat = _gamma_and_vhat(v_com)
    if gamma == 1.0:
        return E, B

    v_cross_B = np.cross(v_com, B)
    v_cross_E = np.cross(v_com, E)
    E_along_vhat = (E @ v_hat)[:, None] * v_hat[None, :]
    B_along_vhat = (B @ v_hat)[:, None] * v_hat[None, :]

    E_prime = gamma * (E + v_cross_B) - (gamma - 1) * E_along_vhat
    B_prime = gamma * (B - v_cross_E / C0 ** 2) - (gamma - 1) * B_along_vhat
    return E_prime, B_prime


def lorentz_boost_gradients(grad_E: np.ndarray, grad_B: np.ndarray, v_com: np.ndarray):
    """grad_E, grad_B: shape (N, 3, 3), grad[p, i, j] = d(field_i)/d(x_j). Boosts each spatial
    direction j independently by applying the same field transform (valid since v_com is
    constant across the sail at a given timestep, so the boost commutes with the finite-
    difference gradient -- MODEL.md Section 6.6, Step 1).
    """
    n, _, three = grad_E.shape
    grad_E_prime = np.zeros_like(grad_E)
    grad_B_prime = np.zeros_like(grad_B)
    for j in range(three):
        e_prime, b_prime = lorentz_boost_fields(grad_E[:, :, j], grad_B[:, :, j], v_com)
        grad_E_prime[:, :, j] = e_prime
        grad_B_prime[:, :, j] = b_prime
    return grad_E_prime, grad_B_prime


def doppler_shifted_omega(omega: float, v_particle: np.ndarray, k_hat: np.ndarray) -> np.ndarray:
    """First-order Doppler-shifted drive frequency seen by each particle (MODEL.md Section
    10.1 item 8), used to evaluate the Lorentz-oscillator polarizability (Section 5.2) at the
    frequency each particle actually experiences.

    Unlike `lorentz_boost_fields`/`lorentz_unboost_force` above, which use only the sail's COM
    velocity v_com (Section 0 Rule 7, pitfall #12 -- rotation is not a Lorentz boost), this
    takes each particle's FULL lab-frame velocity, `v_particle` = v_com + spin contribution
    (omega_lab x r_rel_lab), since the material resonance genuinely responds to the particle's
    own instantaneous velocity, spin included. Do not pass plain v_com here expecting it to
    match the boost convention -- it is a deliberately different velocity.

    v_particle: (N,3) lab-frame particle velocities. k_hat: (3,) beam propagation direction.
    """
    v_along_k = v_particle @ k_hat
    return omega * (1.0 - v_along_k / C0)


def lorentz_unboost_force(F_prime: np.ndarray, v_com: np.ndarray) -> np.ndarray:
    """Inverse relativistic force transform, sail rest frame -> lab frame, for a particle
    instantaneously at rest (translationally) in the primed frame (MODEL.md Section 6.6,
    Step 3): parallel component unchanged, perpendicular component divided by gamma.
    F_prime: shape (N, 3). Identity when v_com = 0.
    """
    gamma, v_hat = _gamma_and_vhat(v_com)
    if gamma == 1.0:
        return F_prime

    F_parallel = (F_prime @ v_hat)[:, None] * v_hat[None, :]
    F_perp = F_prime - F_parallel
    return F_parallel + F_perp / gamma
