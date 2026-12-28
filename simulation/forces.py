"""Per-particle force/torque computation (MODEL.md Section 7)."""
from __future__ import annotations

import numpy as np

from constants import C0, MU0


def radiation_force(p: np.ndarray, m: np.ndarray, omega: float) -> np.ndarray:
    """F_rad per particle, shape (N,3) (MODEL.md Section 7.1). Already time-averaged."""
    prefactor = -(MU0 * omega ** 4) / (12 * np.pi * C0 ** 3)
    return prefactor * np.real(np.cross(p, np.conj(m)))


def gradient_force(p: np.ndarray, m: np.ndarray, omega: float,
                    E_total: np.ndarray, B_total: np.ndarray,
                    grad_E_total: np.ndarray, grad_B_total: np.ndarray) -> np.ndarray:
    """F_ext per particle, shape (N,3) (MODEL.md Section 7.2). Time-averaged, complex amplitudes.

    grad_E_total, grad_B_total: shape (N,3,3), grad[p,i,j] = d(field_i)/d(x_j).
    (p . grad) E* means result_i = sum_j p_j * dE*_i/dx_j = (grad_E.conj() @ p)_i per particle.
    """
    p_dot = -1j * omega * p
    m_dot = -1j * omega * m

    pDgradE = np.einsum("nij,nj->ni", grad_E_total.conj(), p)
    mDgradB = np.einsum("nij,nj->ni", grad_B_total.conj(), m)

    return 0.5 * np.real(
        pDgradE
        + mDgradB
        + np.cross(p_dot, np.conj(B_total))
        - (1.0 / C0 ** 2) * np.cross(m_dot, np.conj(E_total))
    )


def compute_forces(p: np.ndarray, m: np.ndarray, omega: float,
                    E_total: np.ndarray, B_total: np.ndarray,
                    grad_E_total: np.ndarray, grad_B_total: np.ndarray, config) -> np.ndarray:
    """Total per-particle force, shape (N,3), combining F_ext and (scaled) F_rad.

    Section 0 Rule 4: F_rad is NOT double radiation reaction -- it is a separate, physical
    recoil force, distinct from the (2/3)ik^3 term already absorbed into alpha_dynamic.
    """
    F_rad = config.recoil_gamma * radiation_force(p, m, omega)
    F_ext = gradient_force(p, m, omega, E_total, B_total, grad_E_total, grad_B_total)
    return F_rad + F_ext


def total_force_and_torque(F_particle: np.ndarray, r_particle_lab: np.ndarray, r_com: np.ndarray):
    """MODEL.md Section 7.4."""
    F_total = np.sum(F_particle, axis=0)
    r_rel = r_particle_lab - r_com
    tau_total = np.sum(np.cross(r_rel, F_particle), axis=0)
    return F_total, tau_total


def dipole_torque(p: np.ndarray, m: np.ndarray, E_loc: np.ndarray, B_loc: np.ndarray,
                  omega: float) -> np.ndarray:
    """Each dipole's own time-averaged torque, shape (N,3) [N m] (config.include_dipole_torque):

        1/2 Re(p x E_loc*) + 1/2 Re(m x B_loc*)
        + (k^3 / (12 pi eps0)) Im(p x p*) + (mu0 k^3 / (12 pi)) Im(m x m*),

    E_loc, B_loc the local field (beam plus the other dipoles, own field excluded). The last two
    terms are 1/2 Re(p x E_self*) and 1/2 Re(m x B_self*) with the radiation-reaction self
    fields E_self = i k^3 p / (6 pi eps0) and B_self = i mu0 k^3 m / (6 pi): the angular momentum
    the dipole's own radiation carries away (zero for a linearly polarized dipole)."""
    k = omega / C0
    eps0 = 1.0 / (MU0 * C0 ** 2)
    return (0.5 * np.real(np.cross(p, np.conj(E_loc)) + np.cross(m, np.conj(B_loc)))
            + k ** 3 / (12 * np.pi * eps0) * np.imag(np.cross(p, np.conj(p)))
            + MU0 * k ** 3 / (12 * np.pi) * np.imag(np.cross(m, np.conj(m))))
