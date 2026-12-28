"""SOA particle initialization: positions and orientations (MODEL.md Sections 3, 5.5, 9)."""
from __future__ import annotations

import numpy as np


def particle_grid_body_positions(config) -> np.ndarray:
    """Square lattice of points with spacing particle_spacing inside the sail_radius disk.

    Returns body-frame positions, shape (N, 3), z=0 (flat disk lies in the body xy-plane).
    """
    spacing = config.particle_spacing
    radius = config.sail_radius
    n_half = int(np.ceil(radius / spacing)) + 1
    idx = np.arange(-n_half, n_half + 1)
    xs, ys = np.meshgrid(idx * spacing, idx * spacing, indexing="ij")
    xs = xs.ravel()
    ys = ys.ravel()
    r2 = xs ** 2 + ys ** 2
    # Exclude the exact disk center: the orientation scheme (Section 5.5) is defined via
    # phi = atan2(y, x), which is degenerate at the origin -- a particle placed exactly there
    # would get an arbitrary (not physically meaningful) n_e/n_m orientation, introducing a
    # stray, uncancelled contribution to F_total/tau_total instead of participating in the
    # designed azimuthally-symmetric restoring mechanism.
    mask = (r2 <= radius ** 2) & (r2 > (1e-6 * spacing) ** 2)
    xs, ys = xs[mask], ys[mask]
    pos = np.stack([xs, ys, np.zeros_like(xs)], axis=1)
    return pos


def _orientation_vectors(phi: np.ndarray, theta: float):
    """f_hat, n_e, n_m per particle (MODEL.md Section 5.5).

    f_hat = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta)): the particle axis, tilted
    by theta from the sail normal in the radial plane (theta < 0 tilts it toward the sail
    centre). n_e and n_m are two orthogonal unit vectors perpendicular to it, built from
    tilt_basis (the polar unit vector) and azimuth_basis (the azimuthal unit vector) with the
    clock angles beta_e, beta_m set below. Only the "srr_tensor" model uses n_e and n_m
    individually; the uniaxial models use the axis alone (init_particles recomputes it as
    n_e x n_m).
    """
    cphi, sphi = np.cos(phi), np.sin(phi)
    ctheta, stheta = np.cos(theta), np.sin(theta)

    x_hat = np.array([1.0, 0.0, 0.0])
    y_hat = np.array([0.0, 1.0, 0.0])
    z_hat = np.array([0.0, 0.0, 1.0])

    f_hat = (stheta * cphi)[:, None] * x_hat + (stheta * sphi)[:, None] * y_hat + ctheta * z_hat

    tilt_basis = (ctheta * cphi)[:, None] * x_hat + (ctheta * sphi)[:, None] * y_hat - stheta * z_hat
    azimuth_basis = (-sphi)[:, None] * x_hat + (cphi)[:, None] * y_hat

    
    # Clock angles of the (n_e, n_m) pair: the sail is divided into twelve azimuthal sectors
    # (sign of sin(6 phi)) of alternating particle type. Type 1: n_e = -tilt_basis,
    # n_m = azimuth_basis; type 0: n_e = azimuth_basis, n_m = -tilt_basis. The axis
    # n_e x n_m is -f_hat for type 1 and +f_hat for type 0; a uniaxial polarizability depends
    # on the axis only through f f^T, so this sign is immaterial for the uniaxial models.
    type_of_particle = np.where(np.sin(6*phi+0.001) > 0, 1, 0)
    beta_e = 0*phi - (type_of_particle * np.pi / 2)
    beta_m = 0*phi  - (1-type_of_particle) * np.pi / 2
    n_e = tilt_basis * np.sin(beta_e)[:, None] + azimuth_basis * np.cos(beta_e)[:, None]
    n_m = tilt_basis * np.sin(beta_m)[:, None] + azimuth_basis * np.cos(beta_m)[:, None]

    n_e = n_e / np.linalg.norm(n_e, axis=1, keepdims=True)
    n_m = n_m / np.linalg.norm(n_m, axis=1, keepdims=True)
    return f_hat, n_e, n_m


def _apply_orientation_jitter(n_e, n_m, std_rad, rng):
    if std_rad <= 0:
        return n_e, n_m
    n = n_e.shape[0]
    # Small-angle random rotation of the (n_e, n_m) pair about their common f_hat axis,
    # independently per particle -- simulates fabrication misalignment (Section 10.1 item 12).
    angles = rng.normal(0.0, std_rad, size=n)
    f_hat = np.cross(n_e, n_m)
    f_hat = f_hat / np.linalg.norm(f_hat, axis=1, keepdims=True)
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    n_e_j = n_e * c + np.cross(f_hat, n_e) * s
    n_m_j = n_m * c + np.cross(f_hat, n_m) * s
    return n_e_j, n_m_j


def init_particles(config) -> dict:
    """Build the SOA particle state dict for a given config.

    Returns a dict with keys: pos_body (N,3), n_e (N,3), n_m (N,3), f_hat (N,3),
    alpha_ee, alpha_mm, alpha_em, alpha_me (each shape (N,), complex).
    """
    rng = np.random.default_rng(config.random_seed)

    pos_body = particle_grid_body_positions(config)
    if config.position_jitter_std > 0:
        jitter = rng.normal(0.0, config.position_jitter_std, size=(pos_body.shape[0], 2))
        pos_body = pos_body.copy()
        pos_body[:, 0:2] += jitter

    phi = np.arctan2(pos_body[:, 1], pos_body[:, 0])
    f_hat, n_e, n_m = _orientation_vectors(phi, config.theta)
    n_e, n_m = _apply_orientation_jitter(n_e, n_m, config.orientation_jitter_std, rng)
    f_hat = np.cross(n_e, n_m)
    f_hat = f_hat / np.linalg.norm(f_hat, axis=1, keepdims=True)

    n = pos_body.shape[0]
    alpha_ee = np.full(n, config.default_alpha_ee, dtype=complex)
    alpha_mm = np.full(n, config.default_alpha_mm, dtype=complex)
    if config.enable_magnetoelectric_coupling:
        alpha_em = np.full(n, config.default_alpha_em, dtype=complex)
        alpha_me = np.full(n, config.default_alpha_me, dtype=complex)
    else:
        alpha_em = np.zeros(n, dtype=complex)
        alpha_me = np.zeros(n, dtype=complex)

    return {
        "pos_body": pos_body,
        "n_e": n_e,
        "n_m": n_m,
        "f_hat": f_hat,
        "alpha_ee": alpha_ee,
        "alpha_mm": alpha_mm,
        "alpha_em": alpha_em,
        "alpha_me": alpha_me,
    }
