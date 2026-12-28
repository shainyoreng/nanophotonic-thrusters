"""Gaussian beam field evaluation: E, B, and gradients (MODEL.md Section 4)."""
from __future__ import annotations

import numpy as np

from constants import C0, EPS0


def beam_waist_at(z, config):
    """w(z), the 1/e^2 intensity radius at axial position z (MODEL.md Section 4).

    For config.beam_model == "collimated_gaussian", the envelope width is fixed at beam_waist
    for all z (no divergence) -- so this returns the constant beam_waist regardless of z in
    that case, matching what _raw_fields actually evaluates.
    """
    if config.beam_model == "collimated_gaussian":
        return config.beam_waist + 0.0 * np.asarray(z, dtype=float)
    z_R = np.pi * config.beam_waist ** 2 / config.wavelength
    return config.beam_waist * np.sqrt(1.0 + (z / z_R) ** 2)


def _single_beam_fields(pos: np.ndarray, t: float, config, beam_center) -> tuple[np.ndarray, np.ndarray]:
    """E, B (each shape (N,3) complex) for a single beam traveling in +z, at lab-frame
    positions `pos`, time `t`. No gradient here -- this is the function that gets finite-
    differenced for grad_E/grad_B (via _raw_fields).

    config.beam_model selects between two incident-field models:
    - "paraxial_gaussian" (default): the full paraxial Gaussian beam (MODEL.md Section 4) --
      w(z) diverges away from focus, with Gouy phase and wavefront-curvature terms.
    - "collimated_gaussian": a simple plane wave (phase = k*z only, no Gouy phase, no
      wavefront curvature) with a Gaussian transverse envelope fixed at the nominal beam_waist
      (no z dependence at all -- collimated, non-diverging). Same transverse profile as
      "paraxial_gaussian" at the focus; the difference is purely in how it evolves with z.
      Useful as a simpler baseline when the full paraxial model's z-dependence isn't what's
      being tested.
    """
    x = pos[:, 0] - beam_center[0]
    y = pos[:, 1] - beam_center[1]
    z = pos[:, 2]

    w0 = config.beam_waist
    k = config.omega / C0
    r2 = x ** 2 + y ** 2

    if config.beam_model == "collimated_gaussian":
        e0 = np.sqrt(4.0 * config.beam_power / (np.pi * w0 ** 2 * EPS0 * C0))
        amplitude = e0 * np.exp(-r2 / w0 ** 2)
        phase = k * z
    elif config.beam_model == "paraxial_gaussian":
        wavelength = config.wavelength
        z_R = np.pi * w0 ** 2 / wavelength

        w_z = w0 * np.sqrt(1.0 + (z / z_R) ** 2)
        psi_z = np.arctan2(z, z_R)
        inv_R = np.where(z == 0, 0.0, z / (z ** 2 + z_R ** 2))  # 1/R(z), avoids div-by-zero at focus

        # On-axis amplitude at the FOCUS, from I0 = 2P/(pi w0^2) = eps0 c e0^2 / 2; the (w0/w_z)
        # factor below then carries the whole z dependence, so the beam carries the same power
        # P through every plane z = const.
        e0 = np.sqrt(4.0 * config.beam_power / (np.pi * w0 ** 2 * EPS0 * C0))
        amplitude = e0 * (w0 / w_z) * np.exp(-r2 / w_z ** 2)
        phase = k * z - psi_z + 0.5 * k * r2 * inv_R
    else:
        raise ValueError(f"Unknown beam_model: {config.beam_model!r}")

    e_amp = amplitude * np.exp(1j * phase)
    zeros = np.zeros_like(e_amp)

    # Linear polarization at config.field_angle in the xy-plane (0 = x_hat, pi/2 = y_hat):
    #     E_hat = cos(a) x_hat + sin(a) y_hat
    #     B_hat = k_hat x E_hat = z_hat x E_hat = -sin(a) x_hat + cos(a) y_hat
    # The Gaussian envelope above depends only on r^2 = x^2 + y^2, so rotating the polarization
    # leaves the beam's intensity profile untouched -- only the field DIRECTIONS turn. At the
    # default a = 0 this reduces exactly to E along x, B along y.
    ca, sa = np.cos(config.field_angle), np.sin(config.field_angle)
    # config.polarization: "linear" keeps E_hat = e1 = (ca, sa, 0);
    # "circular_left"/"circular_right" use E_hat = (e1 + i s e2) / sqrt(2), e2 = z_hat x e1 =
    # (-sa, ca, 0), s = +1 / -1. |E_hat| = 1 either way (same intensity), and the plane-wave
    # relation B = z_hat x E / c holds componentwise for a complex E_hat just as for a real one:
    # z_hat x (ex, ey, 0) = (-ey, ex, 0).
    pol = getattr(config, "polarization", "linear")
    if pol in ("linear", "unpolarized"):       # "unpolarized": integrator averages two linear solves;
                                               # a direct field evaluation is the field_angle one
        ex, ey = ca, sa
    else:
        s = 1.0 if pol == "circular_left" else -1.0
        ex, ey = (ca - 1j * s * sa) / np.sqrt(2.0), (sa + 1j * s * ca) / np.sqrt(2.0)
    E = np.stack([ex * e_amp, ey * e_amp, zeros], axis=1)
    B = np.stack([-ey * e_amp / C0, ex * e_amp / C0, zeros], axis=1)
    return E, B


def _raw_fields(pos: np.ndarray, t: float, config, beam_center) -> tuple[np.ndarray, np.ndarray]:
    """E, B (each shape (N,3) complex) at lab-frame positions `pos`, time `t` -- the single
    beam of _single_beam_fields, or, when config.enable_standing_wave, that beam superposed
    with an identical beam counter-propagating in -z (MODEL.md Section 4.1)."""
    if not config.enable_standing_wave:
        return _single_beam_fields(pos, t, config, beam_center)

    # The counter-propagating beam is beam_model's own solution mirrored in z: a paraxial
    # Gaussian beam solution transforms into another valid one under z -> -z (this flips the
    # sign of k*z in the phase, correctly turning "+z-propagating" into "-z-propagating", while
    # leaving the amplitude envelope w(z)/Gouy phase/curvature terms consistent, since those are
    # themselves even/odd functions of z that combine correctly under the same substitution).
    # Evaluating _single_beam_fields at -z therefore
    # gives exactly this mirrored beam's field, EXCEPT for B: that call reuses beam_model's own
    # B_y = +E_x/C0 relation, which assumes propagation in +z -- for a wave now going in -z the
    # sign must flip (B = k_hat x E / c, and k_hat has flipped), so B is negated once more below.
    pos_mirror = np.array(pos, dtype=float, copy=True)
    pos_mirror[:, 2] = -pos_mirror[:, 2]
    E_fwd, B_fwd = _single_beam_fields(pos, t, config, beam_center)
    E_bwd_raw, B_bwd_raw = _single_beam_fields(pos_mirror, t, config, beam_center)

    phase_factor = np.exp(1j * config.standing_wave_phase)
    E_bwd = E_bwd_raw * phase_factor
    B_bwd = -B_bwd_raw * phase_factor
    return E_fwd + E_bwd, B_fwd + B_bwd


def gaussian_beam_fields(pos: np.ndarray, t: float, config, beam_center=(0.0, 0.0)):
    """Returns E, B, grad_E, grad_B at each of N lab-frame positions.

    E, B: shape (N, 3) complex.
    grad_E, grad_B: shape (N, 3, 3) complex, grad[p, i, j] = d(field_i)/d(x_j) at particle p,
    via central differences with step = config.field_gradient_step.
    """
    E, B = _raw_fields(pos, t, config, beam_center)

    h = config.field_gradient_step
    n = pos.shape[0]
    grad_E = np.zeros((n, 3, 3), dtype=complex)
    grad_B = np.zeros((n, 3, 3), dtype=complex)
    for j in range(3):
        step = np.zeros(3)
        step[j] = h
        E_plus, B_plus = _raw_fields(pos + step, t, config, beam_center)
        E_minus, B_minus = _raw_fields(pos - step, t, config, beam_center)
        grad_E[:, :, j] = (E_plus - E_minus) / (2 * h)
        grad_B[:, :, j] = (B_plus - B_minus) / (2 * h)

    return E, B, grad_E, grad_B
