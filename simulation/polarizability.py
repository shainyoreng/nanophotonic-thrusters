"""Polarizability models (MODEL.md Section 5): the uniaxial constant model used for the
thruster of the paper, a Si Huygens-disk Lorentz model, the split-ring-resonator (SRR) model
with its Sersic->SI conversion and radiative-reaction correction, and a scalar model.

Reference for the SRR model and the unit conversion: Sersic, Tuambilangana, Kampfrath &
Koenderink, Phys. Rev. B 83, 245102 (2011), arXiv:1012.3671.
"""
from __future__ import annotations

import warnings

import numpy as np

from constants import C0, EPS0, MU0

_CORRECTION_DOMINANCE_RATIO = 1e6  # warn once the (2/3)ik^3 term this many times outweighs 1/alpha
_warned_correction_dominates = False


def _lorentz_prefactor(omega, omega_0: float, gamma: float, volume: float):
    """alpha(omega) = omega_0^2 * V / (omega_0^2 - omega^2 - i*omega*gamma), Sersic units [m^3].

    `omega` may be a scalar or an (N,) array (per-particle Doppler-shifted frequency).
    """
    return (omega_0 ** 2 * volume) / (omega_0 ** 2 - omega ** 2 - 1j * omega * gamma)


def srr_static_alpha_sersic(config, n_e: np.ndarray, n_m: np.ndarray, omega) -> np.ndarray:
    """Quasi-static 6x6 Sersic-unit polarizability tensor per particle, shape (N, 6, 6).

    MODEL.md Section 5.2, Eq. for alpha_static_Sersic, oriented along each particle's own
    n_e, n_m axes.
    """
    n = n_e.shape[0]
    alpha_w = _lorentz_prefactor(omega, config.srr_omega_0, config.srr_gamma, config.srr_volume)
    alpha_w = np.broadcast_to(np.asarray(alpha_w, dtype=complex), (n,))

    ee = np.einsum("ni,nj->nij", n_e, n_e).astype(complex)
    mm = np.einsum("ni,nj->nij", n_m, n_m).astype(complex)

    alpha6 = np.zeros((n, 6, 6), dtype=complex)
    alpha6[:, 0:3, 0:3] = config.srr_eta_e * ee
    alpha6[:, 3:6, 3:6] = config.srr_eta_h * mm
    if config.enable_magnetoelectric_coupling:
        # eta_C is the SRR model's own magnetoelectric cross-coupling strength (Section 5.2) --
        # gated by the same ablation flag the "scalar" model uses for its cross term, so the
        # flag has one consistent meaning regardless of which polarizability_model is active.
        em = 1j * np.einsum("ni,nj->nij", n_e, n_m)
        me = -1j * np.einsum("ni,nj->nij", n_m, n_e)
        alpha6[:, 0:3, 3:6] = config.srr_eta_c * em
        alpha6[:, 3:6, 0:3] = config.srr_eta_c * me
    alpha6 *= alpha_w[:, None, None]
    return alpha6


def sersic_to_si(alpha_sersic: np.ndarray) -> np.ndarray:
    """Convert a (N,6,6) Sersic-unit tensor to SI B-convention (MODEL.md Section 5.4).

    Derived from the source paper's own rationalized-unit convention.
    """
    a_ee = alpha_sersic[:, 0:3, 0:3]
    a_eh = alpha_sersic[:, 0:3, 3:6]
    a_he = alpha_sersic[:, 3:6, 0:3]
    a_hh = alpha_sersic[:, 3:6, 3:6]

    alpha6_si = np.zeros_like(alpha_sersic)
    alpha6_si[:, 0:3, 0:3] = a_ee * (4 * np.pi * EPS0)
    alpha6_si[:, 0:3, 3:6] = a_eh * (4 * np.pi * EPS0 * C0)
    alpha6_si[:, 3:6, 0:3] = a_he * (4 * np.pi / (MU0 * C0))
    alpha6_si[:, 3:6, 3:6] = a_hh * (4 * np.pi / MU0)
    return alpha6_si


def si_to_sersic_equivalent(alpha_si: np.ndarray) -> np.ndarray:
    """Exact inverse of sersic_to_si -- used internally by apply_radiation_reaction (see its
    docstring for why the correction must be applied in this unit system, not raw SI)."""
    a_ee = alpha_si[:, 0:3, 0:3]
    a_em = alpha_si[:, 0:3, 3:6]
    a_me = alpha_si[:, 3:6, 0:3]
    a_mm = alpha_si[:, 3:6, 3:6]

    alpha6_sersic = np.zeros_like(alpha_si)
    alpha6_sersic[:, 0:3, 0:3] = a_ee / (4 * np.pi * EPS0)
    alpha6_sersic[:, 0:3, 3:6] = a_em / (4 * np.pi * EPS0 * C0)
    alpha6_sersic[:, 3:6, 0:3] = a_me * (MU0 * C0) / (4 * np.pi)
    alpha6_sersic[:, 3:6, 3:6] = a_mm * MU0 / (4 * np.pi)
    return alpha6_sersic


def build_static_alpha6(config, n_e: np.ndarray, n_m: np.ndarray, omega) -> np.ndarray:
    """Static (pre-radiation-reaction) SI B-convention 6x6 polarizability, shape (N, 6, 6).

    Dispatches on config.polarizability_model ("scalar" | "srr_tensor").
    """
    n = n_e.shape[0]
    if config.polarizability_model == "scalar":
        alpha6 = np.zeros((n, 6, 6), dtype=complex)
        eye3 = np.eye(3, dtype=complex)
        alpha6[:, 0:3, 0:3] = config.default_alpha_ee * eye3
        alpha6[:, 3:6, 3:6] = config.default_alpha_mm * eye3
        if config.enable_magnetoelectric_coupling:
            alpha6[:, 0:3, 3:6] = config.default_alpha_em * eye3
            alpha6[:, 3:6, 0:3] = config.default_alpha_me * eye3
        return alpha6
    elif config.polarizability_model == "srr_tensor":
        alpha_sersic = srr_static_alpha_sersic(config, n_e, n_m, omega)
        return sersic_to_si(alpha_sersic)
    else:
        raise ValueError(f"Unknown polarizability_model: {config.polarizability_model!r}")


def _correct_eigenvalues(alpha_block: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Applies 1/alpha_dynamic = 1/alpha_static - (2/3)*i*k^3 eigenvalue-by-eigenvalue to one
    (N, d, d) block, leaving (numerically) zero eigenvalues at zero. `k` already broadcast to
    shape (N,).

    Warns (once) if the correction term overwhelms 1/alpha_static by more than
    _CORRECTION_DOMINANCE_RATIO for any active eigenvalue: this is a genuine "very large vs
    very small number" arithmetic hazard, not just a style concern -- when it happens,
    alpha_dynamic collapses to (approximately) -1/correction, a value fixed entirely by k and
    completely independent of the static polarizability's own parameters (eta_e/eta_h/gamma/
    volume for the SRR model, or default_alpha_ee/mm for the scalar model). With srr_gamma or
    srr_volume off by many orders of magnitude from their physical values, for example,
    changing eta_h -- even its sign -- produces bit-for-bit identical forces. This check turns
    that silent symptom into an immediate, explicit warning.
    """
    global _warned_correction_dominates
    n = alpha_block.shape[0]
    out = np.zeros_like(alpha_block)
    for i in range(n):
        eigvals, eigvecs = np.linalg.eig(alpha_block[i])
        correction = (2.0 / 3.0) * 1j * k[i] ** 3
        scale = np.max(np.abs(eigvals)) or 1.0
        active = np.abs(eigvals) > 1e-8 * scale

        if not _warned_correction_dominates and np.any(active):
            static_inv_mag = np.abs(1.0 / eigvals[active])
            if np.any(static_inv_mag * _CORRECTION_DOMINANCE_RATIO < abs(correction)):
                warnings.warn(
                    "Radiative-reaction correction (2/3)*i*k^3 outweighs 1/alpha_static by "
                    f"more than {_CORRECTION_DOMINANCE_RATIO:.0g}x for at least one active "
                    "polarizability eigenvalue. The resulting dynamic polarizability is "
                    "essentially independent of the static parameters (srr_eta_e/eta_h/gamma/"
                    "volume, or default_alpha_ee/mm) -- check they are set to physically "
                    "reasonable values (MODEL.md Section 5.3).",
                    RuntimeWarning, stacklevel=3,
                )
                _warned_correction_dominates = True

        dynamic_eigvals = np.zeros_like(eigvals)
        dynamic_eigvals[active] = 1.0 / (1.0 / eigvals[active] - correction)
        out[i] = eigvecs @ np.diag(dynamic_eigvals) @ np.linalg.inv(eigvecs)
    return out


def apply_radiation_reaction(alpha_static6: np.ndarray, k) -> np.ndarray:
    """alpha_dynamic^-1 = alpha_static^-1 - (2/3)*i*k^3 * I_6 (MODEL.md Section 5.2, Eq. 26
    of Sersic et al. -- confirmed necessary, not double-counted with material damping gamma).

    `alpha_static6` is SI (B-convention), like everywhere else in this module -- but the
    correction is done internally in Sersic-equivalent units, not applied to the raw SI tensor.
    This matters for two reasons (applied to the raw SI tensor, alpha_ee comes out IDENTICALLY
    ZERO for the default srr_tensor config, silencing all in-plane force):

    1. Dimensionally, the formula as written (Section 5.2) is only consistent in the unit
       system where alpha has units of volume [m^3] (matching k^3's units of [1/m^3]) -- that
       is Sersic units, not SI (SI alpha_ee and alpha_mm don't even share the same units as
       each other, let alone match k^3).
    2. Numerically, SI electric and magnetic polarizability differ by a factor of order
       1/(eps0*mu0) ~ 1e17 for physically comparable responses (eps0=8.85e-12 vs 1/mu0=8e5),
       purely from the SI unit convention -- eta_E=0.7 and eta_H=0.3 (Section 5.3) are
       comparable in Sersic units, but after naive SI conversion the electric eigenvalue is
       ~17 orders of magnitude smaller than the magnetic one, so a single relative eigenvalue
       threshold (needed to detect the tensor's genuine rank-deficiency, see below) silently
       classifies the entire electric block as numerical noise and zeroes it.

    Separately from the unit issue: alpha_static is in general RANK-DEFICIENT and cannot be
    inverted directly. The "srr_tensor" model (Section 5.2) is built entirely from outer
    products of two vectors (n_e, n_m), so it is at most rank 2 out of 6 -- a real SRR has
    exactly zero response perpendicular to its own two active axes, and `alpha_static^-1` is
    undefined there. Sersic et al.'s own prescribed method (their eigenpolarizability
    treatment, paper Eq. 20-22/26-27) is to diagonalize alpha_static and apply the scalar
    correction to each eigenvalue independently, leaving zero eigenvalues at zero.

    When there is no magnetoelectric coupling (the default), the ee and mm blocks are
    independent 3x3 matrices -- each is corrected separately, against its OWN eigenvalue scale,
    so an electric-sector eigenvalue is never compared in magnitude to a magnetic-sector one
    (this, not merely the unit change, is what keeps the electric block from being zeroed).
    With coupling
    enabled, ee/em/me/mm are genuinely coupled and the full 6x6 is corrected as one block,
    matching Sersic et al.'s general (coupled) eigenpolarizability method.

    `k` may be scalar or (N,) array.
    """
    n = alpha_static6.shape[0]
    k_arr = np.broadcast_to(np.asarray(k, dtype=float), (n,))

    alpha_sersic = si_to_sersic_equivalent(alpha_static6)

    em = alpha_sersic[:, 0:3, 3:6]
    me = alpha_sersic[:, 3:6, 0:3]
    coupled = bool(np.any(np.abs(em) > 0) or np.any(np.abs(me) > 0))

    if coupled:
        dynamic_sersic = _correct_eigenvalues(alpha_sersic, k_arr)
    else:
        dynamic_sersic = np.zeros_like(alpha_sersic)
        dynamic_sersic[:, 0:3, 0:3] = _correct_eigenvalues(alpha_sersic[:, 0:3, 0:3], k_arr)
        dynamic_sersic[:, 3:6, 3:6] = _correct_eigenvalues(alpha_sersic[:, 3:6, 3:6], k_arr)

    return sersic_to_si(dynamic_sersic)


def si_huygens_disk_alpha6(config, f_hat: np.ndarray, omega) -> np.ndarray:
    """Full (already radiation-reaction-corrected) 6x6 SI B-convention polarizability tensor,
    shape (N, 6, 6), for the "Si Huygens Disk" model (MODEL.md Section 5.6). Reference: Bobylev,
    Smirnova & Gorlach, Phys. Rev. B 102, 115110 (2020), arXiv:2001.11731, which states that
    the disk's D_infinity_h symmetry
    "ensures that the tensors alpha_ij, alpha_ij^(m) ... have two ... independent components"
    each, i.e. a perpendicular (in-plane) and a parallel (axial) value for BOTH the electric and
    magnetic dipole polarizability, oriented along the disk's single symmetry axis f_hat. This
    implementation further sets the axial (parallel) MAGNETIC component to exactly zero (the
    disk material, crystalline silicon, is itself non-magnetic) -- the paper's own general
    tensor allows a nonzero value there in principle, but this simplified 3-component model does
    not populate it.

    Unlike the SRR/Sersic model (Section 5.2), each component here is fit directly to a SINGLE
    damped Lorentz oscillator in SI units -- no Sersic-unit conversion step (Section 5.4), and
    NO separate (2/3)*i*k^3 radiative-reaction correction applied afterward (apply_radiation_
    reaction is deliberately never called for this model -- see get_dynamic_alpha_blocks). The
    fitted gamma here is taken to be the TOTAL linewidth (radiative + material) of a dipole
    moment extracted/retrieved directly from the disk's exact scattering response (standard
    practice for Huygens-source dielectric metaparticles fit this way), which already satisfies
    the optical theorem by construction -- unlike Sersic's SRR model, whose quasi-static
    polarizability comes from a lumped-circuit picture with NO radiative damping built in at
    all, needing the analytic correction bolted on separately (Section 5.2). This specific
    "gamma already includes radiation reaction" claim was NOT found verbatim in the cited paper
    (its own text does not discuss a single-Lorentzian fit or a radiative-vs-material damping
    split at all) and is an assumption of this model; it IS internally self-consistent with
    the given numbers, though:
    huygens_ee_perp_omega0 and huygens_mm_perp_omega0 are EXACTLY equal (1.7704e15 rad/s), giving
    lambda = 2*pi*C0/omega0 = 1064.0 nm -- exactly the claimed first-Kerker wavelength where the
    in-plane electric and magnetic dipole resonances coincide, which would be a strange
    coincidence for two independently-fitted numbers if the underlying model were wrong.

    f_hat: (N,3) unit vectors, the disk's own symmetry axis per particle (particles["f_hat"],
    same frame -- body or lab -- as `omega` was evaluated in). There is only ONE distinguished
    axis in this model, unlike the SRR model's two (n_e, n_m): by D_infinity_h symmetry,
    rotating the disk about its own f_hat leaves its response unchanged, so f_hat alone (not a
    full 3-axis frame, and no "clock angle") is all the orientation information this tensor
    needs -- this is what particles.py's f_hat (already computed for every polarizability
    model) already gives directly.
    """
    # Reuses _lorentz_prefactor's exact functional form (alpha = A*omega0^2/(omega0^2-omega^2-
    # i*omega*gamma)) with its "volume" parameter standing in for this model's "A" amplitude --
    # the SRR model's own docstring already documents this identical formula (Section 5.2).
    alpha_ee_perp = _lorentz_prefactor(
        omega, config.huygens_ee_perp_omega0, config.huygens_ee_perp_gamma, config.huygens_ee_perp_A)
    alpha_mm_perp = _lorentz_prefactor(
        omega, config.huygens_mm_perp_omega0, config.huygens_mm_perp_gamma, config.huygens_mm_perp_A)
    alpha_ee_parallel = _lorentz_prefactor(
        omega, config.huygens_ee_parallel_omega0, config.huygens_ee_parallel_gamma,
        config.huygens_ee_parallel_A)
    # alpha_mm_parallel is exactly 0 for this model -- see the docstring above.
    return _uniaxial_alpha6(f_hat, alpha_ee_perp, alpha_ee_parallel, alpha_mm_perp, 0.0)


def _uniaxial_alpha6(f_hat: np.ndarray, alpha_ee_perp, alpha_ee_parallel,
                     alpha_mm_perp, alpha_mm_parallel) -> np.ndarray:
    """The (N,6,6) SI B-convention polarizability of a transversely-isotropic (D-infinity-h)
    particle whose symmetry axis is f_hat, from its four independent components. Each component
    is a scalar or an (N,) array.

    Shared by si_huygens_disk_alpha6 (Section 5.6, which passes alpha_mm_parallel=0) and
    uniaxial_constant_alpha6 (Section 5.7): those two models differ only in where their four
    numbers come from -- a Lorentz oscillator evaluated at omega, or four fixed retrieved
    constants -- never in how those numbers are oriented in space, which is this function.

    Standard transversely-isotropic (uniaxial) tensor decomposition along f_hat:
        alpha = alpha_perp*(I - f f^T) + alpha_parallel*(f f^T)
    -- no rotation matrix, and no second in-plane axis, is ever constructed: a uniaxial tensor
    is fully determined by its axis direction alone. That IS the D-infinity-h invariance
    (rotating the particle about its own f_hat cannot change its response), so implementing it
    this way makes the symmetry exact by construction rather than something to be checked.

    Written as the two projectors above rather than the algebraically identical rearrangement
    alpha_perp*I + (alpha_parallel - alpha_perp)*(f f^T) on purpose: the two differ by one ULP
    in floating point, so the form must not be changed if results are to stay reproducible
    bit for bit.
    """
    n = f_hat.shape[0]
    ee_perp, ee_par, mm_perp, mm_par = (
        np.broadcast_to(np.asarray(v, dtype=complex), (n,))
        for v in (alpha_ee_perp, alpha_ee_parallel, alpha_mm_perp, alpha_mm_parallel))

    f_outer = np.einsum("ni,nj->nij", f_hat, f_hat).astype(complex)  # f_hat (x) f_hat, shape (N,3,3)
    f_perp = np.eye(3, dtype=complex) - f_outer                      # projector onto the plane _|_ f

    alpha_ee = ee_perp[:, None, None] * f_perp + ee_par[:, None, None] * f_outer
    alpha_mm = mm_perp[:, None, None] * f_perp + mm_par[:, None, None] * f_outer

    alpha6 = np.zeros((n, 6, 6), dtype=complex)
    alpha6[:, 0:3, 0:3] = alpha_ee
    alpha6[:, 3:6, 3:6] = alpha_mm
    return alpha6


def uniaxial_constant_alpha6(config, f_hat: np.ndarray) -> np.ndarray:
    """Full (already radiation-reaction-corrected) 6x6 SI B-convention polarizability tensor,
    shape (N, 6, 6), for the "uniaxial constant" model (MODEL.md Section 5.7): an axisymmetric
    particle whose four independent polarizability components are given as FIXED complex SI
    numbers at the operating wavelength, instead of as a dispersion model evaluated at omega.

    Two differences from "si_huygens_disk" (Section 5.6), which is otherwise the same physical
    picture (one symmetry axis f_hat, a uniaxial tensor, no magnetoelectric coupling):

      1. The axial MAGNETIC component is a free parameter, not hardwired to zero. A retrieval
         that reports a nonzero value there cannot be represented by that model at all.
      2. There is no line shape. `omega` is not an argument, because nothing here depends on
         it: the four numbers ARE the answer, at the one wavelength they were retrieved at.
         One consequence worth stating outright -- with
         enable_doppler_shifted_polarizability=True this model returns the same polarizability
         at every particle velocity, because a Doppler-shifted frequency has nothing to be
         evaluated against. That is the honest behaviour for a single-frequency retrieval
         rather than a silently missing effect, but it does mean this model cannot produce the
         velocity-dependent (Doppler) damping of Section 10.1 item 8.

    Radiation reaction is ALREADY INCLUDED, so apply_radiation_reaction is deliberately never
    called for this model (get_dynamic_alpha_blocks dispatches before it ever would be). For
    the default particle that is not an assumption carried over by analogy with the Huygens
    model but a measured property of the numbers themselves: all four components satisfy the
    optical theorem's lossless bound Im(1/alpha_volume) = -(2/3)k^3 at lambda = 1064nm to
    within 0.25%, which is the rounding of the three significant figures they are given
    with. A quasi-static polarizability
    carrying no radiative damping -- Sersic's SRR model, Section 5.2 -- sits nowhere near that
    bound; correcting these again would push them straight past it, which is exactly the
    energy-conservation violation MODEL.md Section 0 Rule 4 exists to prevent.
    """
    return _uniaxial_alpha6(
        f_hat,
        complex(config.uniaxial_alpha_ee_perp_re, config.uniaxial_alpha_ee_perp_im),
        complex(config.uniaxial_alpha_ee_parallel_re, config.uniaxial_alpha_ee_parallel_im),
        complex(config.uniaxial_alpha_mm_perp_re, config.uniaxial_alpha_mm_perp_im),
        complex(config.uniaxial_alpha_mm_parallel_re, config.uniaxial_alpha_mm_parallel_im))


def get_dynamic_alpha_blocks(config, n_e: np.ndarray, n_m: np.ndarray, f_hat: np.ndarray,
                              omega, k) -> dict:
    """Top-level entry point: returns per-particle SI B-convention alpha_ee/em/me/mm blocks
    (each shape (N,3,3) complex), dispatching on config.polarizability_model.

    "scalar"/"srr_tensor" go through build_static_alpha6 + apply_radiation_reaction.
    "si_huygens_disk" and "uniaxial_constant" are each already the final, radiation-reaction-
    corrected tensor on their own (their own docstrings explain why) -- apply_radiation_reaction
    is deliberately NOT called for either, matching MODEL.md Section 0 Rule 4 (never
    double-count radiation reaction): calling it again here would double-correct a tensor that
    already satisfies the optical theorem.
    """
    if config.polarizability_model == "si_huygens_disk":
        alpha_dynamic6 = si_huygens_disk_alpha6(config, f_hat, omega)
    elif config.polarizability_model == "uniaxial_constant":
        alpha_dynamic6 = uniaxial_constant_alpha6(config, f_hat)
    else:
        alpha_static6 = build_static_alpha6(config, n_e, n_m, omega)
        alpha_dynamic6 = apply_radiation_reaction(alpha_static6, k)
    return {
        "alpha_ee": alpha_dynamic6[:, 0:3, 0:3],
        "alpha_em": alpha_dynamic6[:, 0:3, 3:6],
        "alpha_me": alpha_dynamic6[:, 3:6, 0:3],
        "alpha_mm": alpha_dynamic6[:, 3:6, 3:6],
    }
