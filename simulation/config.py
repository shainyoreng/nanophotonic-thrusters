"""SimulationConfig dataclass (MODEL.md Section 10)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from constants import C0


def _default_moment_of_inertia() -> np.ndarray:
    return np.diag([1e-18, 1e-18, 2e-18]) * 1e7


def _default_initial_position() -> np.ndarray:
    return np.array([2e-6, 3.4e-6, 0.0])


def _default_initial_velocity() -> np.ndarray:
    return np.array([0, 0.0, 0.0])


def _default_initial_orientation_quat() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0])  # [qx, qy, qz, qw], identity rotation


def _default_initial_angular_velocity() -> np.ndarray:
    return np.array([0.0, 0.0, 1500.0])


@dataclass(frozen=True)
class SimulationConfig:
    # --- Laser ---
    beam_waist: float = 20.0e-6
    beam_power: float = 5.0
    wavelength: float = 1.55e-6
    beam_model: str = "paraxial_gaussian"  # "paraxial_gaussian" | "collimated_gaussian"
    # Linear polarization angle of the incident beam, in RADIANS, measured in the xy-plane from
    # the x axis. 0 = E along x_hat (the convention of MODEL.md Section 3);
    # pi/2 = E along y_hat. B follows from B_hat = k_hat x E_hat with k_hat = z_hat, so at 0 B
    # is along +y_hat and at pi/2 it is along -x_hat.
    #
    # This is the ONLY thing that breaks the x <-> y equivalence of the problem: the lattice,
    # the sail and the particle orientations are all four-fold symmetric, so rotating the
    # polarization by 90 deg swaps the roles of the (x, tilt_y) and (y, tilt_x) stability
    # blocks (MODEL.md Section 5.7.1a). At angles that are NOT a multiple of 90 deg the
    # mirror symmetries those blocks rely on are broken outright -- see
    # diagnostics_runner.run_stiffness_point, which then stops skipping its reference solve.
    field_angle: float = 0.0
    # Polarization state of the incident beam. "linear": E along the real
    # unit vector e1 = (cos a, sin a, 0), a = field_angle (everything above). "circular_left" /
    # "circular_right": E along (e1 + i s e2) / sqrt(2) with e2 = z_hat x e1 and s = +1 / -1,
    # i.e. with the e^{-i omega t} convention of Section 4 the field at a fixed point rotates
    # from e1 toward +s e2 as time advances. |E_hat| = 1 in every case, so the intensity profile
    # is identical; only the field directions (and their relative phase) change. B_hat = z_hat x
    # E_hat holds as it does for a real E_hat. A circularly polarized beam is invariant (up to a
    # phase) under the 90-degree rotation that maps the square lattice, the disk and the
    # azimuthal particle orientations onto themselves, so it restores the x <-> y equivalence
    # that field_angle breaks: the (x, tilt_y) and (y, tilt_x) responses become identical. It
    # has NO mirror symmetry, though, so the two 2x2 stability blocks of Section 5.7.1a no
    # longer decouple -- the full 4x4 stiffness (diagnostics_runner.run_full_jacobian_angles)
    # is the right object, and run_stiffness_point always takes its reference solve.
    # "unpolarized": an incoherent beam. Optical forces are linear in the
    # intensity and the cross terms between two orthogonal polarizations average to zero, so the
    # force and torque are the MEAN of two linear solves, at field_angle and field_angle + pi/2
    # (integrator._particle_pipeline) -- the same incoherent average the "unpolarized" stability
    # criterion uses (K = (K_x + K_y)/2). The dipoles returned/saved are those of the first
    # (field_angle) polarization, and fields.py evaluates the beam as linear at field_angle.
    polarization: str = "linear"  # "linear" | "circular_left" | "circular_right" | "unpolarized"
    enable_standing_wave: bool = False  # MODEL.md Section 4.1: superpose an identical,
                                          # exactly counter-propagating beam onto beam_model's
                                          # own field, forming a standing wave -- "equivalent to
                                          # two beams propagating from both sides".
    standing_wave_phase: float = 0.0    # rad, relative phase of the counter-propagating beam
                                          # at z=0 -- 0.0 places an E-field antinode at z=0
                                          # (default: both beams arrive in phase there).

    # --- Simulation control ---
    simulation_time: float = 0.05
    dt: float = 1e-4
    integrator: str = "rk4"  # "rk4" | "euler" | "leapfrog"
    # How often the run is RECORDED, as opposed to integrated. None (the default) saves
    # every step. Setting it decouples output size from timestep: refining dt for accuracy
    # would otherwise multiply the HDF5 up by the same factor (at dt=1e-6 over 50 ms that
    # is 50,000 saved steps of per-particle history, gigabytes per run for a large sail).
    # Must be a multiple of dt to be exact; simulator.py rounds dt_save/dt to the nearest
    # whole number of steps.
    dt_save: Optional[float] = None

    # --- Particle layout ---
    particle_spacing: float = 1.55e-6
    sail_radius: float = 10.0e-6
    geometry: str = "disk"

    # --- Rigid body ---
    mass: float = 1.0e-4
    moment_of_inertia: np.ndarray = field(default_factory=_default_moment_of_inertia)

    # --- Initial conditions ---
    initial_position: np.ndarray = field(default_factory=_default_initial_position)
    initial_velocity: np.ndarray = field(default_factory=_default_initial_velocity)
    initial_orientation_quat: np.ndarray = field(default_factory=_default_initial_orientation_quat)
    initial_angular_velocity: np.ndarray = field(default_factory=_default_initial_angular_velocity)

    # --- Polarizability (scalar isotropic placeholder model) ---
    default_alpha_ee: float = 1.0e-22
    default_alpha_mm: float = -1.0e-15
    default_alpha_em: float = 0.0
    default_alpha_me: float = 0.0

    # --- Force calculation ---
    field_gradient_step: float = 1.0e-9
    recoil_gamma: float = 0.0
    theta: float = 0.4

    # --- Ablation / testing flags (MODEL.md Section 10.1) ---
    enable_particle_coupling: bool = True
    enable_relativistic_boost: bool = True
    enable_magnetoelectric_coupling: bool = False
    lock_rotation: bool = False
    lock_translation: bool = False
    lock_spin_axis: bool = False
    polarizability_model: str = "scalar"  # "scalar" | "srr_tensor" | "si_huygens_disk"
    #                                     # | "uniaxial_constant"
    enable_doppler_shifted_polarizability: bool = False
    enable_cda_matrix_precomputation: bool = False
    cda_field_regime: str = "full"  # "full" | "near_field_only" | "far_field_only"
    # False: the force's gradient terms use the INCIDENT field's gradient only (MODEL.md
    # Section 7.3). True adds the gradient of the field the other disks rescatter, so the force
    # is the full dipole force in the local field -- (p.grad)E* + (m.grad)B* with the same field
    # as the p x B* and m x E* terms. The calculations of the paper set this to True.
    include_scattered_field_gradient: bool = False
    # False: the sail's torque is the moment of the disks' forces only. True also adds each
    # dipole's own torque, 1/2 Re(p x E_loc* + m x B_loc*) plus its radiation-recoil part
    # (k^3/(12 pi eps0)) Im(p x p*) + (mu0 k^3/(12 pi)) Im(m x m*) (MODEL.md Section 7.5).
    # The calculations of the paper set this to True.
    include_dipole_torque: bool = False
    beam_pointing_jitter_std: float = 0.0
    position_jitter_std: float = 0.0
    orientation_jitter_std: float = 0.0
    random_seed: Optional[int] = None

    # --- Beam-escape early-stop detection (MODEL.md Section 10.2) ---
    escape_beam_threshold_waists: float = 3.0
    escape_beam_hysteresis_ratio: float = 0.8
    auto_stop_sail_when_escaping: bool = False

    # --- SRR tensor model parameters (used only when polarizability_model == "srr_tensor",
    #     MODEL.md Section 5.2/5.3) ---
    srr_omega_0: float = 2 * np.pi * 200e12
    srr_gamma: float = 1.25e14
    srr_volume: float = 1.2e-21
    srr_eta_e: float = 0.7
    srr_eta_h: float = 0.3
    srr_eta_c: float = 0.4

    # --- Si Huygens-disk model parameters (used only when polarizability_model ==
    #     "si_huygens_disk", MODEL.md Section 5.6) -- unlike the SRR fields above, each of
    #     these three (A, omega0, gamma) triples is a COMPLETE, already radiation-reaction-
    #     corrected Lorentz oscillator on its own (see polarizability.si_huygens_disk_alpha6),
    #     not a Sersic-unit quasi-static value needing further conversion/correction. Defaults:
    #     R=196nm, h=178nm crystalline Si disk, Bobylev/Smirnova/Gorlach, Phys. Rev. B 102,
    #     115110 (2020) (D-infinity-h tensor structure); dispersion fit sourced from Green, Sol.
    #     Energy Mater. Sol. Cells 92, 1305 (2008). ee_perp/mm_perp share the same omega0
    #     (1.7704e15 rad/s -> lambda=1064.0nm) by design -- the first Kerker condition, where the
    #     in-plane electric and magnetic dipole resonances coincide.
    huygens_ee_perp_A: float = 6.76e-32       # C*m / (V/m)
    huygens_ee_perp_omega0: float = 1.7704e15  # rad/s
    huygens_ee_perp_gamma: float = 1.4753e14   # rad/s
    huygens_mm_perp_A: float = 9.11e-15       # A*m^2 / T
    huygens_mm_perp_omega0: float = 1.7704e15  # rad/s
    huygens_mm_perp_gamma: float = 2.2129e14   # rad/s
    huygens_ee_parallel_A: float = 4.35e-32   # C*m / (V/m)
    huygens_ee_parallel_omega0: float = 1.9036e15  # rad/s
    huygens_ee_parallel_gamma: float = 1.2691e14   # rad/s

    # --- Uniaxial constant-polarizability model (used only when polarizability_model ==
    #     "uniaxial_constant", MODEL.md Section 5.7) -- the FOUR independent components of an
    #     axisymmetric (D-infinity-h) particle, given as fixed complex SI numbers AT the
    #     operating wavelength rather than as a dispersion model evaluated at omega. Use this
    #     when a full-wave retrieval hands you the polarizability at one wavelength and no line
    #     shape around it: there is nothing to evaluate, so these are used verbatim.
    #
    #     Unlike "si_huygens_disk" (Section 5.6), the axial MAGNETIC component is a free
    #     parameter here, not hardwired to zero -- a disk whose retrieval reports a nonzero
    #     value there cannot be represented by that model at all. Like that model, though,
    #     radiation reaction is taken to be ALREADY INCLUDED in these numbers, so
    #     apply_radiation_reaction is deliberately never called for this model (Section 0
    #     Rule 4 -- never double-count it).
    #
    #     Stored as separate real/imaginary floats, not Python complex, because every config
    #     field has to survive to_json_dict() -> JSON -> the server, and JSON has no complex
    #     type.
    #
    #     Defaults: the R=165.5nm, h=205.0nm disk (V = 17.64e6 nm^3) at lambda = 1064nm,
    #     converted from the published polarizability VOLUMES by 4*pi*EPS0 (electric) and
    #     4*pi/MU0 (magnetic). configs/optimized_disk_config.py restates that conversion from
    #     the original table and asserts it reproduces these numbers.
    uniaxial_alpha_ee_perp_re: float = 3.938781e-31       # C*m / (V/m)
    uniaxial_alpha_ee_perp_im: float = 5.018052e-31
    uniaxial_alpha_ee_parallel_re: float = 3.660619e-31   # C*m / (V/m)
    uniaxial_alpha_ee_parallel_im: float = 2.314312e-31
    uniaxial_alpha_mm_perp_re: float = -3.050000e-14      # A*m^2 / T
    uniaxial_alpha_mm_perp_im: float = 5.610000e-14
    uniaxial_alpha_mm_parallel_re: float = -2.890000e-14  # A*m^2 / T
    uniaxial_alpha_mm_parallel_im: float = 1.420000e-14

    def __post_init__(self) -> None:
        """Finite/positive checks only, on quantities that have no legitimate non-positive
        value under ANY ablation/exploration scenario (unlike e.g. srr_eta_h's sign or
        recoil_gamma's range, which the ablation flags exist specifically to let you
        push outside their "normal" values). Catches config typos/corruption (e.g. srr_volume
        or srr_gamma off by many orders of magnitude) at construction time, immediately, rather
        than as a silent, hard-to-trace downstream symptom -- see the matching runtime check in
        polarizability.py (_correct_eigenvalues)."""
        positive_fields = (
            "beam_waist", "beam_power", "wavelength", "simulation_time", "dt",
            "particle_spacing", "sail_radius", "mass", "srr_omega_0", "srr_volume",
            "field_gradient_step", "escape_beam_threshold_waists",
            "huygens_ee_perp_A", "huygens_ee_perp_omega0",
            "huygens_mm_perp_A", "huygens_mm_perp_omega0",
            "huygens_ee_parallel_A", "huygens_ee_parallel_omega0",
        )
        for name in positive_fields:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"config.{name} must be a finite positive number, got {value!r}")

        nonnegative_fields = (
            "srr_gamma", "beam_pointing_jitter_std", "position_jitter_std",
            "orientation_jitter_std",
            "huygens_ee_perp_gamma", "huygens_mm_perp_gamma", "huygens_ee_parallel_gamma",
        )
        for name in nonnegative_fields:
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"config.{name} must be a finite non-negative number, got {value!r}")

        if self.dt_save is not None and (not np.isfinite(self.dt_save) or self.dt_save <= 0):
            raise ValueError(f"config.dt_save must be a finite positive number or None, "
                             f"got {self.dt_save!r}")
        if self.dt_save is not None and self.dt_save < self.dt:
            raise ValueError(f"config.dt_save ({self.dt_save!r}) is smaller than config.dt "
                             f"({self.dt!r}): a run cannot be recorded more often than it is "
                             f"integrated.")

        if not np.isfinite(self.recoil_gamma):
            raise ValueError(f"config.recoil_gamma must be finite, got {self.recoil_gamma!r}")

        # Sign-free: a real part is negative above its resonance (both magnetic components of
        # the default particle are), and any single component may legitimately be zero. So
        # these get a finiteness check only -- enough to catch a typo'd or NaN-propagated
        # value, which would otherwise surface as a silently all-NaN 6N x 6N CDA matrix.
        for name in ("uniaxial_alpha_ee_perp_re", "uniaxial_alpha_ee_perp_im",
                     "uniaxial_alpha_ee_parallel_re", "uniaxial_alpha_ee_parallel_im",
                     "uniaxial_alpha_mm_perp_re", "uniaxial_alpha_mm_perp_im",
                     "uniaxial_alpha_mm_parallel_re", "uniaxial_alpha_mm_parallel_im"):
            value = getattr(self, name)
            if not np.isfinite(value):
                raise ValueError(f"config.{name} must be finite, got {value!r}")

        if not np.isfinite(self.field_angle):
            raise ValueError(f"config.field_angle must be finite, got {self.field_angle!r}")

        if self.polarization not in ("linear", "circular_left", "circular_right", "unpolarized"):
            raise ValueError(
                "config.polarization must be 'linear', 'circular_left', 'circular_right' or "
                f"'unpolarized', got {self.polarization!r}")

        if not np.isfinite(self.standing_wave_phase):
            raise ValueError(
                f"config.standing_wave_phase must be finite, got {self.standing_wave_phase!r}"
            )

        # moment_of_inertia must be a (3,3) matrix (config.py's own default is
        # np.diag([...])), not e.g. a flat list of the 3 principal moments: a bare
        # [Ixx, Iyy, Izz] list would silently turn "I @ omega_body" into a scalar dot product
        # instead of a matrix-vector product in integrator.py and crash the simulation on its
        # first timestep. Catching the bad SHAPE here, at construction time, is a much clearer
        # failure than that. Coerces a plain nested list/tuple to an array first, so a config
        # author doesn't strictly need to write np.array(...)/np.diag(...) themselves.
        moment_of_inertia = np.asarray(self.moment_of_inertia, dtype=float)
        object.__setattr__(self, "moment_of_inertia", moment_of_inertia)
        if moment_of_inertia.shape != (3, 3):
            raise ValueError(
                f"config.moment_of_inertia must be a (3,3) matrix, got shape "
                f"{moment_of_inertia.shape} -- did you mean np.diag([Ixx, Iyy, Izz]) instead of "
                f"a flat [Ixx, Iyy, Izz] list?"
            )
        # Scale-relative tolerance, not np.allclose's bare defaults (atol=1e-8): a real inertia
        # tensor here lives at ~1e-18 kg.m^2 or below (see e.g. _default_moment_of_inertia),
        # where atol=1e-8 would silently treat almost ANY asymmetry as "close enough".
        scale = float(np.max(np.abs(moment_of_inertia))) or 1.0
        if not np.allclose(moment_of_inertia, moment_of_inertia.T, rtol=1e-9, atol=1e-12 * scale):
            raise ValueError("config.moment_of_inertia must be symmetric (it is a physical inertia tensor)")
        eigvals = np.linalg.eigvalsh(moment_of_inertia)
        if not np.all(eigvals > 0):
            raise ValueError(
                f"config.moment_of_inertia must be positive-definite (all eigenvalues > 0), "
                f"got eigenvalues {eigvals}"
            )

        # initial_orientation_quat must be a nonzero, finite [qx,qy,qz,qw]: a degenerate
        # (zero-norm) quaternion produces a silent `RuntimeWarning: invalid value encountered
        # in divide` wherever it gets normalized (e.g. diagnostics_runner.py's
        # `q0 = q0 / np.linalg.norm(q0)`), turning it into NaN that then propagates silently
        # through an entire grid computation before finally crashing far away and opaquely
        # (`numpy.linalg.LinAlgError: Array must not contain infs or NaNs` inside an
        # np.linalg.eigvals call) -- with nothing in the traceback pointing back at the actual
        # bad config value. Catching the degenerate quaternion here, at construction time,
        # gives a clear error at the source instead.
        initial_orientation_quat = np.asarray(self.initial_orientation_quat, dtype=float)
        object.__setattr__(self, "initial_orientation_quat", initial_orientation_quat)
        if initial_orientation_quat.shape != (4,):
            raise ValueError(
                f"config.initial_orientation_quat must be a 4-element [qx,qy,qz,qw] array, "
                f"got shape {initial_orientation_quat.shape}"
            )
        quat_norm = float(np.linalg.norm(initial_orientation_quat))
        if not np.isfinite(quat_norm) or quat_norm < 1e-8:
            raise ValueError(
                f"config.initial_orientation_quat must be a nonzero, finite quaternion, got "
                f"{initial_orientation_quat!r} (norm={quat_norm!r}) -- a zero/degenerate "
                f"quaternion silently turns into NaN wherever it gets renormalized, instead of "
                f"failing clearly at the source"
            )

        # Enum-like string fields: unlike the physical parameters above, a typo here (e.g.
        # "guassian") has no legitimate exploratory interpretation -- it would otherwise fail
        # silently or late, deep in whichever module dispatches on it.
        allowed_values = {
            "beam_model": ("paraxial_gaussian", "collimated_gaussian"),
            "integrator": ("rk4", "euler", "leapfrog"),
            "geometry": ("disk",),
            "polarizability_model": ("scalar", "srr_tensor", "si_huygens_disk",
                                      "uniaxial_constant"),
            "cda_field_regime": ("full", "near_field_only", "far_field_only"),
        }
        for name, allowed in allowed_values.items():
            value = getattr(self, name)
            if value not in allowed:
                raise ValueError(f"config.{name} must be one of {allowed}, got {value!r}")

    @property
    def omega(self) -> float:
        return 2 * np.pi * C0 / self.wavelength

    @property
    def num_particles(self) -> int:
        from particles import particle_grid_body_positions
        return particle_grid_body_positions(self).shape[0]

    def with_updates(self, **kwargs) -> "SimulationConfig":
        return dataclasses.replace(self, **kwargs)

    def to_json_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
        d["omega"] = self.omega
        return d
