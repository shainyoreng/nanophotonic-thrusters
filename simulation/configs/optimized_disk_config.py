"""Configuration of the nanophotonic thruster of the paper, using the "uniaxial_constant"
polarizability model (MODEL.md Section 5.7).

The thruster is a crystalline-silicon disk of radius 165.5 nm and height 205 nm (diameter
331 nm; the tag "h205d331" in file names of this repository refers to it), operated at the
vacuum wavelength lambda0 = 1064 nm. Its dipolar response is described by four complex
polarizabilities, given here as polarizability volumes:

    Radius  165.5 nm      Height  205.0 nm      Volume  17.64e6 nm^3

    Polarizability (10^6 nm^3)                           value          |alpha| / V
    Electric,  in the plane perpendicular to the axis    3.54 + 4.51i      0.32
    Electric,  along the axis                            3.29 + 2.08i      0.22
    Magnetic,  in the plane perpendicular to the axis   -3.05 + 5.61i      0.36
    Magnetic,  along the axis                           -2.89 + 1.42i      0.18

Origin and verification of these values. They are the dipole (l = 1) block of the disk's
T-matrix, computed with an axisymmetric finite-element method (Supplementary Note 1 of the
paper) and rounded to three significant figures. They were independently verified with a
full-wave COMSOL Multiphysics (Wave Optics Module) calculation of the same disk: the
polarizabilities retrieved from the COMSOL multipole moments agree with the table to 1-3%
(5% for the in-plane magnetic component).

Why "uniaxial_constant" and not "si_huygens_disk" (Section 5.6), the other axisymmetric-disk
model of the simulator:

  1. The axial MAGNETIC component is NOT zero here. si_huygens_disk hardwires it to zero and
     so cannot represent this particle at all.
  2. The table is four numbers at one wavelength, not a line shape. si_huygens_disk's fields
     are (A, omega0, gamma) Lorentz triples; fitting three parameters per component to one
     complex number apiece would invent a dispersion that was not computed, and would then be
     silently wrong the moment anything evaluated it off 1064 nm.

A consistency check on the table itself: every one of the four components satisfies the
lossless optical-theorem bound

    Im(1 / alpha_volume) = -(2/3) k^3

at lambda = 1064 nm, to within 0.25% -- which is the rounding of the three significant figures
the table is quoted to. That confirms, at once:

  * the quoted values are polarizability VOLUMES (so the SI conversion below, 4*pi*EPS0 for
    the electric components and 4*pi/MU0 for the magnetic ones, is the right one -- an error
    there would move Im(1/alpha) by the same factor and miss the bound entirely);
  * the values belong to lambda = 1064 nm (with the wavenumber of another wavelength the
    bound is missed: at 1550 nm all four components sit 3.09x past it);
  * radiation reaction is ALREADY included, since sitting ON the bound is precisely what a
    radiation-corrected polarizability does. Applying Section 5.2's (2/3)ik^3 correction again
    would push all four past it and break energy conservation, which is why
    polarizability.get_dynamic_alpha_blocks dispatches this model before that correction.

Beam and sail in this file are base values: a beam power of 628.3 W (1e10 W/m^2 peak on-axis
intensity at a 200 um beam radius), a 200 um beam radius and a 25 um sail radius, with
placeholder values of particle_spacing (the lattice constant d) and theta (the thruster
tilt). The scripts of the paper start from this config and override the sail radius, the beam
radius, d, theta and the run settings for each calculation (config.with_updates); see the
READMEs of the manuscript folders and MODEL.md ("Settings used for the manuscript").

Mass model: the mass and the moments of inertia are those of a uniform support membrane,
100 nm thick with a density of 3150 kg/m^3 (Si3N4-like); the thrusters' own mass is not
included. The areal density makes no difference to a stability verdict: k_dd, k_db scale as
1/mass and k_bd, k_bb as 1/I_yy with I_yy = mass*R^2/4, so the areal density cancels out of
sign(trace), sign(det) and sign(trace^2 - 4det) alike, and the stability measure is normalized
by the largest |eigenvalue| on top of that. Only the sail RADIUS enters the verdict; the areal
density sets only how fast the resulting motion runs.
"""
import numpy as np

from config import SimulationConfig
from constants import EPS0, MU0

# --- the table above, verbatim, in its own units -----------------------------------------
VOLUME_UNIT = 1e-21              # the table's "10^6 nm^3" column, in m^3
ALPHA_EE_PERP_VOL = 3.54 + 4.51j
ALPHA_EE_PARALLEL_VOL = 3.29 + 2.08j
ALPHA_MM_PERP_VOL = -3.05 + 5.61j
ALPHA_MM_PARALLEL_VOL = -2.89 + 1.42j

DISK_RADIUS = 165.5e-9           # m
DISK_HEIGHT = 205.0e-9           # m

# Polarizability volume -> SI, B-convention (MODEL.md Section 5.4's electric and magnetic
# factors; the magnetic one is exactly 1e7).
TO_SI_ELECTRIC = 4 * np.pi * EPS0        # [C*m/(V/m)] per m^3
TO_SI_MAGNETIC = 4 * np.pi / MU0         # [A*m^2/T]   per m^3

_ee_perp = ALPHA_EE_PERP_VOL * VOLUME_UNIT * TO_SI_ELECTRIC
_ee_parallel = ALPHA_EE_PARALLEL_VOL * VOLUME_UNIT * TO_SI_ELECTRIC
_mm_perp = ALPHA_MM_PERP_VOL * VOLUME_UNIT * TO_SI_MAGNETIC
_mm_parallel = ALPHA_MM_PARALLEL_VOL * VOLUME_UNIT * TO_SI_MAGNETIC

# --- beam and sail -----------------------------------------------------------------------
WAVELENGTH = 1.064e-6            # m
BEAM_INTENSITY = 1.0e10          # W/m^2, peak on-axis
BEAM_WAIST = 200.0e-6            # m
SAIL_RADIUS = 25.0e-6            # m

# Peak on-axis intensity of a Gaussian beam is I0 = 2P/(pi w^2) (MODEL.md Section 4), so the
# total power carrying the requested I0 is P = I0 * (pi/2) * w^2.
BEAM_POWER = BEAM_INTENSITY * (np.pi / 2) * BEAM_WAIST ** 2      # 628.3 W

MASS_DENSITY_VOLUMETRIC = 3150.0   # kg/m^3, support membrane
MEMBRANE_HEIGHT = 100e-9           # m
AREAL_DENSITY = MASS_DENSITY_VOLUMETRIC * MEMBRANE_HEIGHT        # kg/m^2
MASS = AREAL_DENSITY * np.pi * SAIL_RADIUS ** 2

config = SimulationConfig(
    beam_waist=BEAM_WAIST,
    beam_power=BEAM_POWER,
    wavelength=WAVELENGTH,
    field_angle = np.radians(90.0),
    beam_model="collimated_gaussian",
    simulation_time=0.05,
    dt=1e-6,
    integrator="rk4",
    particle_spacing=2.05e-6,          # placeholder: overridden by the calling scripts
    sail_radius=SAIL_RADIUS,
    geometry="disk",
    mass=MASS,

    # Uniform disk about its own centre.
    moment_of_inertia=np.diag([
        (1 / 4) * AREAL_DENSITY * np.pi * SAIL_RADIUS ** 4,
        (1 / 4) * AREAL_DENSITY * np.pi * SAIL_RADIUS ** 4,
        (1 / 2) * AREAL_DENSITY * np.pi * SAIL_RADIUS ** 4,
    ]),

    initial_position=[0,0, 0.0],
    initial_velocity=[0.0, 0.0, 0.0],
    initial_orientation_quat=[0.0, 0, 0.0, 1],
    initial_angular_velocity=[0.0, 0.0, 0.0],

    field_gradient_step=1.0e-9,
    recoil_gamma=1,
    theta=np.deg2rad(-40.0),          # placeholder: overridden by the calling scripts

    enable_particle_coupling=True,    # the calling scripts use both True and False
    enable_relativistic_boost=False,
    enable_magnetoelectric_coupling=False,   # inert for this model: alpha_em = alpha_me = 0
    lock_rotation=False,
    lock_translation=False,
    lock_spin_axis=False,
    polarizability_model="uniaxial_constant",
    enable_doppler_shifted_polarizability=False,   # this model has no line shape to shift
    enable_cda_matrix_precomputation=True,
    cda_field_regime="full",
    beam_pointing_jitter_std=0.0,
    position_jitter_std=0.0,
    orientation_jitter_std=0.0,
    random_seed=None,
    escape_beam_threshold_waists=1.5,
    escape_beam_hysteresis_ratio=0.8,
    auto_stop_sail_when_escaping=False,

    # The table above, converted. Shown as explicit numbers rather than left to config.py's
    # defaults so this file states, on its own, exactly which particle it simulates.
    uniaxial_alpha_ee_perp_re=_ee_perp.real,
    uniaxial_alpha_ee_perp_im=_ee_perp.imag,
    uniaxial_alpha_ee_parallel_re=_ee_parallel.real,
    uniaxial_alpha_ee_parallel_im=_ee_parallel.imag,
    uniaxial_alpha_mm_perp_re=_mm_perp.real,
    uniaxial_alpha_mm_perp_im=_mm_perp.imag,
    uniaxial_alpha_mm_parallel_re=_mm_parallel.real,
    uniaxial_alpha_mm_parallel_im=_mm_parallel.imag,
)

# config.py carries this same particle as its "uniaxial_constant" defaults. Converting the
# table here and then checking the two agree keeps a silent drift between them impossible:
# whichever one were edited alone, this would fail immediately and loudly.
_defaults = SimulationConfig()
for _name, _value in (("ee_perp", _ee_perp), ("ee_parallel", _ee_parallel),
                      ("mm_perp", _mm_perp), ("mm_parallel", _mm_parallel)):
    for _part in ("re", "im"):
        _field = f"uniaxial_alpha_{_name}_{_part}"
        _want = getattr(_value, "real" if _part == "re" else "imag")
        assert abs(getattr(_defaults, _field) - _want) <= 1e-6 * abs(_want), (
            f"{_field}: config.py default {getattr(_defaults, _field)!r} disagrees with the "
            f"table converted here ({_want!r}). One of the two was edited without the other.")

if __name__ == "__main__":
    print(f"particle:  R={DISK_RADIUS*1e9:.1f} nm, h={DISK_HEIGHT*1e9:.1f} nm, "
          f"V={np.pi*DISK_RADIUS**2*DISK_HEIGHT*1e27/1e6:.2f}e6 nm^3")
    print(f"beam:      {BEAM_INTENSITY:.1e} W/m^2 peak, waist {BEAM_WAIST*1e6:.0f} um, "
          f"P={BEAM_POWER:.1f} W, lambda={WAVELENGTH*1e9:.0f} nm")
    print(f"sail:      R={SAIL_RADIUS*1e6:.0f} um, mass={MASS:.4g} kg, "
          f"N={config.num_particles} disks at a={config.particle_spacing*1e6:.2f} um")
