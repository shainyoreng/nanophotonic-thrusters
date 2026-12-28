# MODEL.md — technical reference of the simulation

This file documents the physics, the unit conventions, the numerical methods and the data
formats of the code in this folder. The comments and docstrings of the modules cite it by
section number ("MODEL.md Section 6.5"), so the numbering is part of the interface.

The code simulates a rigid, flat sail covered with dipolar nanoparticles ("thrusters") in a
laser beam: the self-consistent dipoles of all N thrusters (coupled dipole approximation,
CDA), the optical force and torque on each of them, and the rigid-body motion of the sail.

## Settings used for the manuscript

The code is more general than the calculations of the manuscript. The sail calculations of the
manuscript (stability, trajectories, tilt scans) use the options below; the README of each folder
in `manuscript/` lists the exact values of its own runs. Everything else documented in this
file is available but not used in the manuscript.

| what | setting |
|---|---|
| thruster | silicon disk, radius 165.5 nm, height 205 nm, `polarizability_model="uniaxial_constant"` with the four polarizabilities of Section 5.7.1 (`configs/optimized_disk_config.py`) |
| wavelength | `wavelength=1.064e-6` (lambda0 = 1064 nm) |
| beam | `beam_model="collimated_gaussian"`, beam radius `beam_waist=300e-6`, `beam_power=628.3185` W (peak intensity 2P/(pi w0^2) = 4.44e9 W/m^2), `enable_standing_wave=False` |
| polarization | unpolarized: the mean of the responses to two orthogonal linear polarizations, `field_angle` = 0 and 90 deg (Section 3.1). Time-domain runs use `polarization="unpolarized"`; stiffness and tilt-scan jobs either do the same or run the two linear polarizations and average |
| sail | `geometry="disk"`, `sail_radius=50e-6`, square lattice of constant d = `particle_spacing`, thruster tilt `theta` (negative in the config = tilted toward the sail center) |
| coupling | `enable_particle_coupling=True` (and `False` for the uncoupled comparisons), `cda_field_regime="full"`, `enable_cda_matrix_precomputation=True` |
| force model | `recoil_gamma=1`, `include_scattered_field_gradient=True`, `include_dipole_torque=True`, `field_gradient_step=1e-9` (Section 7) |
| switched off | `enable_relativistic_boost=False`, `enable_doppler_shifted_polarizability=False`, `enable_magnetoelectric_coupling=False`, no jitter, no spin (`initial_angular_velocity=[0,0,0]`), no locks |
| rigid body | mass and inertia of a uniform membrane, 100 nm thick, 3150 kg/m^3: mass = 2.474e-12 kg at R = 50 um, I = diag(m R^2/4, m R^2/4, m R^2/2) |
| time integration | `integrator="rk4"`, `dt=5e-6`, `dt_save=1e-4`, `simulation_time=0.05`, start displaced by 5 um along x and tilted by 0.5 deg about y, `auto_stop_sail_when_escaping=True` |
| stability | linear stiffnesses from `run_stiffness_point` (Section 18.1), unpolarized criterion (Section 5.7.1a), tolerance 1e-6; boundaries by `run_critical_bisection` with a tilt step of 0.05 deg |
| diagnostics jobs | `run_stiffness_point`, `run_disk_response_point`, `run_critical_bisection`, `run_tilt_force_scan` (Section 18) |

The defaults of `SimulationConfig` are generic test values, not these. In particular
`include_scattered_field_gradient` and `include_dipole_torque` default to `False`, and
`configs/optimized_disk_config.py` does not set them: the scripts of the manuscript set both to
`True`. That config file holds the thruster and base values (a 25 um sail in a 200 um beam,
linear polarization along y, placeholder d and theta); the scripts start from it and
override the sail radius, the beam radius, the mass and inertia, d, theta, the polarization
and the run settings with `config.with_updates(...)`.

---

## 0. Rules that hold everywhere

1. **SI units everywhere.** No CGS or Gaussian quantities inside the code. External sources
   in other units are converted where they are read (Section 5.4).
2. **Structure of arrays.** Per-particle data are parallel NumPy arrays of shape `(N, ...)`,
   never a list of objects (Section 9).
3. **B-convention.** The magnetic field is B [T], never H. The dipoles are
   `p = alpha_ee E + alpha_em B` [C m] and `m = alpha_me E + alpha_mm B` [A m^2].
4. **Radiation reaction is counted once.** It is part of the dynamic polarizability
   (Section 5.2, or already contained in the given numbers for the uniaxial models, Sections
   5.6 and 5.7). No self-field term is added in the coupled system (Section 6.4). The recoil
   force of Section 7.1 is a different, physical term and is not a second count.
5. **The 6N x 6N system is the cost.** Every algorithmic choice minimizes how often it is
   built and factorized (Section 6.5).
6. **Quaternions are scalar-last**, `[qx, qy, qz, qw]`, as in `scipy.spatial.transform`.
7. **The dipoles are solved in the sail's rest frame.** With `enable_relativistic_boost`
   the incident fields are Lorentz-boosted by the center-of-mass velocity before the solve
   and the forces transformed back (Section 6.6). The calculations of the manuscript are at
   v << c and switch the boost off.

Time dependence is `exp(-i omega t)`; all fields and dipoles are complex amplitudes and all
forces and torques are time averages.

---

## 1. Overview

A rigid disk of radius `sail_radius` carries thrusters on a square lattice of constant
`particle_spacing`. Each thruster is a point particle with an electric and a magnetic dipole
polarizability tensor. A thruster whose axis is tilted from the sail normal scatters the
beam asymmetrically and so receives a lateral force in addition to the axial radiation
pressure. The tilt is arranged azimuthally (every axis lies in the radial plane of its
lattice site), so the lateral forces cancel when the sail is centered and level, and a
displacement or a tilt of the sail leaves a net force and torque. Whether these restore the
equilibrium is the question the diagnostics of Section 18 and the time-domain runs answer.

The pipeline of one force evaluation is: lab-frame thruster positions and axes from the
rigid-body state (Section 3); incident field and its gradient at every thruster (Section 4);
polarizabilities (Section 5); coupled dipoles (Section 6); local fields, forces and torques
(Section 7). The rigid-body integration (Section 8) calls it four times per RK4 step.

---

## 2. Physical constants (`constants.py`)

```python
C0   = 2.99792458e8            # m/s
MU0  = 4e-7 * np.pi            # H/m
EPS0 = 1.0 / (MU0 * C0**2)     # F/m
Z0   = np.sqrt(MU0 / EPS0)     # ohm
HBAR = 1.054571817e-34         # J s
```

Defined once and imported everywhere.

---

## 3. Coordinate systems

- **Lab frame.** Right-handed; the beam propagates along +z.
- **Body frame.** Fixed to the sail; the sail lies in the body xy-plane with its normal along
  body z. The orientation quaternion `q` (scalar-last) rotates body vectors into the lab
  frame: `r_lab = quat_rotate(q, r_body) + r_com`. Thruster positions and axes are fixed in
  the body frame at initialization.
- **Sail rest frame.** The non-rotating inertial frame moving with the center-of-mass
  velocity. It only boosts and never rotates; the body frame only rotates and never boosts
  (Section 6.6). Spin is non-relativistic and is never part of a boost.

The angular velocity `omega_body` is in the body frame. A positive sail tilt about +y, as
used by the diagnostics, lowers the body x > 0 half of the sail.

### 3.1 Polarization

`config.field_angle` (radians) is the angle of a linear polarization in the xy-plane,

    E_hat = (cos a, sin a, 0),      B_hat = z_hat x E_hat = (-sin a, cos a, 0),

so 0 is E along x, B along y, and pi/2 is E along y, B along -x. The Gaussian envelope
depends on x^2 + y^2 only, so the angle turns the field directions and leaves the intensity
profile unchanged.

`config.polarization` selects the polarization state:

- `"linear"` (default): the real unit vector above.
- `"circular_left"` / `"circular_right"`: `E_hat = (e1 + i s e2)/sqrt(2)` with
  `e1 = (cos a, sin a, 0)`, `e2 = z_hat x e1` and s = +1 / -1; `B_hat = z_hat x E_hat` as for
  a real vector. Not used in the manuscript.
- `"unpolarized"`: an incoherent beam. Optical forces are quadratic in the field and the
  cross terms between two orthogonal polarizations average to zero, so the force and the
  torque are the **mean of two linear solves**, at `field_angle` and at `field_angle + pi/2`
  (`integrator._particle_pipeline`). The total force, the total torque and the per-thruster
  forces are averaged. The interaction matrix does not depend on the polarization, so both
  solves share one factorization. The dipoles returned and saved are those of the first
  polarization (`field_angle`); `fields.gaussian_beam_fields` called directly evaluates the
  beam as linear at `field_angle`.

The linear polarization is the only thing that distinguishes x from y: the lattice, the sail
and the azimuthal thruster arrangement are four-fold symmetric. Rotating the polarization by
90 deg therefore exchanges the roles of the two stability blocks of Section 5.7.1a. At a
`field_angle` that is not a multiple of 90 deg, and for circular polarization, the mirror
symmetries x -> -x and y -> -y are broken and the lateral force and torque no longer vanish
identically at the centered, level sail; `run_stiffness_point` then takes a reference solve
(Section 18.1).

---

## 4. Incident field (`fields.py`)

A monochromatic beam along +z with total power P = `beam_power`, radius w0 = `beam_waist`
(1/e^2 intensity radius) and wavenumber k = omega/c, centered on `beam_center` (the origin in
every calculation of the manuscript). The peak intensity of a Gaussian beam is I0 = 2P/(pi w0^2)
and I0 = eps0 c E0^2 / 2, so the on-axis amplitude is

    E0 = sqrt(4 P / (pi w0^2 eps0 c))        [V/m].

With r^2 = (x - x_beam)^2 + (y - y_beam)^2 the scalar amplitude u(r) is, for the two values
of `config.beam_model`:

**`"collimated_gaussian"` (used in the manuscript).** A plane-wave phase with a Gaussian envelope
of fixed radius:

    u = E0 exp(-r^2 / w0^2) exp(i k z).

No divergence, Gouy phase or wavefront curvature; `beam_waist_at(z)` returns w0 for every z.
This is the appropriate model when the sail is much smaller than the Rayleigh range and
stays near the focal plane.

**`"paraxial_gaussian"` (default of `SimulationConfig`).** The paraxial Gaussian beam focused
at z = 0:

    w(z)   = w0 sqrt(1 + (z/z_R)^2),          z_R = pi w0^2 / lambda,
    psi(z) = arctan(z / z_R),                  1/R(z) = z / (z^2 + z_R^2),
    u = E0 (w0 / w(z)) exp(-r^2 / w(z)^2) exp(i [k z - psi(z) + k r^2 / (2 R(z))]).

The factor w0/w(z) carries the whole z dependence of the amplitude, so the same power P
crosses every plane z = const.

The vector fields are `E = E_hat u` and `B = (z_hat x E_hat) u / c` with the polarization
vector of Section 3.1; E_z and B_z are neglected (paraxial approximation).

**Gradients.** `gaussian_beam_fields(pos, t, config, beam_center)` returns `E, B` of shape
`(N, 3)` and `grad_E, grad_B` of shape `(N, 3, 3)` with

    grad[n, i, j] = d(field_i)/d(x_j)   at thruster n,

by central differences with step `config.field_gradient_step` (1 nm). The transverse
gradients of the envelope are kept; they are what makes the gradient force of a displaced
sail.

### 4.1 Standing wave (not used in the manuscript)

`enable_standing_wave=True` superposes an identical counter-propagating beam on either beam
model. The backward beam is the forward solution evaluated at z -> -z, multiplied by
`exp(i standing_wave_phase)`, with the sign of its B reversed (B = k_hat x E / c with k_hat
reversed). At phase 0 an electric antinode (and a magnetic node) lies at z = 0;
`E_total = 2 E0 env cos(kz)` and `B_total,y = 2 i (E0 env / c) sin(kz)` for the collimated
model. Both beams have the same w(z), so `beam_waist_at` is unchanged.

---

## 5. Polarizability models (`polarizability.py`)

`get_dynamic_alpha_blocks(config, n_e, n_m, f_hat, omega, k)` returns the four `(N, 3, 3)`
blocks `alpha_ee, alpha_em, alpha_me, alpha_mm` in SI, B-convention, for
`config.polarizability_model`:

| model | particle | status |
|---|---|---|
| `"uniaxial_constant"` | axisymmetric particle given by four complex constants (Section 5.7) | used in the manuscript |
| `"si_huygens_disk"` | axisymmetric disk, three Lorentz oscillators (Section 5.6) | available, not used in the manuscript |
| `"srr_tensor"` | split-ring resonator, Sersic et al. (Sections 5.1-5.5) | available, not used in the manuscript |
| `"scalar"` | isotropic constants `default_alpha_*` (default of `SimulationConfig`) | available, not used in the manuscript |

### 5.1 Split-ring resonator: physical picture

A split ring has an electric dipole along its gap, unit vector n_e, and a magnetic dipole
along the ring normal, n_m, perpendicular to each other. Reference: Sersic, Tuambilangana,
Kampfrath and Koenderink, Phys. Rev. B 83, 245102 (2011).

### 5.2 Quasi-static tensor and radiation reaction

In the unit system of that reference (polarizabilities are volumes, |E|/|H| = 1), with the
ordering [p; m]:

    alpha_static = alpha(omega) [[ eta_E n_e n_e^T,       i eta_C n_e n_m^T ],
                                 [ -i eta_C n_m n_e^T,    eta_H n_m n_m^T   ]],
    alpha(omega) = omega_0^2 V / (omega_0^2 - omega^2 - i omega gamma).

The dynamic polarizability adds radiation damping,

    alpha_dynamic^-1 = alpha_static^-1 - (2/3) i k^3 I,

which is Eq. (13)/(26) of the reference and is what makes a lossless quasi-static
polarizability satisfy the optical theorem. It is independent of the Ohmic damping gamma;
both are needed. `apply_radiation_reaction` applies the correction in the volume unit system
(where it is dimensionally meaningful) and per eigenvalue, because the static tensor is
rank-deficient: zero eigenvalues stay zero. Without magneto-electric coupling the electric
and the magnetic 3 x 3 blocks are corrected separately; with it the 6 x 6 tensor is
corrected as one block. The "scalar" model goes through the same correction.

### 5.3 Fitted parameters of the reference (defaults of `srr_*`)

    srr_omega_0 = 2 pi 200e12 rad/s,  srr_gamma = 1.25e14 rad/s,  srr_volume = 1.2e-21 m^3,
    srr_eta_e = 0.7,  srr_eta_h = 0.3,  srr_eta_c = 0.4     (|eta_C| <= sqrt(eta_E eta_H)).

`_correct_eigenvalues` warns once when the (2/3) i k^3 term outweighs 1/alpha by more than
1e6, which indicates parameters that are off by orders of magnitude.

The scalar model's defaults are `default_alpha_ee = 1e-22` C m/(V/m) and
`default_alpha_mm = -1e-15` A m^2/T (different units; the sign of the magnetic one is
intentional), with `default_alpha_em = default_alpha_me = 0`.

### 5.4 Conversion of polarizability volumes to SI, B-convention

With the blocks A_EE, A_EH, A_HE, A_HH of a tensor in the volume unit system:

    alpha_ee = A_EE * 4 pi eps0            [C m / (V/m)]
    alpha_em = A_EH * 4 pi eps0 c          [C m / T]
    alpha_me = A_HE * 4 pi / (mu0 c)       [A m^2 / (V/m)]
    alpha_mm = A_HH * 4 pi / mu0           [A m^2 / T]

(`sersic_to_si`; `si_to_sersic_equivalent` is the exact inverse). These follow from
`H_reference = c B_SI` (unit vacuum impedance) and `p_SI = 4 pi eps0 p_reference`. The same
two diagonal factors convert the polarizability volumes of Section 5.7.1.

### 5.5 Thruster orientation on the sail (`particles.py`)

For a thruster at body-frame azimuth phi = atan2(y, x), with theta = `config.theta`:

    f_hat         = (sin theta cos phi,  sin theta sin phi,  cos theta)     particle axis
    tilt_basis    = (cos theta cos phi,  cos theta sin phi, -sin theta)
    azimuth_basis = (-sin phi, cos phi, 0)

The axis is tilted by theta from the sail normal in the radial plane: theta > 0 outward,
**theta < 0 toward the sail center** (the manuscript quotes the magnitude and tilts inward, so its
theta = 22 deg is `theta = radians(-22)` here).

`n_e` and `n_m` are orthogonal unit vectors perpendicular to the axis. The sail is divided
into twelve azimuthal sectors (the sign of sin(6 phi)); in one kind of sector
`n_e = -tilt_basis, n_m = azimuth_basis`, in the other `n_e = azimuth_basis,
n_m = -tilt_basis`. `init_particles` stores `f_hat = n_e x n_m`, which is `-f_hat` of the
formula above in the first kind of sector and `+f_hat` in the second. Only the SRR model
uses n_e and n_m individually. The uniaxial models depend on the axis only through
`f f^T`, so for them neither the sectors nor the sign of the stored axis has any effect:
every thruster is the same disk with its axis along the line given above.

The lattice is `(i d, j d, 0)` for all integers with `x^2 + y^2 <= sail_radius^2`, excluding
the site at the exact center, where the azimuth is undefined. `config.num_particles` is the
number of sites.

### 5.6 Si Huygens disk (available, not used in the manuscript)

A uniaxial tensor along `f_hat` (same assembly as Section 5.7) whose components are single
Lorentz oscillators, already in SI:

    alpha_c(omega) = A_c omega0_c^2 / (omega0_c^2 - omega^2 - i gamma_c omega)

for c = electric-perpendicular, magnetic-perpendicular and electric-parallel
(`huygens_*_A/_omega0/_gamma`); the magnetic-parallel component is zero. gamma is taken as
the total linewidth, so no (2/3) i k^3 correction is applied; this is an assumption of the
model, not a result of its reference (Bobylev, Smirnova and Gorlach, Phys. Rev. B 102,
115110 (2020), which establishes the tensor structure of a disk). The defaults describe a
disk of radius 196 nm and height 178 nm with the two in-plane resonances at 1064 nm.

### 5.7 Uniaxial constant model (used in the manuscript)

`polarizability_model="uniaxial_constant"`: an axisymmetric, non-chiral particle with
symmetry axis `f_hat`, described by four complex constants at the operating wavelength,

    alpha_ee = a_e_perp (I - f f^T) + a_e_par f f^T,
    alpha_mm = a_m_perp (I - f f^T) + a_m_par f f^T,
    alpha_em = alpha_me = 0

(`_uniaxial_alpha6`). "perp" is the response to a field in the plane perpendicular to the
axis, "par" to a field along it. The eigenvalues are {perp, perp, par} for any axis
direction; only the eigenvectors turn with the axis.

Config fields (SI, B-convention, real and imaginary parts as separate floats because the
config travels as JSON): `uniaxial_alpha_ee_perp_re/_im`, `uniaxial_alpha_ee_parallel_re/_im`
[C m/(V/m)], `uniaxial_alpha_mm_perp_re/_im`, `uniaxial_alpha_mm_parallel_re/_im` [A m^2/T].

Properties of the model:

- **No radiation-reaction correction is applied**; the constants are taken to include it
  (`get_dynamic_alpha_blocks` dispatches this model before `apply_radiation_reaction`).
- **No dispersion.** The constants are used at every frequency; with
  `enable_doppler_shifted_polarizability=True` the polarizability does not change.
- The tensor is built from a body-fixed vector only, so the matrix cache of Section 6.5 is
  valid.
- Both 3 x 3 blocks are invertible, so the scattered field can be read off the solved
  dipoles (Section 6.5).

#### 5.7.1 The thruster of the manuscript

Silicon disk, radius 165.5 nm, height 205 nm (volume 17.64e6 nm^3), at lambda0 = 1064 nm.
File names in this repository refer to it by the tag "h205d331" (height 205 nm, diameter
331 nm). Polarizability volumes in 10^6 nm^3:

| component | value | SI value |
|---|---|---|
| electric, perpendicular to the axis | 3.54 + 4.51i | (3.938781 + 5.018052i) e-31 C m/(V/m) |
| electric, along the axis | 3.29 + 2.08i | (3.660619 + 2.314312i) e-31 C m/(V/m) |
| magnetic, perpendicular to the axis | -3.05 + 5.61i | (-3.05 + 5.61i) e-14 A m^2/T |
| magnetic, along the axis | -2.89 + 1.42i | (-2.89 + 1.42i) e-14 A m^2/T |

The SI values are the volumes times 4 pi eps0 (electric) and 4 pi/mu0 = 1e7 (magnetic)
(Section 5.4). They are the defaults of the `uniaxial_*` fields in `config.py`;
`configs/optimized_disk_config.py` converts the table and asserts that the two agree.

Origin: the values are the dipole (l = 1) block of the disk's T-matrix, computed with an
axisymmetric finite-element method (Supplementary Note 1 of the manuscript) and rounded to three
significant figures. An independent full-wave COMSOL Multiphysics (Wave Optics Module)
calculation of the same disk agrees with them to 1-3% (5% for the in-plane magnetic
component).

Consistency check: all four satisfy the lossless optical-theorem bound

    Im(1 / alpha_volume) = -(2/3) k^3      at lambda = 1064 nm

to within 0.25% (ratios 0.9994, 1.0000, 1.0022, 0.9976), which is the rounding of the table.
Sitting on this bound shows that the values are volumes in the sense of Section 5.4, that
they belong to 1064 nm (with the wavenumber of 1550 nm they would miss it by a factor 3.09),
and that radiation damping is already included: a second correction would push them past
the bound. Re(alpha_e) > 0 and Re(alpha_m) < 0: the drive lies below the electric and above
the magnetic dipole resonance.

#### 5.7.1a Stability criterion: the two 2-DOF blocks and the unpolarized beam

At the centered, level sail the linearized lateral problem has four degrees of freedom. For a
beam that is mirror-symmetric under x -> -x and y -> -y it splits into two 2 x 2 blocks:

    (x, tilt about y):  k_dd = d(F_x/m)/dx       k_db = d(F_x/m)/d(tilt_y)
                        k_bd = d(tau_y/I_yy)/dx  k_bb = d(tau_y/I_yy)/d(tilt_y)
    (y, tilt about x):  k_yy = d(F_y/m)/dy       k_ya = d(F_y/m)/d(tilt_x)
                        k_ay = d(tau_x/I_xx)/dy  k_aa = d(tau_x/I_xx)/d(tilt_x)

The stability measure of a block K is the largest real part of the eigenvalues of the
first-order system `[[0, I], [K, 0]]` divided by the largest eigenvalue magnitude. Without
damping the eigenvalues come in pairs +-sqrt(mu), mu an eigenvalue of K, so the block is
stable (bounded oscillation) exactly when both mu are real and negative, i.e. when the
measure is zero up to rounding; the code uses the tolerance 1e-6.

For a linearly polarized beam the two blocks are **not equivalent** (the polarization
distinguishes x from y), so the sail is stable only where both are
(`max_real_both`); with coupling the two stable regions can differ widely. A stability
verdict concerns the equilibrium only and does not give the size of the basin: a
time-domain run must start inside it.

**Unpolarized beam (the criterion of the manuscript).** The response is the mean of the responses
to E along x and E along y. The 90-degree rotation that exchanges the two polarizations maps
(x, tilt_y) onto (y, -tilt_x), so with the eight stiffnesses measured for one linear
polarization along x or along y (the expression is the same for both) the block of the
unpolarized beam is

    K_unpol = [[ (k_dd + k_yy)/2,  (k_db - k_ya)/2 ],
               [ (k_bd - k_ay)/2,  (k_bb + k_aa)/2 ]],

and its (y, tilt_x) block is identical by the four-fold symmetry
(`diagnostics_runner._bisection_measure`, criterion `"unpolarized"`). The same stiffnesses
follow from one `run_stiffness_point` with `polarization="unpolarized"`, whose (x, tilt_y)
block is this mean directly.

The areal mass density of the membrane does not affect a verdict: k_dd, k_db scale as
1/mass and k_bd, k_bb as 1/I with I = mass R^2/4, so it cancels from the signs that decide
stability. Only the sail radius enters; the density sets the time scale.

---

## 6. Coupled dipole approximation (`cda_solver.py`)

Formulation after Chaumet and Rahmani, J. Quant. Spectrosc. Radiat. Transf. 110, 22 (2009),
with electric and magnetic dipoles, in SI.

### 6.1 System of equations

    [p_i; m_i] = alpha_i ( [E_inc(r_i); B_inc(r_i)] + sum_{j != i} G6(r_i - r_j) [p_j; m_j] ),

a linear system `M d = b` with `d = [p_1, m_1, ..., p_N, m_N]` (6N complex),
`b_i = alpha_i [E_inc; B_inc]_i`, `M_ii = I_6`, `M_ij = -alpha_i G6_ij`. alpha_i is the 6 x 6
B-convention tensor of Section 5 in the lab frame. With `enable_particle_coupling=False`
the off-diagonal blocks are dropped: `d_i = alpha_i [E_inc; B_inc]_i`, no linear solve, and
no scattered field anywhere downstream.

### 6.2 Free-space Green's tensors

For r = r_i - r_j, R = |r|, r_hat = r/R and g = exp(ikR)/(4 pi R)
(`compute_green_functions`):

    G_EE    = g [ k^2 (I - r_hat r_hat^T) + (i k / R - 1/R^2)(I - 3 r_hat r_hat^T) ]
    G_cross = (k^2 + i k / R) g [r_hat x]

`[r_hat x]` is the matrix of the cross product. These agree with Eqs. (3), (5), (6) of
Sersic et al. and with the fields of an oscillating point dipole derived from the retarded
vector potential.

### 6.3 Scattered fields (`_assemble_g6`)

    E from p:   (1/eps0) G_EE p        E from m:  -mu0 c G_cross m
    B from p:   mu0 c G_cross p        B from m:   mu0 G_EE m

The structure is symmetric under the electric-magnetic duality p <-> m, E <-> B,
eps0 <-> 1/mu0, which is a quick check on any change to these prefactors.

`cda_field_regime` restricts the tensors: `"near_field_only"` drops the k^2 terms,
`"far_field_only"` keeps only them; `"full"` (default, used in the manuscript) keeps everything.

`compute_green_functions(pos, omega, regime, pos_obs)` also evaluates the tensors at
observation points different from the sources (far-field patterns, field maps); there is
then no self term.

### 6.4 Self term

The i = j term is excluded from the sum (set to zero in the tensors). The particle's own
radiation reaction is part of its polarizability (Rule 4).

### 6.5 Cost and the matrix cache

The dense solve is O((6N)^3). With `enable_cda_matrix_precomputation=True` the matrix is
factorized once per run (`build_cda_matrix_cache` -> `CDAMatrixCache`). Every ingredient of
M is built from vectors that rotate rigidly with the sail, so at orientation q

    M(q) = Rot(q) M_body Rot(q)^T,     Rot(q) = blkdiag(R(q), R(q), ...),

and `M(q) d = b` is `M_body (Rot^T d) = Rot^T b`: one LU factorization of `M_body`
(`scipy.linalg.lu_factor`; no explicit inverse is formed), then two O(N) rotations and one
O((6N)^2) back-substitution per solve. Translating the sail does not change the matrix
either. `CDAMatrixCache.solve(b)` accepts `b` of shape `(6N,)` or `(6N, K)`. The cache also
holds the body-frame Green's operator as a flat `(6N, 6N)` matrix (`g6_flat`) and, with
`include_scattered_field_gradient`, the three gradient operators of Section 7.3
(`grad_flat`, shape `(3, 6N, 6N)`). `g6_flat` and `grad_flat` depend only on the positions
and omega and can be passed in to share them between caches that differ in the thruster
orientation.

Validity: the polarizability must be a fixed function of the body-frame orientation. With
`enable_doppler_shifted_polarizability=True` it is not, and `integrator._particle_pipeline`
then ignores any cache and solves directly at every evaluation.

**Scattered field from the dipoles.** The CDA equations give
`scat_i = alpha_i^-1 d_i - inc_i`. `total_fields(..., alpha_blocks=...)` uses this O(N)
route when it is safe: no magneto-electric coupling and both 3 x 3 blocks with condition
number below 1e8, which holds for the "uniaxial_constant" and "scalar" models. Otherwise it
applies the Green's operator.

**Conditioning.** At lattice constants of the order of the wavelength the system is severely
ill-conditioned (condition numbers of 1e15 to 1e18 were measured at a few hundred
thrusters). Cached and uncached solves are both backward-stable (relative residuals of
order 1e-14) and can still differ in the sixth significant figure of a force. That is the
conditioning of the problem, not an approximation of the cache; results should not be read
to more digits.

`build_cda_matrix_cache` takes an optional `progress_callback(stage)`; `simulator.py`
reports these stages with `step = 0` before the time loop starts.

### 6.6 Lorentz-boosted solve (`relativity.py`; not used in the manuscript)

With `enable_relativistic_boost=True`, for v = v_com, gamma = 1/sqrt(1 - v^2/c^2):

1. The incident fields at each thruster are transformed to the frame moving with v,

       E' = gamma (E + v x B) - (gamma - 1)(v_hat . E) v_hat
       B' = gamma (B - v x E / c^2) - (gamma - 1)(v_hat . B) v_hat,

   and the same linear map is applied to each column of the gradients.
2. The dipoles, local fields and forces are computed with the primed fields and the
   lab-frame geometry.
3. The forces are transformed back: the component along v unchanged, the perpendicular
   components divided by gamma.

At v = 0 all three steps are the identity. Approximations: one velocity for the whole sail
at one lab time, and the spin velocity not included in the boost. `include_dipole_torque`
is not implemented together with the boost (`NotImplementedError`).

`doppler_shifted_omega` is separate: with `enable_doppler_shifted_polarizability` each
thruster's polarizability is evaluated at `omega (1 - v_particle . k_hat / c)`, with the
thruster's full velocity (center of mass plus spin).

### 6.7 Local-periodic approximation (not part of this repository)

`run_stiffness_point(method="lpa")`, `run_lpa_tilt_force_scan` and the helpers `_lpa_*` of
`diagnostics_runner.py` call a module `periodic_cda` (Ewald lattice sums of an infinite
array) that is not shipped. These code paths import it only when called; nothing in the
manuscript uses them.

---

## 7. Forces and torques (`forces.py`, `integrator._particle_pipeline_one`)

All quantities are time averages over the optical cycle, from complex amplitudes.

### 7.1 Recoil force

    F_rad = -(mu0 omega^4 / (12 pi c^3)) Re(p x m*)

the momentum carried away by the interference of the electric and the magnetic dipole
radiation of one thruster. It is multiplied by `config.recoil_gamma` (0 by default; 1 in the
manuscript).

### 7.2 Force in the local field

    F_ext = (1/2) Re[ (p . grad) E* + (m . grad) B* + p_dot x B* - (1/c^2) m_dot x E* ],
    p_dot = -i omega p,   m_dot = -i omega m,

with `((p . grad) E*)_i = sum_j p_j dE*_i/dx_j`, i.e. `conj(grad_E) @ p` in the layout
`grad[i, j] = dE_i/dx_j`. E and B in the last two terms are the local fields of Section 7.3.
The force on thruster n is `F_n = recoil_gamma F_rad,n + F_ext,n` (`compute_forces`).

### 7.3 Local field and its gradient (`total_fields`)

    E_loc(r_i) = E_inc(r_i) + sum_{j != i} E_scattered by j (r_i),     same for B,

the scattered part from the solved dipoles (Section 6.5). The gradient in `F_ext` is
controlled by `config.include_scattered_field_gradient`:

- `False` (default): the gradient of the incident field only. This omits the force that the
  gradient of the field rescattered by the other thrusters exerts, and is adequate only for
  weak coupling.
- `True` (used in the manuscript): the gradient of the full local field, incident plus
  rescattered. The gradient terms then use the same field as the p_dot x B* and m_dot x E*
  terms, and `F_ext` is the complete dipole force in the local field.

The rescattered gradient is computed by `scattered_field_gradient`: three operators D_b,
b = x, y, z, with `(D_b d)_i` the derivative along b of the [E; B] that all other dipoles
produce at thruster i, obtained by central differences of the Green's tensors in the
observation point (step 0.2 nm, sources fixed, own field excluded; `green_gradient_flat`).
With a matrix cache the body-frame operators are built once (memory 3 x (6N)^2 complex
numbers) and each evaluation rotates the dipoles into the body frame, applies them and
rotates the resulting tensor back, `grad_lab = R grad_body R^T`. Without a cache they are
rebuilt from the lab-frame positions at every call. With coupling off there is no
rescattered field and the flag has no effect.

### 7.4 Total force and torque on the sail

    F_total = sum_n F_n,        tau_total = sum_n (r_n - r_com) x F_n      (lab frame).

### 7.5 Torque on the dipoles themselves (`dipole_torque`)

Controlled by `config.include_dipole_torque`:

- `False` (default): the torque of Section 7.4 only (the moments of the forces).
- `True` (used in the manuscript): the torque that the field exerts on each dipole is added,

      tau_n = (1/2) Re(p x E_loc* + m x B_loc*)
              + (k^3 / (12 pi eps0)) Im(p x p*) + (mu0 k^3 / (12 pi)) Im(m x m*),

  summed over the thrusters. E_loc, B_loc are the local fields of Section 7.3 (own field
  excluded). The last two terms are `(1/2) Re(p x E_self*)` and `(1/2) Re(m x B_self*)` with
  the radiation-reaction self fields `E_self = i k^3 p/(6 pi eps0)` and
  `B_self = i mu0 k^3 m/(6 pi)`: the angular momentum carried away by the dipole's own
  radiation, zero for a linearly oscillating dipole. An anisotropic particle whose dipole is
  not parallel to the field receives this torque even where the net force vanishes, and it
  is transmitted rigidly to the sail.

Restrictions: not implemented with `enable_relativistic_boost`; and
`integrator.compute_diagnostics_batched_fixed_orientation` (the vectorized grid evaluation
used by the force-field and streamline jobs, Section 18.5) supports neither this flag nor
`include_scattered_field_gradient`.

With `polarization="unpolarized"`, Sections 7.1-7.5 are evaluated for each of the two linear
polarizations and the forces and torques averaged (Section 3.1).

---

## 8. Rigid-body dynamics (`integrator.py`)

### 8.1 State

`state = [r_com (3), v_com (3), q (4), omega_body (3)]`, 13 numbers, SI (`pack`, `unpack`).

### 8.2 Equations of motion

    d r_com / dt = v_com,                 d v_com / dt = F_total / mass,
    d q / dt = (1/2) q (x) [omega_body, 0]              (quaternion product, scalar last),
    I d omega_body / dt = tau_body - omega_body x (I omega_body),
    tau_body = quat_rotate_inverse(q, tau_total).

`I = config.moment_of_inertia` is a 3 x 3 symmetric positive-definite matrix in the body
frame (validated in `SimulationConfig`). The quaternion is renormalized after every step.
`lock_translation` and `lock_rotation` zero the corresponding derivatives; `lock_spin_axis`
zeroes the x and y components of `omega_body` after every step.

### 8.3 Integrators

`config.integrator`: `"rk4"` (default, used in the manuscript; four force evaluations per step),
`"euler"`, `"leapfrog"` (kick-drift-kick, two evaluations). `state_derivative` is a pure
function of the state. `compute_diagnostics(t, state, config, particles, beam_center,
matrix_cache)` runs the pipeline once and returns `F_total`, `tau_total`, `p`, `m`,
`F_particle`, `r_particle_lab`; it is what the simulator records and what the diagnostics
jobs call.

---

## 9. Data layout

`particles.init_particles(config)` returns a dict of parallel arrays: `pos_body (N,3)`,
`n_e (N,3)`, `n_m (N,3)`, `f_hat (N,3)` (body frame), and the scalar-model constants
`alpha_ee, alpha_mm, alpha_em, alpha_me (N,)`. All physics functions take and return arrays
over the N thrusters: positions and fields `(N,3)`, gradients `(N,3,3)`, polarizability
blocks `(N,3,3)`. The 6N vectors of the linear system are particle-major, row `6i + c` with
c = 0..2 electric and 3..5 magnetic.

---

## 10. Configuration (`config.py`)

`SimulationConfig` is a frozen dataclass; `config.with_updates(**kwargs)` returns a modified
copy and re-validates it. `config.to_json_dict()` gives a JSON-serializable dict (arrays as
lists, plus the derived `omega`); the command-line programs and the job server rebuild a
config from such a dict (ignoring `omega` and `num_particles`).

| field | default | meaning |
|---|---|---|
| `beam_waist` | 20e-6 | m, 1/e^2 intensity radius w0 |
| `beam_power` | 5.0 | W |
| `wavelength` | 1.55e-6 | m; `config.omega = 2 pi c / wavelength` |
| `beam_model` | `"paraxial_gaussian"` | or `"collimated_gaussian"` (Section 4) |
| `field_angle` | 0.0 | rad, linear polarization angle (Section 3.1) |
| `polarization` | `"linear"` | `"circular_left"`, `"circular_right"`, `"unpolarized"` (Section 3.1) |
| `enable_standing_wave`, `standing_wave_phase` | False, 0.0 | Section 4.1 |
| `simulation_time`, `dt` | 0.05, 1e-4 | s |
| `integrator` | `"rk4"` | Section 8.3 |
| `dt_save` | None | s, recording interval; None = every step (Section 11) |
| `particle_spacing` | 1.55e-6 | m, lattice constant d |
| `sail_radius` | 10e-6 | m |
| `geometry` | `"disk"` | the only supported value |
| `mass` | 1e-4 | kg |
| `moment_of_inertia` | diag(1e-11, 1e-11, 2e-11) | kg m^2, (3,3), body frame |
| `initial_position` | [2e-6, 3.4e-6, 0] | m, lab frame |
| `initial_velocity` | [0, 0, 0] | m/s |
| `initial_orientation_quat` | [0, 0, 0, 1] | scalar-last |
| `initial_angular_velocity` | [0, 0, 1500] | rad/s, body frame |
| `default_alpha_ee/mm/em/me` | 1e-22, -1e-15, 0, 0 | scalar model (Section 5.3) |
| `field_gradient_step` | 1e-9 | m (Section 4) |
| `recoil_gamma` | 0.0 | factor on the recoil force (Section 7.1) |
| `theta` | 0.4 | rad, thruster tilt (Section 5.5) |
| `polarizability_model` | `"scalar"` | Section 5 |
| `include_scattered_field_gradient` | False | Section 7.3 |
| `include_dipole_torque` | False | Section 7.5 |
| `srr_*`, `huygens_*`, `uniaxial_*` | | Sections 5.3, 5.6, 5.7 |
| flags, jitter, `random_seed` | | Section 10.1 |
| `escape_beam_*`, `auto_stop_sail_when_escaping` | 3.0, 0.8, False | Section 10.2 |

The defaults are generic test values, not the manuscript's; see the table at the top.
Validation at construction: positive or non-negative ranges of the physical fields, finite
polarizabilities, `dt_save >= dt`, a (3,3) symmetric positive-definite inertia, a non-zero
quaternion, and the allowed values of the string fields.

### 10.1 Flags

1. `enable_particle_coupling` (True): False drops all interaction between thrusters
   (Section 6.1): independent dipoles, no scattered field.
2. `enable_relativistic_boost` (True): Section 6.6. False solves with the lab-frame fields.
3. `enable_magnetoelectric_coupling` (False): enables the cross terms of the "scalar" and
   "srr_tensor" models. No effect on the uniaxial models.
4. `lock_rotation` (False): orientation and angular velocity held at their initial values.
5. `lock_translation` (False): position and velocity held at their initial values.
6. `lock_spin_axis` (False): x and y components of `omega_body` zeroed after every step.
7. `polarizability_model`: Section 5.
8. `enable_doppler_shifted_polarizability` (False): each thruster's polarizability is
   evaluated at its Doppler-shifted frequency (Section 6.6). Disables the matrix cache. No
   effect on "uniaxial_constant".
9. `cda_field_regime` ("full"): Section 6.3.
10. `beam_pointing_jitter_std` (0, m): random walk of the beam center, one normal step of
    this standard deviation per time step.
11. `position_jitter_std` (0, m): random in-plane displacement of each lattice site, drawn
    once at initialization.
12. `orientation_jitter_std` (0, rad): random rotation of each thruster's (n_e, n_m) pair
    about its own axis, drawn once at initialization.
13. `random_seed` (None): seed of the generators above; None draws fresh entropy.
14. `enable_cda_matrix_precomputation` (False): Section 6.5. Ignored when flag 8 is on.

### 10.2 Beam-escape detection

At every step the simulator computes `ratio = |r_com,xy - beam_center| / w(z_com)`. The
progress events carry `beam_escape_ratio` and `beam_escaped`; the latter turns on above
`escape_beam_threshold_waists` and off again below
`escape_beam_threshold_waists * escape_beam_hysteresis_ratio`. This only reports. With
`auto_stop_sail_when_escaping=True` the run also ends, gracefully (Section 16.2), once
`|r_com,xy - beam_center| > 10 * beam_waist + sail_radius`.

---

## 11. Output of a time-domain run (`storage.py`, `simulator.py`)

`simulator.run_simulation(config, output_path, job_dir=None, dt_save=None,
simulation_name="")` integrates `round(simulation_time / dt)` steps and records every
`round(dt_save / dt)`-th step (an explicit `dt_save` argument overrides the config field;
None records every step). The first record is taken after the first recording interval, at
t = dt_save; **the initial state is not recorded**. A run that stops early leaves a valid
file with fewer records.

HDF5 layout (T records, N thrusters):

```
metadata/config_json          JSON string of config.to_json_dict()
metadata/dt_sim               s
metadata/dt_save              s
metadata/n_particles
metadata/creation_timestamp   ISO 8601, UTC
metadata/simulation_name
time/t                        (T,)       s
sail_state/r_com              (T, 3)     m
sail_state/v_com              (T, 3)     m/s
sail_state/q                  (T, 4)     scalar-last
sail_state/omega_body         (T, 3)     rad/s, body frame
forces/F_total                (T, 3)     N, lab frame
forces/tau_total              (T, 3)     N m, lab frame, about the center of mass
forces/F_particle             (T, N, 3)  N, lab frame              (gzip)
forces/energy_kinetic         (0,)       created but not written (see below)
dipoles/p_real, p_imag        (T, N, 3)  C m, lab frame            (gzip)
dipoles/m_real, m_imag        (T, N, 3)  A m^2, lab frame          (gzip)
particles/pos_body            (N, 3)     m, body frame
particles/n_e, n_m            (N, 3)     body frame
field/extinction_cross_section (T,)      m^2
```

Notes:

- With `polarization="unpolarized"`, `F_total`, `tau_total` and `F_particle` are the
  averages over the two polarizations; the dipoles and the extinction cross-section are
  those of the first polarization (`field_angle`).
- `tau_total` includes the dipole torque of Section 7.5 when that flag is on.
- `forces/energy_kinetic` exists for compatibility of the layout but the writer does not
  fill it; it has length 0. The kinetic energy follows from the saved state:
  `mass |v_com|^2 / 2 + omega_body . (I omega_body) / 2`.
- Extinction cross-section:
  `sigma_ext = (k / (eps0 |E0|^2)) sum_i [Im(p_i . E_inc,i*) + Im(m_i . B_inc,i*)]`,
  with |E0|^2 the squared incident amplitude at the origin.
- A text copy of the config, with `num_particles` added, is written next to the output as
  `<output name without extension>.config.json`.
- `storage.load_simulation(path)` returns a dict of arrays (`t`, `r_com`, `v_com`, `q`,
  `omega_body`, `F_total`, `tau_total`, `F_particle`, complex `p` and `m`, `pos_body`,
  `n_e`, `n_m`, `extinction_cross_section`, and the metadata).
- The per-thruster arrays dominate the size, T x N x 15 numbers, which is the reason to
  choose `dt_save` larger than `dt`.

Diagnostics jobs write JSON instead (Section 18).

---

## 12. Graphical interface

Not part of this repository. The command-line programs and the Python API of this folder are
the whole interface.

## 13. Compute hardware

Nothing in the code depends on particular hardware. The dense solve needs memory for a few
(6N)^2 complex matrices (five with the gradient operators of Section 7.3) and a threaded
BLAS/LAPACK; software versions are listed in `requirements.txt` at the repository root.

---

## 14. Files of this folder

| file | content |
|---|---|
| `constants.py` | physical constants (Section 2) |
| `config.py` | `SimulationConfig` (Section 10) |
| `configs/optimized_disk_config.py` | the thruster of the manuscript and base beam/sail values (Section 5.7.1) |
| `particles.py` | lattice positions and thruster orientations (Section 5.5) |
| `fields.py` | incident beam and its gradient (Section 4) |
| `polarizability.py` | polarizability models (Section 5) |
| `cda_solver.py` | Green's tensors, coupled-dipole solve, matrix cache, scattered fields and gradients (Sections 6, 7.3) |
| `forces.py` | forces and torques (Section 7) |
| `relativity.py` | field boost, force transformation, Doppler shift (Section 6.6) |
| `quaternion.py` | scalar-last quaternion helpers |
| `integrator.py` | physics pipeline, rigid-body equations, integrators (Section 8) |
| `simulator.py` | time-domain run, progress reporting, command line (Sections 11, 16.2) |
| `storage.py` | HDF5 writer and reader (Section 11) |
| `diagnostics_runner.py` | diagnostics jobs and their command line (Section 18) |
| `connection.py` | client of the job runner: remote server or local subprocess (Section 16) |
| `server/api.py`, `server/job_manager.py` | optional job server (Section 16) |
| `server_config.example.py` | template of the server settings (Section 16.5) |

---

## 15. Pitfalls

1. Green's-function prefactors: formulas in CGS sources must not be copied into the SI code;
   Sections 6.2-6.3 are the reference.
2. A polarizability that multiplies H is not one that multiplies B; the magnetic conversion
   factor is 4 pi/mu0 = 1e7 (Section 5.4).
3. Radiation reaction is counted once (Rule 4). The recoil force of Section 7.1 is not a
   second count.
4. Gradient layout: `grad[i, j] = dE_i/dx_j`, and `(p . grad) E = grad @ p`.
5. Quaternions are scalar-last everywhere; convert at the boundary of any library that uses
   scalar-first.
6. The inertia tensor and Euler's equations are in the body frame; a lab-frame torque is
   rotated into it first.
7. The motion is essentially undamped: Doppler damping is many orders of magnitude too weak
   to matter on the simulated time scales, and it is absent altogether for the
   "uniaxial_constant" model.
8. At lattice constants near the wavelength the interaction is strong and the linear system
   ill-conditioned (Section 6.5); small relative differences between solution routes are
   expected.
9. With the paraxial beam model the Gouy phase and the wavefront curvature contribute to the
   gradients; the full complex field is differentiated, not the intensity envelope.
10. `recoil_gamma` defaults to 0; the complete force needs 1.
11. Forces do not transform like fields: back to the lab frame the component along v is
    unchanged and the perpendicular ones are divided by gamma (Section 6.6).
12. The boost uses the center-of-mass velocity only, never the spin.
13. The number of records T of an output file is the shape of its datasets, not
    `simulation_time / dt_save`: a run can end early (Sections 10.2, 16.2).
14. A stability verdict needs both blocks, or the unpolarized block, of Section 5.7.1a, and
    a tilt step small compared with lambda/R (Section 18.1).

---

## 16. Job runner and server

Optional. Every calculation can be run directly (Python call or command line). The job
runner exists to run many calculations on a larger machine, to follow their progress and to
fetch the results.

### 16.1 Overview

A job is one subprocess: `simulator.py` (kind `"simulation"`) or `diagnostics_runner.py`
(any diagnostics kind, Section 18). `server/job_manager.JobManager` starts jobs and tracks
them in a jobs directory. Two front ends give the same Python interface:

- `connection.LocalConnection` runs the job manager in the calling process: jobs are local
  subprocesses.
- `connection.ServerConnection` talks over an SSH tunnel to `server/api.py`, a FastAPI
  application running on the compute machine, which wraps the same job manager. Jobs survive
  a disconnect of the client; a client can reconnect and list them.

A calling script does not need to know which of the two it has.

### 16.2 Server side

Start the server in this folder on the compute machine:

    uvicorn server.api:app --host 0.0.0.0 --port 8765 --workers 1

(see Section 16.9 on who may reach that port).

Endpoints:

| endpoint | function |
|---|---|
| `GET /status` | `{"status": "ok", "hostname": ...}` |
| `POST /prepare` | thruster layout of a config (positions, axes), no solve |
| `POST /submit` | body `{config, name?, env?, kind?, params?, submitted_by?}`; starts a job, returns `{"job_id": ...}`. `kind` defaults to `"simulation"`; `params` are the kind's parameters; `env` are extra environment variables of the subprocess |
| `GET /status/{id}` | status of one job |
| `GET /jobs`, `GET /jobs_with_sizes` | all jobs; the second adds the size on disk |
| `GET /progress/{id}` | server-sent events: the job's progress lines, then one terminal event |
| `GET /download/{id}` | the HDF5 output of a simulation |
| `GET /diagnostic_result/{id}` | the JSON result of a diagnostics job |
| `POST /finish_early/{id}` | ask a simulation to stop after the current step and save |
| `DELETE /cancel/{id}` | terminate the job |
| `DELETE /jobs/{id}?force=` | delete the job's directory; refused for a running job unless `force=true` |

Job directory `<jobs_dir>/<job_id>/`: `status.json` (`status`, `start_time`, `end_time`,
`error`, `name`, `kind`, `submitted_by`, and `output_path` once done), `progress.jsonl`, and
`output.h5` or `result.json`.
`jobs_dir` is the constructor argument, else the environment variable `LIGHTSAIL_JOBS_DIR`,
else `jobs/` in this folder. Job output can be large; put the directory on a volume with
enough space, and delete finished jobs.

Status values: `running`, `done`, `failed` (with the error text), `cancelled`; `unknown` for
an unreadable `status.json`. `status.json` is written atomically (temporary file and
rename). A `running` status found after a server restart may be stale: the processes of the
previous server instance are not tracked.

Progress protocol: a job prints one JSON object per line on standard output. The simulator
prints `{"stage", "step", "total", "pct", "eta_s", "beam_escape_ratio", "beam_escaped"}`,
a diagnostics job `{"stage", "step", "total", "pct"}`, and both end with
`{"status": "done", "output_path", "duration_s"}`. The job manager copies the lines to
`progress.jsonl`. A job whose process exits with a non-zero code without the final line
is marked `failed`, with the end of its standard error as `error`; the progress stream of a
job that ended without a final line closes with a synthesized
`{"status": ..., "error": ...}` event.

Graceful stop: `finish_early` creates `stop_requested.flag` in the job directory. The
simulator checks for it after every step, stops, and closes a valid output file with the
records taken so far; the status is `done`. The automatic stop of Section 10.2 takes the
same path. `cancel` terminates the process; the status is `cancelled` and the output may be
incomplete.

### 16.3 Client side (`connection.py`)

```python
ServerConnection(host, user, port=8765, key_path=None, remote_port=None)
LocalConnection(jobs_dir=None)
```

`port` is the local end of the tunnel and `remote_port` (default: the same) the port of the
server. `jobs_dir` of `LocalConnection` must be an absolute path (the jobs run with this
folder as working directory); the default is described in Section 16.2. Methods of both classes:

| method | function |
|---|---|
| `connect(timeout) -> bool` | open the tunnel (`ssh -N -L port:localhost:remote_port user@host`) and wait for `/status`; returns False if the server is not reached. `LocalConnection` returns True |
| `prepare(config_dict) -> dict` | thruster layout |
| `submit(config_dict, name="", env=None) -> job_id` | time-domain simulation |
| `submit_diagnostic(kind, config_dict, params=None, env=None) -> job_id` | diagnostics job |
| `stream_progress(job_id, callback)` | blocks until the job ends, calling `callback(event)` |
| `get_job_status(job_id)`, `list_jobs()`, `list_jobs_with_sizes()` | status |
| `get_diagnostic_result(job_id) -> dict` | JSON result; decode with `diagnostics_runner.from_jsonable` |
| `download(job_id, local_path, progress_callback=None)` | fetch `output.h5`; the size is checked against the announced length and a partial file removed |
| `finish_early(job_id)`, `cancel(job_id)`, `delete_job(job_id, force=False)` | Section 16.2 |
| `close()` | close the tunnel |

After connecting, `ServerConnection` compares the host name reported by `/status` with the
requested host and raises if they differ, which catches a tunnel port already taken by a
tunnel to another machine. Every server used at the same time needs its own local port.

Each submission carries the local operating-system user name (`submitted_by`), stored in
`status.json`, so that jobs of different people using one server account can be told apart.

### 16.4 Sequence of a remote job

1. `conn.connect()`.
2. `job = conn.submit(cfg.to_json_dict())` or
   `conn.submit_diagnostic(kind, cfg.to_json_dict(), params)`.
3. `conn.stream_progress(job, callback)` until the terminal event; or poll
   `conn.get_job_status(job)`.
4. `conn.download(job, path)` or `from_jsonable(conn.get_diagnostic_result(job))`.
5. `conn.delete_job(job)`.

### 16.5 Server settings (`server_config.py`)

Scripts that use a remote server read its address from a module `server_config` in this
folder, which is specific to an installation and not part of the repository. Create it from
`server_config.example.py`. It defines a dataclass `ServerConfig(host, user, ssh_key,
local_port, remote_port, jobs_dir, cores)` and the instances `CPU_SERVER` and `GPU_SERVER`.
No module of this folder imports it.

### 16.6 Local mode

`LocalConnection` needs neither a server nor `server_config.py` nor the FastAPI packages. It
runs the same subprocesses with the same progress protocol and file layout on the local
machine.

### 16.7 Packages

Physics: numpy, scipy, h5py. `connection.py` (both classes; it imports `requests` when
loaded): requests. Server: fastapi, uvicorn. Versions in `requirements.txt` at the repository root.

### 16.8 Starting the server

Copy this folder to the compute machine, install the packages of Section 16.7, and start
uvicorn as in Section 16.2 in a session that outlives the login (for example with `nohup` or
a terminal multiplexer). Set `LIGHTSAIL_JOBS_DIR` in the environment of that process if the
job output should not go to `jobs/` in this folder.

### 16.9 Security

The server has no authentication of its own. Block its port in the firewall of the compute
machine (or bind uvicorn to the loopback interface) and reach it only through the SSH
tunnel, which authenticates the account. Do not expose the port to a network.

### 16.10 Updating the code on the server

The server and every job it starts use the copy of this folder on the compute machine. After
changing any module, update that copy and restart the server process, or jobs run the old
code (a job kind added locally does not exist there). Each compute machine has its own copy.

### 16.11 Several jobs at once; parameter scans

The server starts every submitted job immediately. A client that runs K jobs concurrently
should limit the BLAS threads of each to about (physical cores)/K through the `env` argument
of `submit` / `submit_diagnostic`,

    env = {"OMP_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "MKL_NUM_THREADS": n}   (strings),

or the jobs compete for the same cores. There is no separate scan tool: a scan is a loop
over configs. A simple and sufficient pattern is a thread pool on the client in which every
worker submits one job, blocks in `stream_progress`, fetches the result and deletes the job;
a single SSH tunnel carries about ten such connections. Before parallelizing, reduce the
work: quantities that share an interaction matrix should share one factorization (several
polarizations, displaced and tilted states of one sail, a whole tilt scan; Sections 6.5 and
18).

---

## 17. Verification

The automated tests of the development version are not part of this repository. The checks
below are the ones the documented formulas rest on; each can be repeated with the shipped
modules.

1. Optical theorem for one particle: the extinction of Section 11 is not smaller than the
   scattered power for any polarizability model, and the four polarizabilities of the
   thruster sit on the lossless bound (Section 5.7.1).
2. Power counting of the Green's tensors: the field of one dipole falls as 1/R^3 at
   R << lambda/(2 pi) and as 1/R at R >> lambda, with the Larmor coefficient.
3. The coupled solve through a matrix cache against the direct solve at a displaced and
   tilted state: agreement to the conditioning of the system (Section 6.5; about 1e-10 in the
   force and 1e-8 in the torque for a sail of 44 thrusters with both force flags on).
4. The scattered field read off the dipoles against the Green's-operator product, and the
   gradient operators against the analytic gradient of the dipole fields.
5. Polarization: |E| unchanged, E perpendicular to B and |E|/|B| = c at any `field_angle`;
   the stiffnesses of the two blocks exchange between `field_angle` 0 and 90 deg, as
   k_dd(90) = k_yy(0), k_db(90) = -k_ya(0), and so on, to the accuracy of the finite
   differences.
6. Unpolarized beam: the force and torque with `polarization="unpolarized"` equal the mean
   of the two linear results identically, and the stiffness block equals the combination of
   Section 5.7.1a formed from one linear polarization (to about 1e-6 relative).
7. The boost reduces to the identity at v = 0 and transforms forces with the 1/gamma
   asymmetry of Section 6.6.
8. Stiffnesses against small-amplitude time-domain runs: a sail judged stable oscillates
   boundedly when started inside its basin.

---

## 18. Diagnostics jobs (`diagnostics_runner.py`)

Calculations of the full pipeline at one or a few sail states, without time stepping. Each
is a function `run_<kind>(config, ...) -> dict` and a job kind of the same name:

    python diagnostics_runner.py --kind <kind> --config-json-file cfg.json \
           --params-json '{...}' --output result.json

or `connection.submit_diagnostic(kind, config_dict, params)`. The config is given as JSON
overrides of the `SimulationConfig` defaults (`--config-json` inline or `--config-json-file`).
The result is written as JSON with arrays encoded by `to_jsonable` (complex arrays as real
and imaginary parts); `from_jsonable` restores NumPy arrays.

Common to all: the sail state is `(r_com, q)` with zero velocity; "the equilibrium" is
x = 0 with the config's `initial_position[1:]`, `initial_orientation_quat`; sail tilts are
rotations composed on the initial orientation, `q = q_tilt q0`; forces and torques are in
the lab frame, torques about the sail center.

### 18.1 `run_stiffness_point` (kind `stiffness_point`)

    run_stiffness_point(config, measure_reference=False, matrix_cache=None, particles=None,
                        dtheta_rad=None, method="cda")

The eight linear stiffnesses of Section 5.7.1a from four solves: the sail displaced by +dx
along x, tilted by +dtilt about y, displaced by +dx along y, tilted by +dtilt about x, with
`dx = 0.01 * beam_waist` and `dtilt = dtheta_rad` (default 1 deg). One-sided differences
suffice because the lateral force and torque vanish at the equilibrium and are odd in the
displacement and in the tilt. A fifth solve at the equilibrium is subtracted when that does
not hold: on request (`measure_reference=True`), and automatically when
`sin(2 field_angle) != 0`, when `polarization` is not `"linear"` (including
`"unpolarized"`), and, for the (y, tilt_x) block, when `initial_position[1] != 0`.

All solves share one matrix cache. If none is passed, one is built when
`include_scattered_field_gradient` is set (with coupling on and no Doppler shift);
otherwise each solve is a direct solve.

Returns `k_dd, k_db, k_bd, k_bb`, `k_yy, k_ya, k_ay, k_aa` (accelerations per meter or per
radian: forces divided by `mass`, torques by `I_yy` or `I_xx`), the stability measures
`max_real_no_spin` ((x, tilt_y) block), `max_real_out_of_plane` ((y, tilt_x) block),
`max_real_both` (the larger), the reference values `Fx0, tauy0, Fy0, taux0`, the axial force
`Fz` and `Fz_tilted`, the steps `dx, dtheta`, and `n_particles`.

**Tilt step.** The collective response of a coupled sail to a tilt varies on the angular
scale lambda/R (1.2 deg at R = 50 um, 1064 nm), so 1 deg is not a small step there; the
manuscript uses 0.05 deg. The command-line kind passes only `measure_reference`; other arguments
need the Python call (or `critical_bisection`, which forwards `dtheta_deg`).

With an unpolarized beam, either set `polarization="unpolarized"` (the returned blocks are
then the unpolarized ones) or run a linear polarization and combine the blocks as in
Section 5.7.1a.

### 18.2 `run_disk_response_point` (kind `disk_response_point`)

    run_disk_response_point(config, x_offset=0.0, with_stiffness=True)

The response of every thruster at one sail state: `pos_body (N,3)`, `f_hat (N,3)`, `q`,
`F_particle (N,3)` [N], and the incident and rescattered fields at the thrusters, `E_inc`,
`B_inc`, `E_scat`, `B_scat` (complex, `(N,3)`; the scattered ones are zero with coupling
off). `x_offset` [m] displaces the sail along x for this evaluation. With
`with_stiffness=True` the result also contains everything `run_stiffness_point(config,
measure_reference=True)` returns. Job parameters: `x_offset_um` (micrometres),
`with_stiffness`. The solve is uncached.

### 18.3 `run_critical_bisection` (kind `critical_bisection`)

    run_critical_bisection(config, axis, lo, hi, steps, stable_above=True, tol=1e-6,
                           criterion="in_plane", dtheta_deg=None)

Bisection for a stability boundary along one parameter: `axis="spacing"` (lattice constant,
values in micrometres) or `axis="theta"` (thruster tilt, values in degrees with the sign of
the config). Assumes one crossing in [lo, hi], with the stable side above it
(`stable_above=True`) or below; the end points are not evaluated. Each step is one
`run_stiffness_point` at the midpoint (tilt step `dtheta_deg`), judged by
`_bisection_measure(result, criterion)`: stable if the measure is <= `tol`.

| criterion | measure |
|---|---|
| `"in_plane"` | `max_real_no_spin`, the (x, tilt_y) block |
| `"both"` | `max_real_both`, the worse of the two blocks |
| `"unpolarized"` | the block of the unpolarized beam, Section 5.7.1a (used in the manuscript, with a linearly polarized config) |

Returns `critical` (midpoint of the final bracket), `lo`, `hi`, `history` (a list of
`[value, stable, measure]`) and `n_particles`. The bracket halves at every step: the
resolution is (hi - lo)/2^steps.

### 18.4 `run_tilt_force_scan` (kind `tilt_force_scan`)

    run_tilt_force_scan(config, tilts_deg, sail="disk", n_side=24, particle="right",
                        disk_tilt_deg=45.0, per_disk=False, per_half=False,
                        save_path=None, field_angles_deg=None)

The total force and torque on the sail as the whole sail is tilted by each angle of
`tilts_deg` about +y, at the config's position and initial orientation. Tilting changes only
q, so one factorization serves the whole scan.

`sail`: `"disk"` (the config's circular sail; used in the manuscript), `"half_plus"` /
`"half_minus"` (the body x > 0 or x < 0 half alone, solved without the other half),
`"square"` (a square patch of `n_side` x `n_side` uniformly oriented particles, with
`particle` and `disk_tilt_deg`; not used in the manuscript).

Result: `F_total (T,3)` [N], `tau_total (T,3)` [N m], `tilts_deg`, `sail`, `n_particles`,
and optionally:

- `per_disk=True`: the dipoles `p`, `m` `(T,N,3)` and `pos_body`.
- `per_half=True`: the sums over the thrusters of each half of the solved sail,
  `F_half_plus`, `F_half_minus` `(T,3)`, their torques about the sail center
  `tau_half_plus`, `tau_half_minus`, and the counts `n_half_plus`, `n_half_minus`. "plus" is
  body x > 0, the half that a positive tilt lowers. Thrusters on x = 0 belong to neither
  half.
- `save_path`: additionally writes every thruster's force and dipoles at every tilt to an
  `.npz` file on the machine that runs the job (atomically), and returns its location as
  `saved_path`. Arrays: `F_particle (T,N,3)` float32 [N], `p`, `m` `(T,N,3)` complex64,
  `pos_body`, `f_hat` `(N,3)`, `tilts_deg (T,)`, `q (T,4)`, `F_total`, `tau_total` `(T,3)`,
  `initial_position`, `config_json`. Lab-frame positions are
  `quat_rotate(q[t], pos_body) + initial_position`.
- `field_angles_deg`: a list of linear polarization angles in degrees. The scan is repeated
  for each through the same factorization, and the result becomes
  `{"by_field_angle": {"<angle>": <result as above>}, "n_particles", "field_angles_deg"}`.
  `save_path` must then contain `{fa}`, which is replaced by the angle. The unpolarized
  response is the mean of the entries for 0 and 90: the manuscript calls
  `run_tilt_force_scan(cfg, tilts, "disk", per_half=True, save_path=".../fa{fa}/d<d>.npz",
  field_angles_deg=[0, 90])`.

Job parameters have the names of the arguments.

### 18.5 Other kinds (available, not used in the manuscript)

`force_field` (total force over a grid of sail positions), `stability_streamline` (force
and torque over a grid of displacement and tilt, and a Jacobian at the origin),
`reduced_jacobian`, `spacing_point`, `stability_map_column` (stiffnesses over a list of
thruster tilts with one Green's operator), `dipole_tilt_scan`, `direction_split_point`,
`phase_response_point`, `tilt_response_point`, `neighbour_share_point`, `order_scan`,
`hypothesis_c_point` (controlled modifications of the coupling), and `lpa_tilt_force_scan`
(Section 6.7; needs a module that is not shipped). Their docstrings describe them. The first
two use the vectorized evaluation `compute_diagnostics_batched_fixed_orientation`, which
supports neither `include_scattered_field_gradient` nor `include_dipole_torque`.

### 18.6 Adding a kind

Write `run_<kind>(config, ...) -> dict` returning plain numbers and arrays and calling
`report_progress(stage, step, total)`; add the name to the `--kind` choices and a dispatch
branch in the main block of `diagnostics_runner.py`; add the name to the list of diagnostics
kinds in `server/job_manager.JobManager.submit`. A running server must be restarted to know
the new kind.
