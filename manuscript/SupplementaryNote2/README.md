# Supplementary Note 2 – Validity of the dipole description

Code and data behind Supplementary Note 2: the dipole model of a single thruster against the full-wave
(T-matrix, l <= 5) extinction cross section, force and recoil force for all tilts and polarizations, the
multipole content of the scattered field, the radiation pattern, and a COMSOL cross-check of the force.

## Reproducing the Note

From the repository root (NumPy, SciPy and Matplotlib only):

```
python manuscript/SupplementaryNote2/analyze_dipole_validity.py   # Results/note2_numbers.txt; about 3 s on a laptop (10 s on a first run)
python manuscript/SupplementaryNote2/make_figures.py              # Results/fig_forces, fig_errors (.pdf, .png); about 3 s (10 s)
```

| File | Content |
|---|---|
| `analyze_dipole_validity.py` | every number of the Note; also evaluates the force routine of the sail simulations (`../../simulation/forces.py`, `polarizability.py`, `configs/optimized_disk_config.py`) for one thruster in a plane wave and compares it with the dipole model of the Note |
| `make_figures.py` | Supplementary Figs. of the Note |
| `Results/note2_numbers.txt` | all numbers quoted in the Note |

## Data

| File | Content |
|---|---|
| `../SupplementaryNote1/Data/si_data.npz` | reference T-matrix and the tilt (0-90 deg, 1 deg) x polarization (0-90 deg, 15 deg) scans: `ext`, `F`, `Frec_body`, `phi_scan` (full wave) and `ext_d`, `F_d`, `Frec_body_d` (dipole model); cross sections in nm^2, forces in (I0/c) nm^2. Written by `../SupplementaryNote1/data_generation/compute_tmatrix_data.py` |
| `Data/si_pattern.npz` | differential scattering cross section (nm^2/sr) at normal incidence in the xz and yz planes, full wave and dipole model; written by `data_generation/compute_radiation_pattern.py` |
| `Data/comsol/tilted_disk_results.txt`, `tilted_disk_fine_results.txt`, `tilted_disk_scan_results.txt` | printed results of `data_generation/comsol/TiltedDisk.java` (tilts -30, 0, 30 deg), `TiltedDiskFine.java` (30 deg, finer mesh) and `TiltedDiskScan.java` (15, 45, 60, 75, 90 deg, finer mesh), in SI units with E0 = 1 V/m: force from the Maxwell stress tensor, cross sections. The dipole-moment lines of these files are long-wavelength integrals and are not used |

Conventions of the scans: beam along +z; thruster axis n = cos(theta) z + sin(theta) x;
E = cos(chi) x + sin(chi) y.

## Regenerating the data (`data_generation/`)

Not needed to reproduce the Note. `compute_radiation_pattern.py` needs SMUTHI 2.2.4 and the modules of
`../SupplementaryNote1/data_generation/`; the COMSOL models need a COMSOL installation with the Wave
Optics module. As for Supplementary Note 1, the data files are distributed as generated and these
scripts have been syntax-checked but not re-run in this layout, except `TiltedDiskScan.java`, which was run as it is here. The COMSOL models use the nominal
dimensions r = 165.5 nm, h = 205 nm and the index 3.5518 + 8.34e-5 i.

**Warning:** `compute_radiation_pattern.py` writes `Data/si_pattern.npz` and replaces the shipped file; a
regenerated file agrees to rounding but is not bit-identical.

SMUTHI and COMSOL Multiphysics are not redistributed; their use and licenses are listed in
`../SupplementaryNote1/README.md` ("Third-party software and data").

No full-wave calculation of the torque on a single thruster is included.

## Requirements

Python 3.11 or later (run with 3.13) with NumPy, SciPy and Matplotlib (the figures use the STIX fonts shipped with
Matplotlib); the modules of `../SupplementaryNote1` and `../../simulation`.
