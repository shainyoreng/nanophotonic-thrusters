# Supplementary Note 8 – Recoil of lateral optical motors and of the thruster under tilt and rotation

Script, data and results behind Supplementary Note 8 (`../SupplementaryInformation/notes/note8.tex`): the recoil
along the designed thrust direction of the thruster, of the type I motor of Wu et al. and of the nanorod pair of
Tanaka et al., when the structure is tilted relative to the light or rotated in its plane.

## Contents

| File | What it is |
|---|---|
| `recoil_against_tilt_and_rotation.py` | The only analysis script: draws the figure and computes the numbers of the Note. |
| `Data/nanorod_pair_recoil.txt` | COMSOL output for the nanorod pair, one `RESULT` line per solve: the sphere of incidence directions for several corner radii, gold meshes and gaps, and the in-plane rotation. |
| `Data/nanorod_pair_spectra.txt` | COMSOL extinction spectra of the pair at normal incidence, from which the corner radius was chosen. |
| `data_generation/make_comsol_nanorod_pair_java.py` | Writes the COMSOL batch jobs (Java) behind both data files. |
| `Results/recoil_against_tilt_and_rotation.pdf`, `.png` | The figure of the Note. |
| `Results/note8_macros.tex` | The numbers of the Note as LaTeX macros (`\NEight...`); `note8.tex` inputs this file. |
| `Results/note8_numbers.txt` | The plotted curves, the spectra, the reversal angles of every geometry tested, and the values of the macros. |

The thruster is evaluated with the dipole model of `../Fig1/data_generation/compute_thruster_directionality.py`. The
data of the motor of Wu et al. are those of Fig. 1c, `../Fig1/Data/wu_motor_recoil.txt`.

## How to run

From the repository root (about one minute on a laptop):

```
python manuscript/SupplementaryNote8/recoil_against_tilt_and_rotation.py
```

## Data format

The columns of a `RESULT` line are those described in `../Fig1/README.md`; the forces are `F/(I0/c)` in nm² and the
cross-sections are in nm². The tag is `sph<wavelength nm>/h<gold mesh nm>/r<corner radius nm>`, followed by

- `/g<gap nm>` for gaps other than 100 nm,
- `/psi<deg>` for the rotation runs: angle between the polarization and the rods at normal incidence,
- `/spec` for the spectra.

Frame: rods along y, the short rod at +x, z normal to the plane of the rods.

## The model of the nanorod pair

From the source (Y. Y. Tanaka et al., "Plasmonic linear nanomotor using lateral optical forces", Sci. Adv. 6,
eabc3726 (2020)): gold rods 175 and 130 nm long, 60 nm wide and 50 nm thick, in silica, driven at 910 nm with the
light polarized along the rods. Not stated in the source, and chosen here: the gap (100 nm, measured on the electron
micrograph) and the radius of the vertical edges (28 nm, the radius among 0, 20 and 28 nm whose extinction peaks are
closest to the calculated ones of the source). Runs with other gaps (60–140 nm) and radii are included in the data.

To solve again, run `make_comsol_nanorod_pair_java.py` and then, in the folder `comsol_jobs/` it writes,
`../../../Fig1/data_generation/run_comsol_jobs.sh jobs.txt <cores per job> <jobs at once>`. This needs COMSOL Multiphysics with
the Wave Optics module.
