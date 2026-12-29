# Nanophotonic thrusters: from freeform optical force design to emergent collective stability

By A. Lanis and L. Michaeli

School of Electrical & Computer Engineering and Light–Matter Interaction Center, Tel Aviv University

Code and data for the manuscript and its Supplementary Information.

## General information

A nanophotonic thruster is an anisotropic scatterer whose electric and magnetic dipoles
interfere, so that the light it scatters, and with it the optical force, points along a
direction fixed by the orientation of the particle. The manuscript uses a silicon disk
(height 205 nm, diameter 331 nm, operated at 1064 nm) as the thruster, tiles a light sail of
100 µm diameter with it, and studies how the electromagnetic coupling between the thrusters
changes the beam-riding stability of the sail.

This repository holds

* the solver (`simulation/`): a coupled electric–magnetic dipole model of the sail, the
  optical forces and torques on it, and its rigid-body dynamics;
* for every figure of the manuscript and every Supplementary Note (`manuscript/`): the script
  that draws it, the data the script reads, the scripts that produced the data, and the
  output;
* the source of the Supplementary Information (`manuscript/SupplementaryInformation/`).

Every figure and every number of the manuscript and of the Supplementary Information is
produced by a script in this repository from data in this repository. The README of each
folder says where the data came from; the few inputs that were made with programs that are not
part of this repository (commercial or third-party solvers) are named there.

## Layout

```
simulation/                     the solver (general, not tied to one figure)
    MODEL.md                    the physical model, conventions and units
    README.md                   the modules and how to run a calculation
    configs/                    the thruster of the manuscript as a ready configuration
    server/                     optional job server for running on a remote machine
manuscript/
    Fig1/ ... Fig4/             one folder per figure of the main text
    SupplementaryNote1/ ... 8/  one folder per Supplementary Note
    SupplementaryInformation/   LaTeX source and PDF of the Supplementary Information
```

The figure and note folders share one structure:

```
plot_*.py / *.py     the scripts that draw the figure or print the quoted numbers
Data/                the data those scripts read
data_generation/     the scripts that produced Data/ (heavy runs; not needed to redraw)
Results/             the figure and number files, as used in the manuscript
README.md            what each file is, and which statement of the manuscript it supports
```

A folder has no `Data/` or `data_generation/` when its scripts need no data of their own
(Fig. 2 is drawn from the model; Supplementary Notes 3 and 4 read the data of Fig. 4).

## What produces what

| Item | Content | Run | Reads |
|---|---|---|---|
| Fig. 1 | The thruster, its scattering, directionality of reference structures, motion control | `python manuscript/Fig1/plot_fig1.py` | `manuscript/Fig1/Data/` |
| Fig. 2 | Design of the self-stabilizing sail | `python manuscript/Fig2/plot_fig2.py` | – (drawn from the model) |
| Fig. 3 | Stability with and without coupling; simulated motion of four sails | `python manuscript/Fig3/plot_fig3.py` | `manuscript/Fig3/Data/` |
| Fig. 4 | Torque maps, Rayleigh anomalies, long-range build-up | `python manuscript/Fig4/plot_fig4.py` | `manuscript/Fig4/Data/` |

The Supplementary Notes:

| Note | Subject | Run | Reads |
|---|---|---|---|
| 1 | Dipole polarizabilities of the silicon disk (Table 1) | `python manuscript/SupplementaryNote1/analyze_polarizabilities.py`, `python manuscript/SupplementaryNote1/make_figures.py` | `manuscript/SupplementaryNote1/Data/` |
| 2 | Validity of the dipole description | `python manuscript/SupplementaryNote2/analyze_dipole_validity.py`, `python manuscript/SupplementaryNote2/make_figures.py` | `manuscript/SupplementaryNote2/Data/`, `manuscript/SupplementaryNote1/Data/` |
| 3 | Strength of mirror-image Rayleigh anomalies | `python manuscript/SupplementaryNote3/mirror_anomaly_strength.py` | `manuscript/Fig4/Data/` |
| 4 | Derivative of the coupled-dipole solution with respect to the lattice constant | `python manuscript/SupplementaryNote4/dsens_check_small_sail.py`, `python manuscript/SupplementaryNote4/dsens_full_sail_comparison.py` | `manuscript/Fig4/Data/` |
| 5 | Long-range origin of the field on a patch of the sail | `python manuscript/SupplementaryNote5/plot_patch_far40um.py`, `python manuscript/SupplementaryNote5/far_share_statistics.py` | `manuscript/SupplementaryNote5/Data/`, `manuscript/Fig4/Data/` |
| 6 | Recoil directionality of the thruster and of the reference structures | `python manuscript/SupplementaryNote6/recoil_directionality.py` | `manuscript/Fig1/Data/`, `manuscript/SupplementaryNote1/Data/` |
| 7 | Force model, dynamics and numerical settings | `python manuscript/SupplementaryNote7/model_settings.py`, and likewise `stiffness_and_rates.py`, `timestep_convergence.py`, `uncoupled_theta_range.py` | `manuscript/SupplementaryNote7/Data/`, `manuscript/Fig3/Data/`, `manuscript/Fig4/Data/` |
| 8 | Recoil of lateral optical motors and of the thruster under tilt and rotation | `python manuscript/SupplementaryNote8/recoil_against_tilt_and_rotation.py` | `manuscript/SupplementaryNote8/Data/`, `manuscript/Fig1/Data/` |

## Requirements

Python 3.11 or later (the results were made with Python 3.13) with the packages in
`requirements.txt`:

```
pip install -r requirements.txt
```

The figures are assembled with LaTeX (`pdflatex` with TikZ; any recent TeX Live or MiKTeX)
and previewed with `pdftoppm` (Poppler). They are set in Times New Roman when that font is
installed; with another font the regenerated files differ from the ones stored here in the
lettering only.
The large data files (`*.npz`, `*.h5`) are stored with [Git LFS](https://git-lfs.com):

```
git lfs install
git clone <repository URL>
```

Without Git LFS the data files are small text pointers and the scripts cannot read them.

## How to run

Redrawing a figure takes less than a minute on a laptop and needs only the files in this
repository, for example

```
python manuscript/Fig4/plot_fig4.py
```

The output is written to the `Results/` folder next to the script. The scripts find the
solver themselves; they can be run from any directory.

Regenerating the data is a different matter. The scans behind Figs. 3 and 4 solve dense
complex linear systems of about 10⁴ unknowns many thousands of times and were run on a
multi-core server; the scripts in each `data_generation/` folder are the ones that were
used, with the numbers of processes and threads of that machine written in them, and the
README of each folder gives the order in which they run. The full-wave calculations of Supplementary Notes 1, 2, 6 and 8
additionally need NGSolve or COMSOL Multiphysics, as stated in those folders.

A single calculation with the solver, without any of the manuscript's data, is described in
`simulation/README.md`.

## Units and conventions

SI units throughout; time dependence e^{-iωt}; the magnetic response is written with **B**
(p = α_ee·E, m = α_mm·B). The full list is in `simulation/MODEL.md`.

## License

Copyright (C) 2027 A. Lanis and L. Michaeli.

This repository is distributed under the GNU General Public License v3.0 (see `LICENSE`).
Third-party programs that were used to produce some of the data (NGSolve, SMUTHI, NFM-DS,
COMSOL Multiphysics) are not part of it; they are named, with what they were used for, in the
README files of the folders concerned.

## Citation

If you use this code or data, please cite the manuscript:

A. Lanis and L. Michaeli, "Nanophotonic thrusters: from freeform optical force design to
emergent collective stability" (2027).

## Acknowledgement

The code in this repository was written with the assistance of
[Claude Code](https://claude.com/claude-code) (Anthropic). The authors reviewed the model and
the results and are responsible for the content.
