# Supplementary Note 6 – Recoil directionality of the thruster and of the reference structures

Everything behind Supplementary Note 6 (`../SupplementaryInformation/notes/note6.tex`), which documents
the comparison of Fig. 1c of the main text: the definition of the directionality *P*, its two analytic
limits, the model of each structure, and the numerical checks.

## Contents

| File | What it is |
|---|---|
| `recoil_directionality.py` | The only script. Evaluates *P* and the thrust axis **n**\* for every structure and for every check quoted in the Note, and draws the supplementary figure. |
| `Results/recoil_directionality_numbers.txt` | Every number quoted in the Note, in readable form. |
| `Results/recoil_directionality_macros.tex` | The same numbers as LaTeX macros (`\NSix...`); `note6.tex` inputs this file, so no number is typed in the Note. |
| `Results/recoil_directionality_values.json` | *P* and **n**\* of each evaluated case, with a fingerprint (SHA-1) of the recoil field it was computed from. |
| `Results/fig_recoil_maps.pdf`, `.png` | Supplementary figure of the Note: the recoil along the thrust axis over the sphere of incidence directions, one panel per structure. |

This folder holds no data and no copy of the directionality code. The script imports the code of Fig. 1c
from `../Fig1/data_generation/` (`directionality.py`, `recoil_sphere.py`,
`compute_reference_cells_directionality.py`, `compute_thruster_directionality.py`) and reads

- `../Fig1/Data/reference_cells_recoil.txt` — solver results for the six published unit cells,
- `../Fig1/Data/wu_motor_recoil.txt` — solver results for the motor of Wu et al.,
- `../SupplementaryNote1/Data/si_data.npz` — full-wave (T-matrix) recoil of the thruster,
- `../Fig1/Results/directionality_numbers.txt` — only to check that the two folders give the same *P*.

The solver inputs (COMSOL job generators and the discrete-dipole solvers) are in `../Fig1/data_generation/`.

## How to run

From the repository root:

```
python manuscript/SupplementaryNote6/recoil_directionality.py                 # evaluate what changed, write Results/ (about 5 s on a laptop with the stored values)
python manuscript/SupplementaryNote6/recoil_directionality.py --recompute     # evaluate every case again (about half an hour)
python manuscript/SupplementaryNote6/recoil_directionality.py --workers 4     # evaluations side by side (default 2)
python manuscript/SupplementaryNote6/recoil_directionality.py --figure-only   # redraw the figure without rewriting the numbers
```

One evaluation of *P* (a maximum over 16,380 directions of averages over 64,800 incidence directions)
takes about one minute and about 1.5 GB of memory. A case whose recoil field has the fingerprint stored
in `recoil_directionality_values.json` is not evaluated again unless `--recompute` is given, so after a
change of one data file only the affected structure is recomputed. `--workers` is a machine-size setting
(each evaluation needs about 1.5 GB); the default of 2 is the value used, adjust it to your machine.
`--recompute` writes the three text files of `Results/` again; the values agree with the shipped ones to
rounding and are not guaranteed to be identical bit for bit on another machine.

## What is evaluated

For each structure the recoil force of the scattered light, **F**rec(**k**), is assembled on the sphere of
incidence directions exactly as for Fig. 1c, and *P* = max over **n** of ⟨**F**rec·**n**⟩ / ⟨|**F**rec|⟩
(averages over the hemisphere of light arriving from the +**n** side) is computed. In addition to the ten
values of Fig. 1c the script evaluates

- the two analytic limits (*P* = 1/2 and *P* = 1) with the same grids;
- the second mesh or lattice spacing of each solver, where one exists;
- *P* with every second polar angle and with every second azimuth of the incidence grid removed;
- the agreement of redundant solves with the mirror symmetries of each structure;
- the power balance (lossless cells) or momentum balance (gold motor) of every solve;
- the thruster with its full-wave recoil instead of the dipole model;
- the motor of Wu et al. for the other helicity and for the helicity average.

The last block of `recoil_directionality_numbers.txt` compares the values with the bars printed in
Fig. 1c and with `../Fig1/Results/directionality_numbers.txt`.

## Requirements

Python 3.11 or later (run with 3.13) with numpy, scipy and matplotlib. No other software is needed to
reproduce the numbers from the stored solver results. The figure uses Times New Roman when it is installed
(otherwise STIX General or DejaVu Serif, which ship with matplotlib), so a regenerated PDF is not
byte-identical to the shipped one; PDF files also carry a creation date. The references of the structures
and the third-party software are listed in `../Fig1/README.md`.
