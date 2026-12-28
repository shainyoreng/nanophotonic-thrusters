# Supplementary Note 1 – Dipole polarizabilities of the silicon disk

Code and data behind Supplementary Note 1, Table 1 of the main text, and the polarizabilities used by
every calculation of the manuscript. The thruster is a crystalline-silicon disk (r = 165.4853 nm,
h = 204.9861 nm) in vacuum at 1064 nm, n = 3.5498 + 8.24e-5 i (Green & Keevers 1995; see "References").

## Reproducing the Note

From the repository root (NumPy, SciPy and Matplotlib only):

```
python manuscript/SupplementaryNote1/analyze_polarizabilities.py   # Results/note1_numbers.txt, Results/table_*.tex; about 1 s on a laptop (5 s on a first run)
python manuscript/SupplementaryNote1/make_figures.py               # Results/fig_geometry, fig_convergence, fig_spectrum (.pdf, .png); about 4 s (15 s)
```

Both read only the files in `Data/` (and the polarizabilities in `../../simulation/config.py` for the
comparison with the values used in the sail simulations).

| File | Content |
|---|---|
| `analyze_polarizabilities.py` | every number of the Note and its two tables |
| `make_figures.py` | Supplementary Figs. of the Note |
| `tmatrix_tools.py` | plane-wave expansion, cross sections and dipole moments from a T-matrix, Mie coefficients (also used by Supplementary Note 2) |
| `Results/note1_numbers.txt` | all numbers quoted in the Note |

## Data

| File | Content |
|---|---|
| `Data/si_data.npz`, `si_data.json` | output of `data_generation/compute_tmatrix_data.py`: reference T-matrix (70 x 70, l <= 5, order of `tmq.idx`), polarizabilities for the three solver settings, EBCM comparison (ranks 16-28), spectrum 900-1300 nm, and the tilt x polarization scans of extinction, force and recoil force used in Supplementary Note 2 (cross sections in nm^2, forces in (I0/c) nm^2) |
| `Data/validation/T_sphere_{150,200}_accurate.npy` | T-matrices of Si spheres (`mie_sphere_tmatrices.py`), compared with Mie theory |
| `Data/validation/T_fem3d_{fast,accurate}.npy` | T-matrices of the same disk from a separate three-dimensional finite-element calculation on a coarse and a fine mesh. Only these matrices are available; the program that produced them is not part of this repository |
| `Data/validation/ebcm_{dbl,quad}_<rank>.json` | EBCM (NFM-DS) comparison at higher ranks (`ebcm_convergence.py`) |
| `Data/comsol/polarizability_retrieval_results.txt` | printed results of `data_generation/comsol/PolRetrieval.java` (SI units, E0 = 1 V/m, exp(+j omega t)) |

## Regenerating the data (`data_generation/`)

Not needed to reproduce the Note. The data files were generated with Python 3.12, NumPy 2.5.3,
SciPy 1.18.1, NGSolve/Netgen 6.2.2608 and SMUTHI 2.2.4, and are distributed as generated. The scripts in
this folder differ from the ones that were run only in their file paths and header comments; in this
layout they have been syntax-checked but not re-run, because NGSolve and SMUTHI were not available on
the machine on which the repository was assembled.

**Warning:** `compute_tmatrix_data.py`, `mie_sphere_tmatrices.py` and `ebcm_convergence.py` write into `Data/`
and replace the shipped files. Results from another machine or library version agree to rounding but are not
bit-identical. `bor_tmatrix.tmatrix_bor` uses 8 NGSolve threads unless the environment variable `BOR_THREADS`
or its argument `nthreads` says otherwise (the value used; adjust to your machine).

| File | Content |
|---|---|
| `bor_tmatrix.py` | axisymmetric finite-element T-matrix solver (NGSolve) |
| `compute_tmatrix_data.py` | writes `Data/si_data.npz`, `si_data.json` (a few CPU-minutes) |
| `mie_sphere_tmatrices.py`, `ebcm_convergence.py` | write the files in `Data/validation/` (except `T_fem3d_*`) |
| `kerker_scan.py` | silicon refractive index (table of Green & Keevers) and wavenumber set-up |
| `alpha6x6.py`, `tmetrics.py`, `recoil.py`, `dipolarity_scan.py` | vector spherical wave functions (through SMUTHI), plane-wave expansion, far fields, force and recoil metrics used by `compute_tmatrix_data.py` |
| `tmq.py`, `driver.f90`, `build_nfmds.sh` | interface to the NFM-DS null-field code distributed with SMUTHI (EBCM comparison); `sh manuscript/SupplementaryNote1/data_generation/build_nfmds.sh quad` downloads the SMUTHI 2.2.4 source, compiles the double-precision executables with gfortran and, with the argument `quad`, the quadruple-precision one that the shipped `ebcm_quad_*.json` need; everything goes to `data_generation/build/` (and the T-matrices cached by `tmq.py` to `data_generation/work/`); neither folder is part of the repository. NFM-DS itself is not redistributed here |
| `comsol/PolRetrieval.java` | COMSOL Multiphysics model (Java API) of the cross-check; requires a COMSOL installation with the Wave Optics module |

The COMSOL cross-check used the nominal dimensions r = 165.5 nm, h = 205 nm and the index
3.5518 + 8.34e-5 i, which differ slightly from the values above; see the Note.

## Third-party software and data

None of the following is redistributed in this repository; each is needed only to regenerate the data.

| Software | Used for | License |
|---|---|---|
| NGSolve / Netgen 6.2.2608 (Schöberl 2014) | finite-element solver and mesher of `bor_tmatrix.py`, which computed the T-matrices | LGPL-2.1 (as declared by the packages `ngsolve` and `netgen-mesher`) |
| SMUTHI 2.2.4 (Egel et al. 2021) | spherical vector wave functions and the T-matrix index convention (`alpha6x6.py`, `tmq.py`, `bor_tmatrix.py`) | MIT |
| NFM-DS (Doicu, Wriedt & Eremin 2006), as distributed inside SMUTHI | null-field (EBCM) T-matrix of the disk for the comparison of `Data/validation/ebcm_*.json`; compiled by `build_nfmds.sh` together with `driver.f90`, which was written for this work | distributed with SMUTHI by permission of its authors; see its documentation (https://scattport.org) |
| COMSOL Multiphysics with the Wave Optics Module | the cross-check of `data_generation/comsol/PolRetrieval.java` | commercial; a license is required |

The normalized Legendre recurrences of `bor_tmatrix._legendre` follow `smuthi.utility.math.legendre_normalized`
of SMUTHI (MIT license), so that the T-matrices are in SMUTHI's normalization.

The refractive index of silicon is interpolated from the table `GK` of `data_generation/kerker_scan.py`
(wavelength, absorption coefficient and refractive index, 900–1450 nm), which reproduces values tabulated by
Green & Keevers (1995).

## References

- M. A. Green and M. J. Keevers, "Optical properties of intrinsic silicon at 300 K", Prog. Photovolt. Res.
  Appl. 3, 189–192 (1995).
- J. Schöberl, "C++11 implementation of finite elements in NGSolve", ASC Report 30/2014, Institute for
  Analysis and Scientific Computing, TU Wien (2014).
- A. Egel, K. M. Czajkowski, D. Theobald, K. Ladutenko, A. S. Kuznetsov and L. Pattelli, "SMUTHI: A python
  package for the simulation of light scattering by multiple particles near or between planar interfaces",
  J. Quant. Spectrosc. Radiat. Transf. 273, 107846 (2021).
- A. Doicu, T. Wriedt and Y. A. Eremin, Light Scattering by Systems of Particles (Springer, Berlin, 2006).

## Requirements

Python 3.11 or later (run with 3.13) with NumPy, SciPy and Matplotlib for the two scripts of this folder (the figures use
the STIX fonts shipped with Matplotlib). Data generation: see above.
