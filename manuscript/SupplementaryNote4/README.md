# Supplementary Note 4 – Exact derivative of the coupled-dipole solution with respect to the lattice constant

Supports Fig. 4d and the Methods paragraph "Sensitivity to the lattice constant": the derivative of the
solved dipoles with respect to a uniform dilation of the lattice at a fixed set of thrusters,
(I − AG) D′ = A (F′ + G′D), computed by `../Fig4/data_generation/lattice_sensitivity.py`. The text of
the Note is `../SupplementaryInformation/notes/note4.tex`. The two scripts here verify the derivative
against finite differences.

```
dsens_check_small_sail.py       small test sail: Green's-tensor derivative, dipoles, exact derivative vs
                                finite differences with the same and with a re-drawn set of thrusters
dsens_full_sail_comparison.py   the sail of the manuscript: exact derivative vs the stored finite differences
                                (steps 5 and 2.5 nm) and their Richardson extrapolation; figure and table
Results/                        dsens_check_small_sail_numbers.txt, dsens_full_sail_numbers.txt,
                                dsens_full_sail_comparison.pdf/.png
```

## Reproducing

```
python manuscript/SupplementaryNote4/dsens_check_small_sail.py         # solves a sail of R = 8 µm (48 thrusters); about 5 s on a laptop (25 s on a first run)
python manuscript/SupplementaryNote4/dsens_full_sail_comparison.py     # reads data only; about 2 s (8 s)
```

Neither script takes arguments and neither has data of its own.

* `dsens_check_small_sail.py` imports the solver (`../../simulation`) and
  `../Fig4/data_generation/lattice_sensitivity.py`, and runs both incident polarizations at d = 2 µm,
  sail tilt 3.65°: (1) the analytic dG/dR against a central difference of the solver's Green's tensors;
  (2) the dipoles against `cda_solver.solve_cda`; (3) the rescattered field α_ee⁻¹p − E_inc against the
  solver's `total_fields`; (4) the exact derivative against central differences of complete solutions at
  d ± h (h = 5, 2.5, 1.25 nm) with the same thrusters — the error falls as h²; (5) the same differences
  when the set of thrusters is drawn again at d ± h, which do not converge because thrusters enter and
  leave at the rim.
* `dsens_full_sail_comparison.py` reads `../Fig4/Data/fig4r50_dsens_unpolcorr_theta30.npz` (the file of
  Fig. 4d; keys per case and polarization: `dsE` exact, `fd5nm`, `fd2.5nm` central differences of
  complete solutions with the same thrusters, `pos`, `p_resid`) and compares them per thruster and as the
  column means that Fig. 4d plots. It also reports the values of Fig. 4d on the patch of Fig. 4c.

`Results/*_numbers.txt` hold every number quoted in the Note; the figure is Supplementary Fig.
`fig:note4:fullsail`, the tables `tab:note4:small` and `tab:note4:full`.

## Provenance

The data file was produced on a many-core machine by `../Fig4/data_generation/lattice_sensitivity.py`
(`run_lattice_sensitivity.sh`, `merge_lattice_sensitivity.py`), which for each case solves the sail in
double precision, the derivative system, and the four dilated sails of the finite differences; see
`../Fig4/README.md`. In its name, `fig4r50` marks data of Fig. 4 for the sail of radius 50 µm and `unpolcorr`
the unpolarized beam with the complete force model.

## Requirements

Python 3.11 or later (run with 3.13) with numpy, scipy and matplotlib; the modules of `../Fig4`, `../Fig4/data_generation` and
`../../simulation`.

The figures use Times New Roman when it is installed, else STIX (the style of `../Fig4/fig4_lib.py`);
without Times New Roman the regenerated PDF and PNG files are not byte-identical to the shipped ones.
