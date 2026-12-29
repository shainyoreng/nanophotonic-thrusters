# Supplementary Information

LaTeX source and compiled PDF of the Supplementary Information of the manuscript.

```
SI.tex            main file: title, contents, the eight Supplementary Notes, references
si_preamble.tex   packages, numbering (Supplementary Fig. S1, Table S1, Eq. S1, ...) and macros
notes/noteK.tex   Supplementary Note K
SI.bib            references
SI.pdf            the compiled document
```

| Note | Subject | Scripts and data |
|---|---|---|
| 1 | Dipole polarizabilities of the silicon disk | `../SupplementaryNote1/` |
| 2 | Validity of the dipole description | `../SupplementaryNote2/` |
| 3 | Strength of mirror-image Rayleigh anomalies | `../SupplementaryNote3/` |
| 4 | Derivative of the coupled-dipole solution with respect to the lattice constant | `../SupplementaryNote4/` |
| 5 | Long-range origin of the field on a patch of the sail | `../SupplementaryNote5/` |
| 6 | Recoil directionality of the thruster and of the reference structures | `../SupplementaryNote6/` |
| 7 | Force model, dynamics and numerical settings | `../SupplementaryNote7/` |
| 8 | Recoil of lateral optical motors and of the thruster under tilt and rotation | `../SupplementaryNote8/` |

The figures and tables of the notes are read directly from the `Results/` folders of
`../SupplementaryNote1/` to `../SupplementaryNote8/`, so the document always shows what the
scripts there produce. To compile, from this folder:

```
pdflatex SI && bibtex SI && pdflatex SI && pdflatex SI
```
