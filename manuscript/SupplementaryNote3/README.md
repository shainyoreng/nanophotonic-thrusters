# Supplementary Note 3 – Strength of mirror-image Rayleigh anomalies on the patch

Supports the statement of the main text and Methods that, on the patch of Fig. 4c (radius 10 µm, centered
at (−R/2, 0)), the field changes about ten times more across the (−2, 0) anomaly than across (2, 0):
median ratio 9.5, interquartile range 4.8–13.7 over 373 sail tilts. The text of the Note is
`../SupplementaryInformation/notes/note3.tex`.

```
mirror_anomaly_strength.py   the whole analysis: every number of the Note and its figure
Results/                     mirror_anomaly_numbers.txt, mirror_anomaly_strength.pdf/.png
```

## Reproducing

```
python manuscript/SupplementaryNote3/mirror_anomaly_strength.py        # no arguments, about 3 s on a laptop (12 s on a first run)
```

Nothing is solved. The script reads the data of Fig. 4 in place (`../Fig4/Data/`, through
`../Fig4/fig4_lib.py`; see `../Fig4/README.md` for the files and how they were produced) and has no data
of its own:

| file of `../Fig4/Data` | used for |
|---|---|
| `fig4r50_patch_response_unpolcorr_R50um_w300um_theta30_a1.7-2.7_n401.npz` | the patch field of Fig. 4c (key `l50r10_absE`), its magnetic and all-component versions, the two polarizations separately (`*_fa0`, `*_fa90`), and the mirrored patch at (+R/2, 0) (`c50r10_*`) |
| `halftorque_unpolcorr_disk_R50um_w300um_theta30_a1.7-2.7_n401_b-15-15_n601.npz` | the grid, and the whole-sail torque used as a control |
| `halftorque_unpolcorr_unc_disk_R50um_w300um_theta30_a1.7-2.7_n401_b-15-15_n601.npz`, `fig4r50_sails_unpolcorr_R50um_w300um_theta30.npz` | opened by the common loader `fig4_lib.load()`; not used by this Note |

Names: `fig4r50` marks data of Fig. 4 for the sail of radius 50 µm; `unpolcorr` the unpolarized beam with
the complete force model; `halftorque` the files that hold the torque on the whole sail and on each half
of it (`../Fig4/README.md`).

## What is computed

* The strength S of an anomaly line at one tilt: the patch field within ±10 nm (in lattice constant) of
  the line, minus a straight-line fit, peak to peak. It is `fig4_lib.line_strengths`; the script asserts
  that its own implementation (which can also skip the fit) returns identical values, and that its ratio
  statistics are those of `fig4_lib.line_factor`.
* The ratio S(−2,0)(+β) / S(2,0)(−β) over the tilts that qualify, with the list of tilts not used and why
  (window outside the computed range; another anomaly within 20 nm).
* The same with one choice changed at a time: window ±7.5, 15, 20, 30 nm; no straight-line fit; magnetic
  field; all field components; each polarization alone; the mirrored patch; the whole-sail torque.
* The mirror-symmetry check of the data: field on the left patch at +β against the right patch at −β.

`Results/mirror_anomaly_numbers.txt` holds every number quoted in the Note; the figure is Supplementary
Fig. `fig:note3:strength`.

## Requirements

Python 3.11 or later (run with 3.13) with numpy and matplotlib; the modules of `../Fig4` and `../../simulation` (imported by `fig4_lib`).

The figures use Times New Roman when it is installed, else STIX (the style of `../Fig4/fig4_lib.py`);
without Times New Roman the regenerated PDF and PNG files are not byte-identical to the shipped ones.
