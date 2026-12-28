# Supplementary Note 5 – Range of the light received by the patch

Supports the statement of the main text that thrusters more than 40 µm from the patch of Fig. 4c supply
up to 83 % of what a thruster of the patch receives from the rest of the sail, against a median of 4 %
over the map. The text of the Note is `../SupplementaryInformation/notes/note5.tex`.

```
plot_patch_far40um.py     the two maps (Supplementary Fig. fig:note5:far40um)
far_share_statistics.py   every number of the Note and the distribution figure with its scheme (fig:note5:distribution)
Data/                     the one data file both scripts read
Results/                  patch_far40um.pdf/.png, patch_far40um_numbers.txt,
                          far_share_distribution.pdf/.png, far_share_numbers.txt
data_generation/          the scripts that produced Data/ (need the per-thruster files of the Fig. 4 scan)
```

## Reproducing the figures and numbers

```
python manuscript/SupplementaryNote5/plot_patch_far40um.py         # no arguments, about 3 s on a laptop (10 s on a first run)
python manuscript/SupplementaryNote5/far_share_statistics.py       # no arguments, about 3 s (12 s)
```

Nothing is solved. Both scripts import `../Fig4/plot_fig4.py` and `../Fig4/fig4_lib.py` (the sail's
parameters, the Rayleigh-anomaly lines, the plotting style); `far_share_statistics.py` also reads the
number of thrusters per lattice constant from `../Fig4/Data/halftorque_unpolcorr_disk_*.npz`.

## Data file

`Data/fig4r50_far40um_share_l50r10_unpolcorr_theta30.npz` (11.6 MB). Maps are float32 arrays of shape
(401, 601): 401 lattice constants d = 1.70–2.70 µm (2.5 nm apart) × 601 sail tilts β = −15°…15° (0.05°
apart). The Note and the figures use d ≥ 1.80 µm (361 values), as Fig. 4 does. Every map is the mean of
the two incident polarizations; `<key>_fa0` (E along x) and `<key>_fa90` (E along y) are the two parts.

Names: `fig4r50` marks data of Fig. 4 for the sail of radius 50 µm; `unpolcorr` the unpolarized beam with
the complete force model; `l50r10` the patch (centered at −0.50 R, radius 10 µm). In the scan output used
by `data_generation/`, the folder `h205d331/percell_unpol_corr_…` holds one record per thruster
(`percell`) for the thruster of the manuscript (`h205d331`: a silicon disk of height 205 nm and diameter
331 nm), and `halftorque` in the names of `../Fig4/Data` marks the files with the torque on the whole sail
and on each half of it.

| key | content |
|---|---|
| `spacings_um`, `tilts_deg` | the grid: lattice constant [µm], sail tilt about +y [deg] |
| `patch` | the patch: center x/R, center y/R, radius [µm] = (−0.5, 0, 10) |
| `rho_um` | the cutoff, 40 µm |
| `n_patch` | number of thrusters of the patch, per lattice constant |
| `nsrc_far40` | number of far thrusters per patch thruster (mean over the patch), per lattice constant |
| `ishare_far40` | the share: mean over the patch thrusters of \|E_far·e\|² / (\|E_far·e\|² + \|E_near·e\|²), E the rescattered field of the far (> 40 µm) and near (≤ 40 µm) thrusters, e the incident polarization; fraction, 0–1 |
| `fen_far40` | energy fraction Σ Re(E_far·E*) / Σ \|E\|² over the patch, E the total field (beam included), all components; signed |
| `fenm_far40`, `fens_far40` | the same as a mean of per-thruster fractions, and with the rescattered field as the total (not used in the Note) |
| `check_A` | per lattice constant, the largest deviation of beam + far + near from the patch field of Fig. 4c, relative to its largest value |

## Data generation (`data_generation/`)

The file is derived from the per-thruster output of the coupled tilt scan of Fig. 4 (every thruster's
dipole moments per lattice constant, tilt and polarization; about 25 GB, not part of the repository), so
steps 1–2 of `../Fig4/README.md` (`run_scan_coupled.sh`, `run_reductions.sh`) come first.

```
run_source_split.sh      steps 1 and 2 below, once per polarization, the two in parallel
patch_source_split.py    1. rescattered field at each patch thruster, split by groups of sources
extract_far_share.py     2. keeps the maps of the group "more than 40 µm away"
assemble_far_share.py    3. mean of the two polarizations -> Data/ (can run on another machine through ssh)
```

```
LIGHTSAIL_DATA_DIR=<dir> sh manuscript/SupplementaryNote5/data_generation/run_source_split.sh       # on the machine that holds the scan
LIGHTSAIL_DATA_DIR=<dir> python manuscript/SupplementaryNote5/data_generation/assemble_far_share.py    # [--out-dir=<dir>]
```

| variable | meaning |
|---|---|
| `LIGHTSAIL_DATA_DIR` | directory that holds the scan output (`h205d331/percell_unpol_corr_R50um_w300um_theta30/fa{0,90}/d<d>.npz`) and the reduced output (`fig4r50_out_unpolcorr_fa{0,90}/`) |
| `LIGHTSAIL_SERVER`, `LIGHTSAIL_SSH_KEY` | optional, for `assemble_far_share.py`: `user@host` of the machine that holds `LIGHTSAIL_DATA_DIR`, and a private-key file |
| `LIGHTSAIL_SIM_DIR` | optional: the solver modules, default `../../simulation` |
| `FIG4_DATA_GENERATION_DIR` | optional: the folder of `reduce_scan.py` and `assemble_caches.py`, default `../Fig4/data_generation` |
| `FIG4R50_DIR`, `FIG4R50_OUT` | set by `run_source_split.sh`: the per-thruster files of one polarization, and its output directory (`fig4r50_out_unpolcorr_fa0` or `…_fa90`; `extract_far_share.py` run by hand without `FIG4R50_OUT` uses the first) |

`patch_source_split.py` uses 16 processes × 4 threads per polarization, and the launcher runs the two
polarizations at once (128 threads in all: the values used, on a 320-core machine; adjust `Pool(16)` in the
script and `OMP_NUM_THREADS` to yours). It writes, per polarization,
`source_split_l50r10.npz` (about 650 MB, all groups of sources) and a small companion; only the 40 µm
group is carried on. `assemble_far_share.py` uses the averaging of the Fig. 4 caches
(`assemble_caches.average_polarizations`); applied to the two per-polarization parts kept in the shipped
file, it reproduces that file array for array.

**Warning:** without `--out-dir=<dir>`, `assemble_far_share.py` writes into `Data/` and replaces the shipped
file. From a scan that was run again the result agrees to rounding but is not bit-identical.

## Requirements

Python 3.11 or later (run with 3.13) with numpy, scipy and matplotlib; the modules of `../Fig4`, `../Fig4/data_generation` and
`../../simulation`.

The figures use Times New Roman when it is installed, else STIX (the style of `../Fig4/fig4_lib.py`);
without Times New Roman the regenerated PDF and PNG files are not byte-identical to the shipped ones.
