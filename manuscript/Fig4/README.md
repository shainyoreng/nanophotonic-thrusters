# Fig. 4 – Tilt-induced response disparity

The sail of Fig. 4: radius R = 50 µm, thrusters (silicon disks, height 205 nm, diameter 331 nm) on a
square lattice of lattice constant d, each tilted 30° toward the center, in a collimated Gaussian beam
(w0 = 300 µm, λ0 = 1064 nm). The beam is unpolarized: every quantity is the mean of two coupled-dipole
solves, E along x and E along y. The sail is tilted by β about +y, which lowers the half x > 0.

```
plot_fig4.py        entry point: draws the whole figure from Data/ (nothing is solved)
fig4_lib.py         library: the sail's parameters, the data loader, the Rayleigh-anomaly analysis
Data/               the five data files the figure reads
Results/            the figure as used in the manuscript, its sub-panels and the generated TikZ file
data_generation/    the scripts that produced Data/ (whole-sail scans on a many-core machine)
```

## Reproducing the figure

```
python manuscript/Fig4/plot_fig4.py          # no arguments, about 5 s on a laptop (20 s on a first run)
```

writes `Results/fig4_abc.pdf`, `fig4_d.pdf`, `fig4_e.pdf` (matplotlib panels), `Results/fig4.tex` (the
TikZ file that places and letters them), `Results/fig4.pdf` and a 200 dpi preview `Results/fig4.png`.
Run from this layout, the script reproduces the PNG of the manuscript's figure byte for byte
(md5 `84ae66b1ed40da08bd7bfe946c2d4668`, with the tool versions listed under "Requirements").

| panel | content | drawn by | data |
|---|---|---|---|
| a | torque per unit tilt per thruster, (1/N) ∂τ_y/∂β at β = 0, against d/λ0, with coupling and without (the latter scaled by a power of ten); circles at the two lattices of panel e | `plot_fig4.top_row`, `fig4_lib.stiffness` | the two `halftorque_*` files |
| b | torque per thruster τ_y/N over (β, d/λ0); Rayleigh anomalies of the tilted lattice dashed | `plot_fig4.top_row`, `_map`, `fig4_lib.anomaly_curves` | `halftorque_unpolcorr_disk_*` |
| c | field on the patch (radius 10 µm, centered at (−R/2, 0)): mean over its thrusters of \|E·e / E_inc·e\|, e the incident polarization; bands: the windows in which the (−2, 0) and (2, 0) anomalies are compared; inset: the sail with the patch | `plot_fig4.top_row`, `_map`, `sail_inset` | `fig4r50_patch_response_*` (key `l50r10_absE`), `fig4r50_sails_*` (positions) |
| d | sensitivity of the rescattered field to the lattice constant, \|d(E_sca·e)/dd\| / \|E_inc·e\| in % per nm, averaged over the thrusters of each column x = const, on the (∓2, 0) anomalies and away from them | `plot_fig4.panel_d`, `_dsens_curve` | `fig4r50_dsens_*` |
| e | change of the push on every thruster for a 0.5° sail tilt, at d = 2.09 µm (restoring) and 2.12 µm (anti-restoring) | `plot_fig4.panel_e` | `fig4r50_sails_*` (keys `d<d>_pos`, `d<d>_push_change`) |

`fig4_lib.py` is also imported by the scripts of Supplementary Notes 3–5 (`import fig4_lib as F`, or
`import plot_fig4 as U; U.F`); importing either module draws nothing. `fig4_lib.line_factor` gives the
ratio of the two anomalies' strengths quoted in the main text and Methods ("about ten times").
`fig4_lib.load()` checks every config field stored in the two `halftorque_*` files against
`fig4_lib.cfg_at`, which is built on `simulation/configs/optimized_disk_config.py`: a change of the
defaults in `simulation/config.py` makes it raise instead of silently drawing data of another model.

## Data files (`Data/`, NumPy `.npz`, SI units unless a key says otherwise)

Grid of the scans: 401 lattice constants d = 1.70–2.70 µm in 2.5 nm steps and 601 sail tilts
β = −15°…15° in 0.05° steps. **The figure shows d ≥ 1.80 µm only (361 of the 401 values;
`fig4_lib.D_MIN_UM`)**; the caches keep the whole range. Keys ending in `_fa0` / `_fa90` are the two
polarizations (E along x / along y); the key without suffix is their mean, which is what the figure uses.

Names: `fig4r50` marks data of Fig. 4 for the sail of radius 50 µm; `unpolcorr` the unpolarized beam with
the complete force model (`include_scattered_field_gradient` and `include_dipole_torque` on); `halftorque`
the files that hold the torque on the whole sail and on each half of it. `h205d331`, which appears in
`meta` and in the folder `h205d331/percell_unpol_corr_…` of the scan output (`percell`: one record per
thruster), is the thruster of the manuscript, a silicon disk of height 205 nm and diameter 331 nm.

**`halftorque_unpolcorr_disk_R50um_w300um_theta30_a1.7-2.7_n401_b-15-15_n601.npz`** (104 MB; coupled) and
**`halftorque_unpolcorr_unc_disk_..._n601.npz`** (104 MB; the same without coupling between thrusters)

| key | shape | content |
|---|---|---|
| `spacings_um`, `tilts_deg` | (401,), (601,) | d [µm], β [deg] |
| `F_total`, `tau_total` (+`_fa0`, `_fa90`) | (401, 601, 3) | force [N] and torque about the sail center [N m] on the whole sail, lab frame; the figure uses `tau_total[..., 1]` |
| `F_half_plus`, `F_half_minus`, `tau_half_plus`, `tau_half_minus` (+`_fa0`, `_fa90`) | (401, 601, 3) | the same summed over the thrusters with body x > 0 (the half a positive tilt lowers) and x < 0; thrusters on x = 0 belong to neither. Not used by the figure |
| `n_particles`, `n_half_plus`, `n_half_minus` | (401,) | number of thrusters N (2724 at d = 1.70 µm … 1084 at 2.70 µm) and per half |
| `meta` | JSON string | the grid, and `config`: the full simulation config of the scan (beam power 628.3 W; forces scale linearly with it) |

Two remarks on `meta`: `config` records one linear polarization (`field_angle` = π/2, the base config's
value) although the arrays without suffix are the mean of the two polarizations (see
`meta["polarization"]`); and the entries `server` and `server_dir`, which named the machine and
directory of the scan, hold the placeholders `compute-server` and `$LIGHTSAIL_DATA_DIR/...`. Every array
is bit-identical to the one the manuscript's figure was drawn from.

**`fig4r50_patch_response_unpolcorr_R50um_w300um_theta30_a1.7-2.7_n401.npz`** (116 MB)

| key | shape | content |
|---|---|---|
| `spacings_um`, `tilts_deg` (+`_fa0`, `_fa90`) | (401,), (601,) | the grid |
| `patches` | JSON string | the regions, body frame: name → (x/R, y/R, radius [µm]); `l50r10` is panel c's patch, `c50r10` its mirror image, `c75r8` a patch at 0.75 R, `half` the half x > 0 |
| `<region>_absE`, `_absB` (+`_fa0`, `_fa90`) | (401, 601) | mean over the region's thrusters of \|E_tot·e / E_inc·e\| and \|B_tot·b / B_inc·b\| (b = z × e), dimensionless |
| `<region>_absEM` (+`_fa0`, `_fa90`) | (401, 601) | mean of sqrt(u/u_inc), u the electromagnetic energy density at the thruster |
| `<region>_meanE` (+`_fa0`, `_fa90`) | (401, 601) complex | mean of the complex ratio E_tot·e / E_inc·e |
| `<region>_n` | (401,) | thrusters in the region |

E_tot, B_tot are the fields that drive each thruster (incident plus rescattered by all others), read off
the solved dipoles. The figure uses `l50r10_absE`.

**`fig4r50_sails_unpolcorr_R50um_w300um_theta30.npz`** (0.4 MB), for d = 2.0900 and 2.1200 µm
(prefix `d2.0900_`, `d2.1200_`; N = 1788 and 1748; each key also with `_fa0`, `_fa90`)

| key | shape | content |
|---|---|---|
| `pos` | (N, 3) | thruster positions, sail frame [m] |
| `push_change` | (N,) | 100 [F_i(β)·n(β) − F_z,i(0)] / mean_i F_z,i(0) at β = `tilt_c` = 0.5°, n the sail normal [%] (panel e) |
| `tau_c`, `tau_a`, `F0z_mean` | scalars | sail torque τ_y at the tilts `tilt_c`, `tilt_a` [N m]; mean push per thruster at β = 0 [N] |
| `six`, `r_low`, `r_rai`, `f_low`, `f_rai`, `em_low`, `em_rai` | (6, 3), (3,) | not drawn: six thrusters of the row y = 0 (x [µm], sail-frame F_x, F_z [N]) and the mean field ratios of the lowered / raised half at β = 0, `tilt_a`, `tilt_c` |
| `meta` | JSON string | the lattice constants and tilts |

**`fig4r50_dsens_unpolcorr_theta30.npz`** (4.4 MB), eight cases (d [µm], β [deg]) listed in `cases`:
(2.0, ∓3.65) and (2.3825, ±6.15) on the (∓2, 0) anomalies; (2.34, ±5.2) also on them (not drawn);
(2.2875, 11.55) and (2.25, 0) away from the anomalies

| key | shape | content |
|---|---|---|
| `cases`, `angles`, `fd_steps_um` | (8, 2), (2,), (2,) | the cases, the polarization angles [deg], the finite-difference steps [µm] |
| `d<d>_fa<a>_pos` | (N, 3) | thruster positions, sail frame [m] |
| `d<d>_fa<a>_b<β>_sE` | (N,) complex | E_sca·e / E_inc·e on each thruster |
| `..._dsE` | (N,) complex | exact derivative d(E_sca·e)/dd / (E_inc·e) at a fixed set of thrusters [1/m]; panel d shows its modulus × 1e-7 (% per nm), polarization-averaged |
| `..._fd5nm`, `..._fd2.5nm` | (N,) complex | the same by central differences of two full solves at d ± 5, ± 2.5 nm [1/m] (convergence record) |
| `..._p`, `..._dp` | (N, 3) complex | the electric dipoles [C m] and their derivative [C] |
| `..._p_resid` | scalar | relative difference between the dipoles re-solved in double precision and the scan's stored ones (9e-6 to 5e-5: the single precision of the stored ones) |

## Regenerating the data (`data_generation/`)

The scans solve a 6N × 6N coupled-dipole system (N ≈ 1100–2700) for each of 401 lattice constants and
need a many-core machine; steps 3 and 5 run anywhere. Environment variables:

| variable | meaning |
|---|---|
| `LIGHTSAIL_DATA_DIR` | directory on the compute machine that receives the scan output (≈ 47 GB) — required |
| `LIGHTSAIL_SERVER` | `user@host` of that machine, for step 3 run elsewhere (files fetched with `ssh … tar`); unset: local files |
| `LIGHTSAIL_SSH_KEY` | optional private-key file for that connection |
| `LIGHTSAIL_SIM_DIR` | optional: the `simulation/` folder, if the scripts are copied away from the repository |
| `FIG4R50_DIR`, `FIG4R50_SAILS` | used by `reduce_scan.py` (set by `run_reductions.sh`): the per-thruster files of one polarization; the lattice constants of the sails file |

```
export LIGHTSAIL_DATA_DIR=/path/to/scan_output
# 1a  coupled scan, both polarizations: run_tilt_scan.py, 16 workers x 20 BLAS threads, about 2 h
#     (114 min for 385 lattice constants on 320 cores); writes one per-thruster file per lattice constant
#     and polarization (50-65 MB each, about 47 GB in all, not shipped) and the sail's sums
sh manuscript/Fig4/data_generation/run_scan_coupled.sh
# 1b  the same without coupling: sums only, about 1 min (32 workers x 2 threads)
sh manuscript/Fig4/data_generation/run_scan_uncoupled.sh
# 2   reductions of the per-thruster files to the patch-field maps and the push-change maps:
#     reduce_scan.py once per polarization, 32 processes each, a few minutes
sh manuscript/Fig4/data_generation/run_reductions.sh
# 3   assemble four of the five files of Data/ (averages the two polarizations); a few minutes
python manuscript/Fig4/data_generation/assemble_caches.py            # [halftorque] [reduced] [--out-dir=<dir>]
# 4   lattice-constant sensitivity (panel d): lattice_sensitivity.py for the eight cases, each with the
#     +-5 and +-2.5 nm finite differences; about 1 min per case on 32 threads
sh manuscript/Fig4/data_generation/run_lattice_sensitivity.sh
# 5   merge the eight per-case files into Data/fig4r50_dsens_unpolcorr_theta30.npz
python manuscript/Fig4/data_generation/merge_lattice_sensitivity.py "$LIGHTSAIL_DATA_DIR"      # [<out.npz>] [--compare]
```

The numbers of processes and threads are the values used, on a 320-core machine; adjust them to yours:
`run_tilt_scan.py --workers=N --threads=N` (the launchers use its defaults, 16 × 20 with coupling and
32 × 2 without), `Pool(32)` in `reduce_scan.py` (32 single-threaded processes per polarization, the two
polarizations at once) and `OMP_NUM_THREADS=32` in `run_lattice_sensitivity.sh`.

**Warning:** steps 3 and 5 write into `Data/` by default and replace the shipped files. From the original
scan output they reproduce them exactly (see below); from a scan that was run again the results agree to
rounding but are not bit-identical. Give `--out-dir=<dir>` (step 3) or `<out.npz>` (step 5) to keep the
shipped files.

Each script's docstring gives its inputs, outputs and options. `run_tilt_scan.py` skips a lattice
constant whose sums exist, so a stopped scan resumes. The scripts need only `numpy`, `scipy` and
`simulation/`.

How far the shipped pipeline was checked against the shipped data:

- Step 3, run on the original scan output, reproduces the four files exactly (every array and `meta`).
- Step 5 on the eight original per-case files reproduces the fifth file exactly (125 arrays).
- Step 2 was re-run for d = 2.09 µm, both polarizations: the push-change map of panel e is reproduced
  exactly, the other reduced quantities to rounding (relative differences below 1e-15; another machine
  and BLAS).
- Steps 1, 2 and 4 were run end to end on a small sail (R = 8 µm) only; at full size they were not re-run.

Provenance: `run_tilt_scan.py` solved 385 of the 401 lattice constants. The other 16 had been solved
before with a driver that submits the same `diagnostics_runner.run_tilt_force_scan` call (same config)
through the job server; their sums were written from the saved per-thruster files (total force and
torque as returned by the solver; the per-half sums, not used by the figure, recomputed from the
per-thruster forces stored in single precision). That driver is not shipped: `run_tilt_scan.py` alone
produces the complete grid.

## Requirements

- Python 3.11 or later (run with 3.13) with numpy, scipy and matplotlib; the shipped figure and data were
  made with Python 3.13.5, numpy 2.3.1, scipy 1.16.0, matplotlib 3.10.3.
- `pdflatex` with the `standalone` and `tikz` packages, and `newtxtext`/`newtxmath` (fallback
  `mathptmx`), to assemble `fig4.tex` (MiKTeX 25.4 was used); `pdftoppm` (Poppler 24.04) for the PNG.
- Fonts: Times New Roman when it is installed, else STIX (the serif list in `fig4_lib.set_style`). Without
  Times New Roman the regenerated PDFs and PNG are not byte-identical to the shipped ones.
- `ssh` and `tar` only for step 3 with `LIGHTSAIL_SERVER` set.
