# Fig. 3 – Coupling reverses the stability of the sail

One figure, 183 mm wide, for a sail of radius R = 50 µm that carries the thrusters of Table 1
in an unpolarized collimated Gaussian beam (w0 = 300 µm, 628 W, λ0 = 1064 nm).

| Panel (as lettered in the figure) | Content | Drawn from |
|---|---|---|
| a | Schematic: independent thrusters and coupled thrusters | nothing (drawn) |
| b | In-plane force on every thruster of sail 4 at the equilibrium, without and with coupling | `Data/inplane_force_sail4.npz` |
| c | Stability map in the plane (thruster tilt θ, lattice constant d) from the linearized dynamics, without and with coupling, with the four sails marked | `Data/stability_boundaries.npz` |
| d | Simulated motion of the four sails, each without and with coupling: six snapshots per run, colored by the dipole strength of every thruster relative to the snapshot mean | the eight `Data/sail*.h5` |

The four sails:

| Sail | d (µm) | θ (deg) | Thrusters N | Without coupling | With coupling |
|---|---|---|---|---|---|
| 1 | 2.12 | 22 | 1748 | unstable | unstable |
| 2 | 2.12 | 30 | 1748 | stable | unstable |
| 3 | 2.09 | 22 | 1788 | unstable | stable |
| 4 | 2.09 | 30 | 1788 | stable | stable |

The verdicts of the simulated runs (panel d) and of the linear analysis (panel c) agree for
all eight cases; `plot_fig3.py` prints both.

## Files

```
plot_fig3.py              draws the figure (entry point)
fig3_lib.py               library of plot_fig3.py: layout constants, reduction of a trajectory
                          to snapshots, drawing helpers; not a script
Data/                     everything the figure is drawn from (described below)
data_generation/
    make_run_configs.py           writes the two run-configuration files of Data/
    run_time_domain.py            runs a batch of time-domain simulations (the eight .h5 files)
    run_sails1_4.sh, run_sails2_3.sh   launchers of the two batches
    bisect_stability_boundaries.py     the bisections behind Data/stability_boundaries.npz
Results/
    fig3.pdf              the figure as used in the manuscript (vector; rasters at 600 dpi)
    fig3.png              300 dpi preview
```

## Drawing the figure

```
python manuscript/Fig3/plot_fig3.py
```

About 15 s on a laptop (50 s on a first run). It reads only `Data/` and writes `Results/fig3.pdf` and `Results/fig3.png`
(replacing the files there). No job server and no `server_config.py` are needed.

### Snapshot times

Each stack of panel d shows six snapshots at equally spaced nominal times, which are the
printed labels. For the four stable runs the sample that is drawn is a stored sample within
±0.6 ms of the nominal time, so that the snapshots do not all fall on the same phase of the
oscillation. These samples were drawn at random when the figure was made and are fixed in
`fig3_lib.SNAPSHOT_SAMPLES`; they are (time of the drawn sample in ms, counted like the
labels):

| Stack | Labels 0, 10, 20, 30, 40, 50 ms are drawn from |
|---|---|
| sail 2, without coupling | 0.1, 10.3, 19.5, 29.9, 39.7, 49.9 |
| sail 3, with coupling | 0.2, 10.3, 19.9, 30.1, 39.5, 49.5 |
| sail 4, without coupling | 0.2, 9.6, 19.5, 30.5, 40.2, 49.9 |
| sail 4, with coupling | 0.0, 9.4, 20.0, 29.9, 40.2, 49.9 |

The unstable runs are drawn exactly at their nominal times. `plot_fig3.py` therefore gives the
same output on every run, and its `fig3.png` is identical, byte for byte, to the file in
`Results/`.

The times printed in panel d are counted from the first stored sample of each run, which is
0.1 ms after launch.

## Data

All files are in SI units unless a key name says otherwise. In the configuration,
`theta` is the tilt of the thruster axis in radians with the opposite sign to the θ of the
manuscript (θ = 22° inward is `theta = -0.384`).

### The eight trajectories (`sail<k>_d<d>_theta<θ>_{uncoupled,coupled}.h5`)

`sail3_d2p09_theta22_coupled.h5` is sail 3 (d = 2.09 µm, θ = 22°) with coupling, and so on.
Each file is the unmodified output of `simulation/simulator.py` (written by
`simulation/storage.py`) and can be read with `storage.load_simulation(path)` or directly
with h5py. T is the number of stored samples, N the number of thrusters.

| Dataset | Shape | Unit | Content |
|---|---|---|---|
| `time/t` | (T,) | s | time since launch of each stored sample; the first is 1e-4 |
| `sail_state/r_com` | (T, 3) | m | center of mass, lab frame (beam along +z, axis at x = y = 0) |
| `sail_state/v_com` | (T, 3) | m/s | velocity of the center of mass |
| `sail_state/q` | (T, 4) | – | orientation quaternion, scalar last [qx, qy, qz, qw] |
| `sail_state/omega_body` | (T, 3) | rad/s | angular velocity in the body frame |
| `forces/F_total` | (T, 3) | N | total optical force, lab frame |
| `forces/tau_total` | (T, 3) | N m | total optical torque about the center of mass, lab frame |
| `forces/F_particle` | (T, N, 3) | N | force on every thruster, lab frame |
| `forces/energy_kinetic` | (0,) | – | empty (not written by these runs) |
| `dipoles/p_real`, `dipoles/p_imag` | (T, N, 3) | C m | induced electric dipole of every thruster (complex amplitude, lab frame) |
| `dipoles/m_real`, `dipoles/m_imag` | (T, N, 3) | A m² | induced magnetic dipole of every thruster |
| `field/extinction_cross_section` | (T,) | m² | extinction cross-section of the sail |
| `particles/pos_body` | (N, 3) | m | thruster positions in the body frame (fixed) |
| `particles/n_e`, `particles/n_m` | (N, 3) | – | body-frame axes of the solver's two-axis particle model; not used by the thruster model, whose axis is set by `theta` of the configuration |
| `metadata/config_json` | string | | the complete configuration of the run (JSON) |
| `metadata/dt_sim`, `metadata/dt_save` | scalar | s | integration step (5e-6) and storage interval (1e-4) |
| `metadata/n_particles` | scalar | | N |
| `metadata/creation_timestamp`, `metadata/simulation_name` | string | | UTC time of the run; empty name |

The (T, N, 3) datasets are gzip-compressed (level 4), one chunk per stored sample. The beam is
unpolarized: forces and torques are the mean of the solutions for the two orthogonal linear
polarizations, and the stored dipoles are those of the solution with the field along x. The
color of panel d is |p| of each thruster divided by its mean over the sail in that snapshot.

Every run starts 5 µm off the beam axis along x, tilted by 0.5° about y, at rest. What each
file holds (times since launch):

| File | T | Last sample (ms) | How the run ended | Tilt passes 45° (ms) | Offset passes R / 3R / w0 (ms) |
|---|---|---|---|---|---|
| `sail1_..._uncoupled` | 130 | 13.0 | automatic stop | 2.0 | 2.4 / 2.7 / 3.2 |
| `sail1_..._coupled` | 233 | 23.3 | automatic stop | 0.7 | 0.5 / 1.3 / 2.5 |
| `sail2_..._uncoupled` | 500 | 50.0 | full length | – | – |
| `sail2_..._coupled` | 62 | 6.2 | stopped by hand | 0.8 | 0.5 / 1.4 / 2.5 |
| `sail3_..._uncoupled` | 115 | 11.5 | automatic stop | 2.0 | 2.4 / 2.7 / 3.1 |
| `sail3_..._coupled` | 500 | 50.0 | full length | – | – |
| `sail4_..._uncoupled` | 500 | 50.0 | full length | – | – |
| `sail4_..._coupled` | 500 | 50.0 | full length | – | – |

The automatic stop (`auto_stop_sail_when_escaping`) ends a run once the sail is
10 w0 + R = 3.05 mm from the beam axis. The run of sail 2 with coupling was stopped by hand
at 6.2 ms, when the sail was 0.89 mm from the axis (three beam radii) and tumbling; it is
complete up to that time. Panel d draws an unstable run until its offset passes 3R. The stable
runs stay within 8.6 µm of the axis (without coupling) and 5.0 µm (with coupling).

### `run_configs_sails1_4.json`, `run_configs_sails2_3.json`

The configurations of the eight runs: `{run name: {field: value}}`, four runs per file, 70
fields each, in the form accepted by `SimulationConfig().with_updates(**fields)`. The run
names are the names of the `.h5` files. The two files are the two batches in which the runs
were made. `plot_fig3.py` reads one entry for the sail radius and beam of the drawing; every
`.h5` file carries the same configuration in `metadata/config_json`.

Main settings: RK4 with a 5 µs step, a sample stored every 0.1 ms, 50 ms;
`polarization = "unpolarized"`; collimated Gaussian beam; `include_scattered_field_gradient`
and `include_dipole_torque` on; no spin; sail mass 2.47e-12 kg (areal density of
`simulation/configs/optimized_disk_config.py` times πR²).

### `stability_boundaries.npz` (panel c)

| Key | Shape | Content |
|---|---|---|
| `theta_rows` | (9,) | θ of the bisections in d: 18, 20, …, 34 deg |
| `d_hi`, `d_lo` | (9,) | with coupling, the sail is stable for `d_lo` < d < `d_hi` (µm) at each θ |
| `d_cols` | (5,) | d of the bisections in θ: 2.085, 2.095, …, 2.125 µm |
| `theta_c` | (5,) | without coupling, the sail is stable for θ > `theta_c` (deg) at each d |
| `history_d_hi`, `history_d_lo` | (9, 7, 3) | per bisection and step: value tried (µm), stable (1 or 0), max Re λ / max \|λ\| |
| `history_theta_c` | (5, 7, 3) | the same for θ; the value tried is the configuration's `theta` in deg, i.e. −θ |
| `d_range`, `theta_range` | (2,) | the window of the map |
| `dtheta_deg` | scalar | tilt step of the finite differences (0.05 deg) |
| `cases` | (4, 3) | not used |

A boundary value is the midpoint of the last bracket of a seven-step bisection: ±0.06 nm for
`d_hi`, ±0.08 nm for `d_lo`, ±0.06° for `theta_c`. Result: `d_hi` = 2.1074–2.1082 µm,
`d_lo` = 2.0801–2.0844 µm (below the window of the map for every θ), `theta_c` = 25.94° at
all five d.

### `inplane_force_sail4.npz` (panel b)

`pos_um` (1788, 2): thruster positions in µm; `F_nc`, `F_wc` (1788, 3): force on every
thruster in N, without and with coupling, for sail 4 centered on the beam axis and level, mean
of the two polarizations. The largest in-plane force is 1.02e-12 N without coupling and
3.03e-12 N with it.

## Regenerating the data

None of this is needed to draw the figure. All of it uses the solver in `simulation/`.

**Run configurations.** `python manuscript/Fig3/data_generation/make_run_configs.py` builds the eight
configurations from `simulation/configs/optimized_disk_config.py` and the overrides listed in
the script, and writes the two JSON files; `--check` compares them field by field with the
files in `Data/` (they are identical), `--out DIR` writes elsewhere; without either option the two files of
`Data/` are rewritten (with identical text).

**Time-domain runs.** On a Linux machine with the repository:

```
sh manuscript/Fig3/data_generation/run_sails1_4.sh
sh manuscript/Fig3/data_generation/run_sails2_3.sh
```

or directly `python3 manuscript/Fig3/data_generation/run_time_domain.py <configs.json> <out_dir>`.
Each launcher runs its four simulations at once, each with `RUN_THREADS` = 64 BLAS threads
(4 processes × 64 threads: the values used, on a 320-core server; change `RUN_THREADS` in the
launcher to suit your machine). The runs are written as `<run name>.h5` to
`$LIGHTSAIL_DATA_DIR/sails1_4/out/` and `$LIGHTSAIL_DATA_DIR/sails2_3/out/`; if the variable is
not set, to `lightsail_data/sails1_4/out/` and `lightsail_data/sails2_3/out/` under the directory
the launcher is started from. Logs and status files are written next to `out/`. Nothing is
written into `Data/`: to redraw the figure from new runs, copy the `.h5` files there (new runs
are not bit-identical to the shipped ones). Wall time on a 320-core server: about 1 min for a run without coupling that leaves the beam (11–13 ms
simulated) and about 3 min for a full 50 ms run without coupling; 43 min for sail 1 with
coupling (23.3 ms simulated) and 86–89 min for a full 50 ms run with coupling. The shipped run
of sail 2 with coupling was ended by hand at 6.2 ms; run again, it continues until the
automatic stop.

**Stability boundaries.** `python manuscript/Fig3/data_generation/bisect_stability_boundaries.py` prints
the boundaries of the shipped file. With `--recompute` it submits 23 `critical_bisection`
jobs (18 with coupling, 5 without; 7 stability verdicts each; 8 jobs at a time, 48 BLAS
threads each: the values used, `CONCURRENCY` and `THREADS_PER_JOB` at the top of the script;
adjust them to your machine) to a job server and rewrites the file. This needs the job server of
`simulation/server/` running on a machine of yours and a `simulation/server_config.py` made
from `simulation/server_config.example.py`; see `simulation/README.md`.
**Warning:** `--recompute` replaces `Data/stability_boundaries.npz` unless `--out FILE` is given.
A recomputed file agrees with the shipped one to rounding (the stored eigenvalues depend on the
machine and its BLAS) but is not bit-identical.

**Forces of panel b.** If `Data/inplane_force_sail4.npz` is absent, `plot_fig3.py` computes
it with two `disk_response_point` jobs (sail 4 without and with coupling) on the same job
server (entry `CPU_SERVER` of `server_config.py`, 64 BLAS threads per job: the values used) and
stores it.

The bisections and the forces of panel b were not timed.

## Requirements

Python 3.11 or later (run with 3.13) with numpy, scipy, matplotlib and h5py (the shipped figure
was made with numpy 2.3, scipy 1.16, matplotlib 3.10, h5py 3.15), and the modules `config`,
`storage` and `fields` of `simulation/`.

Fonts: the first installed font of the list in `fig3_lib` (TeX Gyre Termes, Liberation Serif,
Times New Roman, DejaVu Serif); the shipped figure is set in Times New Roman. With another font
the regenerated PDF and PNG are not byte-identical to the shipped ones.
