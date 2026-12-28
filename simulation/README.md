# simulation

Coupled-dipole simulation of a rigid sail covered with nanophotonic thrusters in a laser
beam: the self-consistent electric and magnetic dipoles of all thrusters, the optical force
and torque on each, and the rigid-body motion of the sail. The scripts in `manuscript/`
import these modules.

`MODEL.md` is the technical reference (physics, units, formulas, configuration fields, file
formats, job kinds); it starts with the list of options that the manuscript uses.

The modules import each other by plain name (`import config`), so this folder has to be on
`sys.path`. The commands below are written for the repository root: the command-line programs
find their folder themselves, and the Python examples start by putting it on `sys.path`.

## 1. Contents

| file | content |
|---|---|
| `config.py` | `SimulationConfig`: every parameter of a calculation |
| `configs/optimized_disk_config.py` | the thruster of the manuscript (silicon disk, radius 165.5 nm, height 205 nm, 1064 nm) with base beam and sail values |
| `constants.py` | physical constants (SI) |
| `particles.py` | thruster positions and orientations on the sail |
| `fields.py` | incident beam and its gradient |
| `polarizability.py` | polarizability models |
| `cda_solver.py` | Green's tensors, coupled-dipole solve, cached factorization, scattered fields |
| `forces.py` | optical forces and torques |
| `integrator.py` | one evaluation of the whole pipeline; rigid-body integrators |
| `relativity.py`, `quaternion.py` | field boost and Doppler shift; quaternion helpers |
| `simulator.py` | time-domain run (function and command line) |
| `storage.py` | HDF5 output: writer and `load_simulation` |
| `diagnostics_runner.py` | calculations without time stepping: stiffnesses and stability, per-thruster response, bisection for a stability boundary, tilt scans (function and command line) |
| `connection.py`, `server/` | optional job runner: local subprocesses or a remote server |
| `server_config.example.py` | template for the settings of a remote server |

## 2. Running a time-domain simulation

From Python:

```python
import sys
sys.path.insert(0, "simulation")           # from the repository root
import numpy as np
from configs.optimized_disk_config import config
from simulator import run_simulation
from storage import load_simulation

cfg = config.with_updates(
    sail_radius=8e-6, particle_spacing=2.12e-6, theta=float(np.radians(-22.0)),
    polarization="unpolarized",
    include_scattered_field_gradient=True, include_dipole_torque=True,
    initial_position=[1e-6, 0.0, 0.0],
    dt=5e-6, dt_save=1e-5, simulation_time=1e-3)
run_simulation(cfg, "run.h5")
run = load_simulation("run.h5")        # dict: t, r_com, q, F_total, tau_total, p, m, ...
```

This small sail (44 thrusters) runs in seconds. The mass and inertia of the base config
belong to its own 25 µm sail; set `mass` and `moment_of_inertia` when the sail radius
changes (MODEL.md, "Settings used for the manuscript"). The sails of the manuscript have a radius of
50 µm, about 1800 thrusters and a 10800 x 10800 dense complex system: several GB of memory
and a multi-core machine.

From the command line, with the configuration as a JSON file of overrides of the
`SimulationConfig` defaults (`config.to_json_dict()` writes a complete one):

```
python -c "import sys, json; sys.path.insert(0, 'simulation'); from configs.optimized_disk_config import config; json.dump(config.to_json_dict(), open('my_config.json', 'w'))"
python simulation/simulator.py --config-json-file my_config.json --output run.h5 --name my_run
```

Progress is printed as one JSON object per line. The output is `run.h5` (layout in MODEL.md
Section 11) and a text copy of the configuration, `run.config.json`. The first record is
taken after the first saving interval; the initial state is not stored.

`--config-json '<json>'` passes the overrides inline instead. In Windows shells the quoting
of the embedded double quotes is unreliable; use `--config-json-file` there.

## 3. Running a diagnostics job

Every job kind is a function `run_<kind>(config, ...)` in `diagnostics_runner.py` that
returns a dict:

```python
import sys
sys.path.insert(0, "simulation")           # from the repository root
import numpy as np
from configs.optimized_disk_config import config
import diagnostics_runner as dr

cfg = config.with_updates(sail_radius=8e-6, particle_spacing=2.12e-6,
                          theta=float(np.radians(-22.0)), initial_position=[0.0, 0.0, 0.0],
                          include_scattered_field_gradient=True, include_dipole_torque=True)
res = dr.run_stiffness_point(cfg, dtheta_rad=np.radians(0.05))
print(res["k_dd"], res["k_bb"], dr._bisection_measure(res, "unpolarized"))
```

The same from the command line, the result written as JSON:

```
python simulation/diagnostics_runner.py --kind stiffness_point --config-json-file my_config.json --output stiffness.json
python simulation/diagnostics_runner.py --kind critical_bisection --config-json-file my_config.json --output boundary.json \
    --params-json '{"axis": "theta", "lo": -40, "hi": -10, "steps": 7, "criterion": "unpolarized", "dtheta_deg": 0.05}'
```

(`--params-json` is quoted here for a POSIX shell; adapt the quoting in other shells, or call
the function from Python.)

`diagnostics_runner.from_jsonable(json.load(open("stiffness.json")))` restores NumPy arrays,
complex ones included. The kinds used for the manuscript are `stiffness_point`,
`disk_response_point`, `critical_bisection` and `tilt_force_scan`; their arguments and
results are described in MODEL.md Section 18.

The kinds of the local-periodic approximation (`lpa_tilt_force_scan`, and `method="lpa"` of
`run_stiffness_point`) need a module `periodic_cda` that is not part of this repository.

## 4. Job runner (optional)

`connection.py` runs the two programs above as tracked jobs, with one interface for two
back ends (MODEL.md Section 16):

```python
import os
import sys
sys.path.insert(0, "simulation")           # from the repository root
from connection import LocalConnection
from diagnostics_runner import from_jsonable

conn = LocalConnection(jobs_dir=os.path.abspath("jobs"))   # jobs are local subprocesses
job = conn.submit_diagnostic("tilt_force_scan", cfg.to_json_dict(),
                             params={"tilts_deg": [-0.5, 0.0, 0.5], "per_half": True,
                                     "field_angles_deg": [0, 90]})
conn.stream_progress(job, lambda event: None)              # blocks until the job has ended
res = from_jsonable(conn.get_diagnostic_result(job))
conn.delete_job(job)
```

`conn.submit(cfg.to_json_dict(), name=...)` starts a time-domain run in the same way and
`conn.download(job, "run.h5")` fetches its output. `jobs_dir` must be an absolute path (the
jobs run with this folder as working directory); without it the jobs go to `jobs/` in this
folder. `cfg` is the configuration of Section 3.

**Remote server.** To run the jobs on another machine, copy this folder there, install the
server packages, and start, from inside that copy,

```
uvicorn server.api:app --host 0.0.0.0 --port 8765 --workers 1
```

The server has no authentication: keep its port closed to the network and reach it through
SSH only. On the client, copy `server_config.example.py` to `server_config.py`, fill in the
host, the account and the key, and connect through an SSH tunnel:

```python
import sys
sys.path.insert(0, "simulation")           # from the repository root
import server_config
from connection import ServerConnection

s = server_config.CPU_SERVER
conn = ServerConnection(s.host, s.user, port=s.local_port, remote_port=s.remote_port,
                        key_path=s.ssh_key)
if not conn.connect(timeout=30):
    raise RuntimeError(f"cannot reach {s.host}")
```

after which `conn` is used exactly like the local one. The server runs its own copy of this
folder: update it and restart the server after changing any module.

**What needs `server_config.py`.** Only scripts that send jobs to a remote server, i.e. some
of the `data_generation` scripts in `manuscript/` and the plotting code paths that recompute
a missing data file. No module of this folder imports it: the physics modules,
`simulator.py`, `diagnostics_runner.py`, `connection.py` (including `LocalConnection`) and
all plotting from the shipped data work without it. `server_config.py` holds host and
account names and should not be committed.

## 5. Requirements

Python 3.11 or later (run with 3.13) with numpy, scipy and h5py; `requests` for `connection.py`; `fastapi` and
`uvicorn` on the machine that runs the server. Tested versions are in `requirements.txt` at
the repository root.
