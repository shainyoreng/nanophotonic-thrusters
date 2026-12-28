"""Stiffness blocks of the four sails of Fig. 3 at equilibrium, with and without coupling, for an
unpolarized beam evaluated in the two ways used in the paper (Supplementary Note 7, Sections 3 and 5).

For each sail (d, theta) and each model (coupled / uncoupled) the script calls
``diagnostics_runner.run_stiffness_point`` (displacement step 0.01 w0, tilt step 0.05 deg) twice:

  direct   ``polarization="unpolarized"``: every force and torque is the mean of two solves with E
           along x and E along y (the treatment of the time-domain runs and of the tilt maps);
  linear   one linear polarization, E along y (``field_angle`` = 90 deg): its (x, beta) and
           (y, alpha) blocks, from which the stability map forms the unpolarized block
           (``note7_lib.unpolarized_block``).

Both calls of a coupled sail share one LU factorization and one set of gradient operators
(``cda_solver.build_cda_matrix_cache``). It also evaluates the net force and torque at the launch
state of the Fig. 3 runs (5 um off axis along x, tilted 0.5 deg about y), whose components F_y,
tau_x and tau_z vanish by mirror symmetry and therefore measure the numerical asymmetry of the solve.

Reads:   simulation/ (solver), nothing else.
Writes:  ../Data/sail_stiffness.json  (or the path given as first argument)
Run:     NOTE7_THREADS=32 python run_sail_stiffness.py [out.json]
Cost:    each coupled sail needs a 6N x 6N complex LU with N = 1748-1788 (about 12 GB of memory and
         a few minutes on 32 cores); run it on a compute server. The uncoupled part takes seconds.
"""
import json
import os
import sys
import time

THREADS = os.environ.get("NOTE7_THREADS", "8")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = THREADS

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import note7_lib as L  # noqa: E402  (puts simulation/ on sys.path)
from cda_solver import build_cda_matrix_cache  # noqa: E402
from diagnostics_runner import run_stiffness_point  # noqa: E402
from integrator import compute_diagnostics, pack  # noqa: E402
from particles import init_particles  # noqa: E402

KEYS = ("k_dd", "k_db", "k_bd", "k_bb", "k_yy", "k_ya", "k_ay", "k_aa", "Fx0", "tauy0", "Fy0", "taux0",
        "Fz", "dx", "dtheta", "n_particles", "max_real_no_spin", "max_real_out_of_plane")


def main(out_path: Path):
    out = {"R_um": L.R_UM, "w0_um": L.W0_UM, "dtheta_deg": L.DTHETA_DEG, "threads": THREADS, "sails": {}}
    for sail, (d, th) in L.SAILS.items():
        for coupled in (False, True):
            t0 = time.time()
            cfg_u = L.equilibrium_config(d, th, coupled, polarization="unpolarized", field_angle_deg=0.0)
            cfg_l = L.equilibrium_config(d, th, coupled, polarization="linear", field_angle_deg=90.0)
            particles = init_particles(cfg_u)
            cache = build_cda_matrix_cache(particles, cfg_u) if coupled else None
            t_cache = time.time() - t0
            step = float(np.radians(L.DTHETA_DEG))
            res_u = run_stiffness_point(cfg_u, matrix_cache=cache, particles=particles, dtheta_rad=step)
            res_l = run_stiffness_point(cfg_l, matrix_cache=cache, particles=particles, dtheta_rad=step)
            # net force and torque at the launch state of the time-domain run
            run_cfg = L.sail_config(sail, coupled)
            state = pack(np.asarray(run_cfg.initial_position, float), np.zeros(3),
                         np.asarray(run_cfg.initial_orientation_quat, float), np.zeros(3))
            diag = compute_diagnostics(0.0, state, run_cfg, particles, matrix_cache=cache)
            name = f"sail{sail}_{'coupled' if coupled else 'uncoupled'}"
            out["sails"][name] = {
                "sail": sail, "d_um": d, "theta_deg": th, "coupled": coupled,
                "mass": float(cfg_u.mass), "i_xx": float(cfg_u.moment_of_inertia[0, 0]),
                "direct_unpolarized": {k: float(res_u[k]) for k in KEYS},
                "linear_E_along_y": {k: float(res_l[k]) for k in KEYS},
                "launch_F_total": [float(v) for v in diag["F_total"]],
                "launch_tau_total": [float(v) for v in diag["tau_total"]],
                "seconds_cache": t_cache, "seconds_total": time.time() - t0}
            print(f"{name}: N = {res_u['n_particles']}, {time.time() - t0:.0f} s", flush=True)
            del cache
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, indent=1), newline="\n")
    print("wrote", out_path.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else L.DATA / "sail_stiffness.json")
