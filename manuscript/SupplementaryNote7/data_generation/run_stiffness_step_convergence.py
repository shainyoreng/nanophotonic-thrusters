"""Dependence of the stiffness blocks of the four Fig. 3 sails on the finite-difference steps
(Supplementary Note 7, Section 5).

For each sail (d, theta), with and without coupling, the script evaluates the eight stiffnesses of
one linear polarization (E along y, the treatment of the stability map) with
``diagnostics_runner.run_stiffness_point`` for three sizes of the two steps: the ones of the paper
(displacement 0.01 w0 = 3 um, tilt 0.05 deg), half of them and twice them. The displacement step
is the solver constant ``diagnostics_runner.JACOBIAN_DX_FRACTION_OF_WAIST``, which is set here for
the duration of each call. All three evaluations of a coupled sail share one LU factorization.

Reads:   simulation/ (solver), nothing else.
Writes:  ../Data/stiffness_step_convergence.json  (or the path given as first argument)
Run:     NOTE7_THREADS=32 python run_stiffness_step_convergence.py [out.json]
Cost:    as run_sail_stiffness.py (one 6N x 6N complex LU per coupled sail, about 12 GB of memory):
         run it on a compute server.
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
import diagnostics_runner  # noqa: E402
from cda_solver import build_cda_matrix_cache  # noqa: E402
from particles import init_particles  # noqa: E402

SCALES = (0.5, 1.0, 2.0)                 # multiples of the steps of the paper
DX_FRACTION = 0.01                        # displacement step of the paper, in units of w0
KEYS = ("k_dd", "k_db", "k_bd", "k_bb", "k_yy", "k_ya", "k_ay", "k_aa", "dx", "dtheta", "n_particles")


def main(out_path: Path):
    assert diagnostics_runner.JACOBIAN_DX_FRACTION_OF_WAIST == DX_FRACTION
    out = {"R_um": L.R_UM, "w0_um": L.W0_UM, "dx_fraction_of_w0": DX_FRACTION, "dtheta_deg": L.DTHETA_DEG,
           "scales": list(SCALES), "sails": {}}
    for sail, (d, th) in L.SAILS.items():
        for coupled in (False, True):
            t0 = time.time()
            cfg = L.equilibrium_config(d, th, coupled, polarization="linear", field_angle_deg=90.0)
            particles = init_particles(cfg)
            cache = build_cda_matrix_cache(particles, cfg) if coupled else None
            rows = {}
            for scale in SCALES:
                diagnostics_runner.JACOBIAN_DX_FRACTION_OF_WAIST = DX_FRACTION * scale
                try:
                    res = diagnostics_runner.run_stiffness_point(
                        cfg, matrix_cache=cache, particles=particles,
                        dtheta_rad=float(np.radians(L.DTHETA_DEG * scale)))
                finally:
                    diagnostics_runner.JACOBIAN_DX_FRACTION_OF_WAIST = DX_FRACTION
                rows[f"{scale:g}"] = {k: float(res[k]) for k in KEYS}
            name = f"sail{sail}_{'coupled' if coupled else 'uncoupled'}"
            out["sails"][name] = {"sail": sail, "d_um": d, "theta_deg": th, "coupled": coupled, "steps": rows}
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)
            del cache
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, indent=1), newline="\n")
    print("wrote", out_path.name)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else L.DATA / "stiffness_step_convergence.json")
