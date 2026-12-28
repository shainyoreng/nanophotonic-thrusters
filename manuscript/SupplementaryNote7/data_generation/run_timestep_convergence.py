"""Time-step convergence of the Fig. 3 dynamics (Supplementary Note 7, Section 4).

Re-integrates the launch of one Fig. 3 run with the fourth-order Runge-Kutta step of the paper
(5 us) and with half of it (2.5 us), from the same initial state and with the same configuration
(``note7_lib.sail_config``), and stores the rigid-body state every 5 us for both. The integration
calls ``integrator.integrator_step`` exactly as ``simulator.run_simulation`` does (same arguments,
one LU factorization for the whole run); only the per-thruster output of the simulator is left out.

Reads:   simulation/ (solver), nothing else.
Writes:  ../Data/timestep_convergence_sail<k>_<coupled|uncoupled>.npz with, for each step size
         (suffix _dt5us, _dt2p5us): t [s], r_com (T,3) [m], v_com (T,3) [m/s], q (T,4) scalar-last,
         omega_body (T,3) [rad/s]; plus the configuration as JSON and the wall time.
Run:     NOTE7_THREADS=16 python run_timestep_convergence.py <sail 1-4> <coupled|uncoupled> <t_end_ms> [out.npz]
Cost:    uncoupled runs take about a minute per simulated 10 ms on a laptop. A coupled run solves a
         6N x 6N system (N = 1748-1788) eight times per step: run it on a compute server (about 12 GB
         of memory; the two step sizes together cost three times the stored run per unit of
         simulated time).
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
from integrator import integrator_step, pack, unpack  # noqa: E402
from particles import init_particles  # noqa: E402

STEPS_S = {"dt5us": 5e-6, "dt2p5us": 2.5e-6}
STORE_S = 5e-6


def integrate(cfg, particles, cache, t_end: float) -> dict:
    """The simulator's loop: state_k -> state_{k+1} = integrator_step(t_{k+1}, state_k, dt, ...)."""
    dt = cfg.dt
    n_steps = int(round(t_end / dt))
    every = int(round(STORE_S / dt))
    state = pack(np.asarray(cfg.initial_position, float), np.asarray(cfg.initial_velocity, float),
                 np.asarray(cfg.initial_orientation_quat, float),
                 np.asarray(cfg.initial_angular_velocity, float))
    rows = [(0.0, state.copy())]
    for step in range(1, n_steps + 1):
        state = integrator_step(step * dt, state, dt, cfg, particles, (0.0, 0.0), cache)
        if step % every == 0:
            rows.append((step * dt, state.copy()))
        if step % 100 == 0:
            print(f"  dt = {dt * 1e6:g} us: step {step}/{n_steps}", flush=True)
    t = np.array([r[0] for r in rows])
    s = np.array([r[1] for r in rows])
    r_com, v_com, q, omega = s[:, 0:3], s[:, 3:6], s[:, 6:10], s[:, 10:13]
    return {"t": t, "r_com": r_com, "v_com": v_com, "q": q, "omega_body": omega}


def main(sail: int, coupled: bool, t_end_ms: float, out_path: Path):
    base = L.sail_config(sail, coupled)
    particles = init_particles(base)
    t0 = time.time()
    cache = build_cda_matrix_cache(particles, base) if coupled else None
    out = {"sail": sail, "coupled": coupled, "t_end_ms": t_end_ms, "n_particles": len(particles["pos_body"]),
           "config_json": json.dumps(base.to_json_dict()), "seconds_cache": time.time() - t0}
    for tag, dt in STEPS_S.items():
        t1 = time.time()
        res = integrate(base.with_updates(dt=dt), particles, cache, t_end_ms * 1e-3)
        for k, v in res.items():
            out[f"{k}_{tag}"] = v
        out[f"seconds_{tag}"] = time.time() - t1
        print(f"sail {sail} {'coupled' if coupled else 'uncoupled'} {tag}: {time.time() - t1:.0f} s", flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **out)
    print("wrote", out_path.name)


if __name__ == "__main__":
    _sail, _coupled, _t_end = int(sys.argv[1]), sys.argv[2] == "coupled", float(sys.argv[3])
    _name = f"timestep_convergence_sail{_sail}_{'coupled' if _coupled else 'uncoupled'}.npz"
    main(_sail, _coupled, _t_end, Path(sys.argv[4]) if len(sys.argv) > 4 else L.DATA / _name)
