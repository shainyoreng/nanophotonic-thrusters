"""Stiffnesses of the independent-thruster sail versus the thruster tilt theta (Supplementary
Note 7, Section 6; data of Supplementary Fig. "uncoupled theta range").

The sail of Fig. 3 (R = 50 um, w0 = 300 um, simulation/configs/optimized_disk_config.py) without
coupling: every thruster responds to the beam alone, so each point is N independent 6 x 6 products
and no linear system. For one linear polarization (E along y) the script evaluates, on a grid of
theta and for two lattice constants, the four (x, beta) and the four (y, alpha) stiffnesses with
``diagnostics_runner.run_stiffness_point`` (displacement step 0.01 w0, tilt step 0.05 deg; each
dipole's own torque included). The unpolarized blocks are formed from these eight numbers by
``note7_lib.unpolarized_block`` in ``uncoupled_theta_range.py``.

Reads:   simulation/ (solver), nothing else.
Writes:  ../Data/uncoupled_theta_scan.json  (or the path given as first argument)
Run:     python run_uncoupled_theta_scan.py [out.json]        (about one minute on a laptop)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "simulation"))
import numpy as np  # noqa: E402
import importlib.util  # noqa: E402
from diagnostics_runner import run_stiffness_point  # noqa: E402

R_UM, W0_UM = 50.0, 300.0
SPACINGS_UM = (2.08, 2.13)
THETAS_DEG = np.round(np.r_[np.arange(0.0, 90.01, 1.0), np.arange(30.0, 36.0, 0.1),
                            np.arange(54.0, 62.0, 0.1)], 4)
THETAS_DEG = np.unique(THETAS_DEG)
DTHETA_DEG = 0.05

spec = importlib.util.spec_from_file_location("cfgmod", str(REPO / "simulation" / "configs" / "optimized_disk_config.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
r = R_UM * 1e-6
base = mod.config.with_updates(
    sail_radius=r, beam_waist=W0_UM * 1e-6, mass=mod.AREAL_DENSITY * np.pi * r ** 2,
    moment_of_inertia=np.diag([0.25, 0.25, 0.5]) * mod.AREAL_DENSITY * np.pi * r ** 4,
    enable_particle_coupling=False, initial_position=[0.0, 0.0, 0.0],
    # each dipole's own torque; with no rescattered field the scattered-field gradient is absent
    include_dipole_torque=True,
    initial_orientation_quat=[0.0, 0.0, 0.0, 1.0], initial_velocity=[0.0, 0.0, 0.0],
    initial_angular_velocity=[0.0, 0.0, 0.0])
keys = ("k_dd", "k_db", "k_bd", "k_bb", "k_yy", "k_ya", "k_ay", "k_aa",
        "max_real_no_spin", "max_real_out_of_plane", "max_real_both", "n_particles")
out = {"R_um": R_UM, "w0_um": W0_UM, "field_angle_deg": float(np.degrees(base.field_angle)),
       "mass": float(base.mass), "i_yy": float(base.moment_of_inertia[1, 1]),
       "dtheta_deg": DTHETA_DEG, "thetas_deg": THETAS_DEG.tolist(), "rows": {}}
for d in SPACINGS_UM:
    rows = {k: [] for k in keys}
    for th in THETAS_DEG:
        cfg = base.with_updates(particle_spacing=d * 1e-6, theta=float(np.radians(-th)))
        res = run_stiffness_point(cfg, dtheta_rad=np.radians(DTHETA_DEG))
        for k in keys:
            rows[k].append(float(res[k]))
    out["rows"][f"{d:.4f}"] = rows
    print(f"d = {d}: done", flush=True)
out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "Data" / "uncoupled_theta_scan.json"
with open(out_path, "w", newline="\n") as f:
    json.dump(out, f)
print("wrote", out_path.name)
