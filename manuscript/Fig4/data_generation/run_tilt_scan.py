"""Whole-sail tilt scan behind Fig. 4 (panels a, b directly; panels c, d, e through the per-thruster
files it saves). Step 1 of the data pipeline (see ../README.md); meant for a many-core machine.

The R = 50 um sail in the w0 = 300 um beam, thrusters tilted 30 deg inward, force model with the
gradient of the rescattered field and the dipole torque (include_scattered_field_gradient,
include_dipole_torque), solved for BOTH polarizations (field_angle 0 and 90 deg) through one
factorization per lattice constant (diagnostics_runner.run_tilt_force_scan(field_angles_deg=...)).
Grid: d = 1.70-2.70 um in 2.5 nm steps (401 values), beta = -15..15 deg in 0.05 deg steps (601 values).

Reads   nothing (solves; the solver is ../../../simulation, or the folder named by LIGHTSAIL_SIM_DIR)
Writes  under BASE = $LIGHTSAIL_DATA_DIR/h205d331/percell_unpol_corr_R50um_w300um_theta30
        coupled:    BASE/fa<angle>/d<d>.npz   every thruster's force and dipoles at every tilt, one file per
                                              lattice constant and polarization (about 58 MB each, 47 GB
                                              in all; read by reduce_scan.py and lattice_sensitivity.py)
                    BASE/summary/d<d>.npz     the sail's total and per-half force and torque, per
                                              polarization (*_fa0, *_fa90) and their mean
        --unc:      BASE_unc/summary/d<d>.npz the same sums without coupling (no per-thruster files)
Run     python3 run_tilt_scan.py [--unc] [--workers=N] [--threads=N]
        (defaults: 16 workers x 20 BLAS threads coupled, about 2 h on 320 cores; 32 x 2 uncoupled).
        A lattice constant whose summary exists is skipped, so a stopped run resumes.
Needs   numpy, scipy; the environment variable LIGHTSAIL_DATA_DIR
"""
import os
import sys

UNC = "--unc" in sys.argv
_opt = {a.split("=")[0]: a.split("=")[1] for a in sys.argv[1:] if "=" in a}
WORKERS = int(_opt.get("--workers", 16 if not UNC else 32))
THREADS = _opt.get("--threads", "20" if not UNC else "2")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = THREADS
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("LIGHTSAIL_SIM_DIR", os.path.join(HERE, "..", "..", "..", "simulation")))
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
import numpy as np  # noqa: E402

R_UM, W0_UM, THETA_DEG = 50.0, 300.0, 30.0
FIELD_ANGLES = (0.0, 90.0)
SPACINGS = np.round(np.arange(1.70, 2.70001, 0.0025), 4)
TILTS = np.round(np.arange(-15.0, 15.00001, 0.05), 3)
if "LIGHTSAIL_DATA_DIR" not in os.environ:
    sys.exit("set LIGHTSAIL_DATA_DIR to the directory that receives the scan's output")
BASE = f"{os.environ['LIGHTSAIL_DATA_DIR']}/h205d331/percell_unpol_corr_R50um_w300um_theta{THETA_DEG:g}"
OUT = (BASE + "_unc" if UNC else BASE)
KEYS = ("F_total", "tau_total", "F_half_plus", "F_half_minus", "tau_half_plus", "tau_half_minus")


def cfg_at(d_um):
    from configs.optimized_disk_config import config as B, AREAL_DENSITY
    r = R_UM * 1e-6
    return B.with_updates(
        particle_spacing=float(d_um) * 1e-6, sail_radius=r, beam_waist=W0_UM * 1e-6,
        mass=AREAL_DENSITY * np.pi * r**2,
        moment_of_inertia=np.diag([0.25, 0.25, 0.5]) * AREAL_DENSITY * np.pi * r**4,
        theta=float(np.radians(-THETA_DEG)), enable_particle_coupling=not UNC,
        initial_position=[0.0, 0.0, 0.0], initial_velocity=[0.0, 0.0, 0.0],
        initial_orientation_quat=[0.0, 0.0, 0.0, 1.0], initial_angular_velocity=[0.0, 0.0, 0.0],
        include_scattered_field_gradient=True, include_dipole_torque=True)


def done(d):
    return os.path.exists(f"{OUT}/summary/d{d:.4f}.npz")


def one(d):
    import diagnostics_runner as dr
    dr.report_progress = lambda *a, **k: None
    t0 = time.time()
    save = None if UNC else f"{BASE}/fa{{fa}}/d{d:.4f}.npz"
    r = dr.run_tilt_force_scan(cfg_at(d), [float(b) for b in TILTS], "disk", per_half=True,
                               save_path=save, field_angles_deg=list(FIELD_ANGLES))
    row = {"n_particles": np.asarray(r["n_particles"])}
    for a in FIELD_ANGLES:
        ra = r["by_field_angle"][f"{a:g}"]
        for k in KEYS:
            row[f"{k}_fa{a:g}"] = np.asarray(ra[k], float)
        row["n_half_plus"], row["n_half_minus"] = np.asarray(ra["n_half_plus"]), np.asarray(ra["n_half_minus"])
    for k in KEYS:
        row[k] = np.mean([row[f"{k}_fa{a:g}"] for a in FIELD_ANGLES], axis=0)
    path = f"{OUT}/summary/d{d:.4f}.npz"
    with open(path + ".tmp", "wb") as fh:
        np.savez(fh, **row)
    os.replace(path + ".tmp", path)
    return f"d={d:.4f} N={int(r['n_particles'])} {time.time() - t0:.0f} s"


if __name__ == "__main__":
    os.makedirs(f"{OUT}/summary", exist_ok=True)
    todo = [float(d) for d in SPACINGS if not done(float(d))]
    first = [d for d in todo if round(d, 4) in (2.09, 2.12)]       # the two sails of Fig. 4e first
    todo = first + [d for d in todo if d not in first]
    print(f"{'uncoupled' if UNC else 'coupled'}: {len(todo)} of {len(SPACINGS)} spacings to do, "
          f"{WORKERS} workers x {THREADS} threads", flush=True)
    t0 = time.time()
    with Pool(WORKERS, maxtasksperchild=1) as pool:
        for n, msg in enumerate(pool.imap_unordered(one, todo), 1):
            print(f"{n}/{len(todo)} {msg}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("ALL DONE", flush=True)
