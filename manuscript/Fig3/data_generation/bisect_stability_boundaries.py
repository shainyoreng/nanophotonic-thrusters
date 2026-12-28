"""Stability boundaries of Fig. 3c by bisection (driver; the solves run on a job server).

For the sail of radius R = 50 um in the beam of radius w0 = 300 um, in the window
d = 2.085-2.125 um, theta = 18-34 deg around the four sails of Fig. 3:

  with coupling     stable for d between d_lo(theta) and d_hi(theta), the band just below the
                    (2,0) Rayleigh anomaly (d_hi ~ 2.107 um): one bisection in d per theta row
                    (THETA_ROWS) for each edge
  without coupling  stable for theta above theta_c(d) ~ 26 deg: one bisection in theta per d column
                    (D_COLS)

Each bisection is one "critical_bisection" job (simulation/diagnostics_runner.py,
run_critical_bisection): D_STEPS = THETA_STEPS = 7 halvings of the bracket, every step one linear
stability verdict at the equilibrium (stiffness matrix by finite differences, lateral step 0.01 w0,
tilt step DTHETA_DEG; stable if max Re(lambda) / max |lambda| <= 1e-6), with criterion "unpolarized":
the stiffness block of the incoherent average of the two orthogonal linear polarizations. The final
brackets are 16 nm / 2^7 = 0.125 nm (upper band edge), 20 nm / 2^7 = 0.156 nm (lower band edge) and
16 deg / 2^7 = 0.125 deg; the stored critical value is the midpoint of the final bracket. A bisection
assumes a single crossing inside its bracket; the bracket ends themselves are not evaluated.

Reads:  simulation/configs/optimized_disk_config.py; simulation/server_config.py (your own, from
        server_config.example.py) for the job server.
Writes: Data/stability_boundaries.npz (or --out): theta_rows, d_hi, d_lo [um], d_cols [um],
        theta_c [deg], history_d_hi / history_d_lo / history_theta_c (per bisection and step:
        value tried, stable (1/0), max Re(lambda) / max |lambda|; for theta the value is the
        simulation's config.theta = -theta in deg), d_range, theta_range, dtheta_deg, cases.
Run:    python bisect_stability_boundaries.py            prints the boundaries of the existing file
        python bisect_stability_boundaries.py --recompute [--out FILE] [--server CPU_SERVER]
Tools:  a running job server (simulation/server/, see simulation/ and the README of this folder)
        reached through simulation/connection.py; numpy. 23 jobs, 8 at a time, 48 BLAS threads each.
"""
from __future__ import annotations
import argparse
import importlib.util
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "simulation"))

# ---- parameters ------------------------------------------------------------------------------
R_UM, W0_UM = 50.0, 300.0
DTHETA_DEG = 0.05                                   # tilt step of the stiffness solves
CASES = {"1": (2.12, 22.0), "2": (2.12, 30.0), "3": (2.09, 22.0), "4": (2.09, 30.0)}
D_RANGE = (2.085, 2.125)                            # window [um]
THETA_RANGE = (18.0, 34.0)                          # window [deg, inward tilt > 0]
THETA_ROWS = np.arange(18.0, 34.01, 2.0)            # d-bisections (with coupling), one per row
D_COLS = np.array([2.085, 2.095, 2.105, 2.115, 2.125])   # theta-bisections (no coupling)
D_HI_BRACKET = (2.100, 2.116)                       # upper band edge lies in here (stable below)
D_LO_BRACKET = (2.076, 2.096)                       # lower band edge (stable above)
THETA_BRACKET = (18.0, 34.0)                        # theta_c lies in here (stable above, inward)
D_STEPS, THETA_STEPS = 7, 7                         # 16 nm / 128 = 0.125 nm; 16 deg / 128 = 0.125 deg
CONCURRENCY = 8
THREADS_PER_JOB = "48"
CACHE = HERE.parent / "Data" / "stability_boundaries.npz"
SERVER = "CPU_SERVER"                               # name of the entry of server_config.py to use
# -------------------------------------------------------------------------------------------------


def base_config():
    spec = importlib.util.spec_from_file_location("cfgmod", REPO / "simulation" / "configs" / "optimized_disk_config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = R_UM * 1e-6
    return mod.config.with_updates(
        sail_radius=r, beam_waist=W0_UM * 1e-6, mass=mod.AREAL_DENSITY * np.pi * r ** 2,
        moment_of_inertia=np.diag([0.25, 0.25, 0.5]) * mod.AREAL_DENSITY * np.pi * r ** 4,
        initial_position=[0.0, 0.0, 0.0], initial_orientation_quat=[0.0, 0.0, 0.0, 1.0],
        initial_velocity=[0.0, 0.0, 0.0], initial_angular_velocity=[0.0, 0.0, 0.0],
        include_scattered_field_gradient=True, include_dipole_torque=True)


def _connect():
    try:
        import server_config
    except ImportError as exc:
        raise SystemExit(
            "The bisections run on a job server. Copy simulation/server_config.example.py to "
            "simulation/server_config.py, fill in your server, start the job server there "
            "(see the README of this folder), and run again.") from exc
    from connection import ServerConnection
    srv = getattr(server_config, SERVER)
    conn = ServerConnection(srv.host, srv.user, port=srv.local_port,
                            remote_port=srv.remote_port, key_path=srv.ssh_key)
    if not conn.connect(timeout=20.0):
        raise RuntimeError(f"could not connect to {SERVER}; this script never solves locally")
    return conn


def _run_one(conn, config_dict, params, env):
    from diagnostics_runner import from_jsonable
    last, ids = None, []
    try:
        for attempt in range(3):
            try:
                jid = conn.submit_diagnostic("critical_bisection", config_dict, params=params, env=env)
                ids.append(jid)
                conn.stream_progress(jid, lambda ev: None)
                return from_jsonable(conn.get_diagnostic_result(jid))
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(2.0)
        raise last
    finally:
        for jid in ids:
            try:
                conn.delete_job(jid)
            except Exception:  # noqa: BLE001
                pass


def compute(cache: Path = CACHE) -> dict:
    cfg = base_config()
    env = {k: THREADS_PER_JOB for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    items = []   # (label, config_dict, params)
    for th in THETA_ROWS:
        c = cfg.with_updates(theta=float(np.radians(-th)), enable_particle_coupling=True).to_json_dict()
        items.append((("d_hi", th), c, {"axis": "spacing", "lo": D_HI_BRACKET[0], "hi": D_HI_BRACKET[1],
                                        "steps": D_STEPS, "stable_above": False, "criterion": "unpolarized",
                                        "dtheta_deg": DTHETA_DEG}))
        items.append((("d_lo", th), c, {"axis": "spacing", "lo": D_LO_BRACKET[0], "hi": D_LO_BRACKET[1],
                                        "steps": D_STEPS, "stable_above": True, "criterion": "unpolarized",
                                        "dtheta_deg": DTHETA_DEG}))
    for d in D_COLS:
        c = cfg.with_updates(particle_spacing=float(d) * 1e-6, enable_particle_coupling=False).to_json_dict()
        # config theta is -inward tilt: the stable side (larger inward tilt) is the LOWER end
        items.append((("theta_c", d), c, {"axis": "theta", "lo": -THETA_BRACKET[1], "hi": -THETA_BRACKET[0],
                                          "steps": THETA_STEPS, "stable_above": False,
                                          "criterion": "unpolarized", "dtheta_deg": DTHETA_DEG}))
    conn = _connect()
    results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futs = {pool.submit(_run_one, conn, c, p, env): i for i, (_, c, p) in enumerate(items)}
        for fut in as_completed(futs):
            i = futs[fut]
            results[i] = fut.result()
            lab = items[i][0]
            print(f"  {lab[0]} at {lab[1]:g}: critical = {results[i]['critical']:.5g}  "
                  f"(bracket {results[i]['lo']:.5g}-{results[i]['hi']:.5g})", flush=True)
    out = {"theta_rows": THETA_ROWS, "d_cols": D_COLS,
           "d_hi": np.array([r["critical"] for (l, _, _), r in zip(items, results) if l[0] == "d_hi"]),
           "d_lo": np.array([r["critical"] for (l, _, _), r in zip(items, results) if l[0] == "d_lo"]),
           "theta_c": np.array([-r["critical"] for (l, _, _), r in zip(items, results) if l[0] == "theta_c"]),
           "history_d_hi": np.array([r["history"] for (l, _, _), r in zip(items, results) if l[0] == "d_hi"], float),
           "history_d_lo": np.array([r["history"] for (l, _, _), r in zip(items, results) if l[0] == "d_lo"], float),
           "history_theta_c": np.array([r["history"] for (l, _, _), r in zip(items, results) if l[0] == "theta_c"], float),
           "d_range": np.array(D_RANGE), "theta_range": np.array(THETA_RANGE), "dtheta_deg": DTHETA_DEG,
           "cases": np.array([[float(n), d, t] for n, (d, t) in CASES.items()])}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def summary(m: dict):
    print("theta rows:", m["theta_rows"])
    print("d_hi [um]:", np.round(m["d_hi"], 4))
    print("d_lo [um]:", np.round(m["d_lo"], 4))
    print("d cols:", m["d_cols"], " theta_c [deg]:", np.round(m["theta_c"], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--recompute", action="store_true", help="run the bisections (needs the job server)")
    ap.add_argument("--out", type=Path, default=CACHE, help="output .npz (default: ../Data/stability_boundaries.npz)")
    ap.add_argument("--server", default=SERVER, help="entry of server_config.py to use (default: CPU_SERVER)")
    args = ap.parse_args()
    SERVER = args.server
    if args.out.exists() and not args.recompute:
        m = dict(np.load(args.out))
    else:
        m = compute(args.out)
    summary(m)
