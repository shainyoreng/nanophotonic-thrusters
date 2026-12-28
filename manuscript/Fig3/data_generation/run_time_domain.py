"""Time-domain runs of Fig. 3d (runs on the compute server).

    python3 run_time_domain.py <configs.json> <out_dir>

A plain batch of full time simulations (simulator.run_simulation), one per entry of configs.json
({run name: config dict}; Data/run_configs_sails1_4.json and Data/run_configs_sails2_3.json, written by
make_run_configs.py), all at once in a multiprocessing pool, each capped at RUN_THREADS BLAS threads
(environment variable, default 64; set before numpy is imported). Coupled runs are started first.

Reads:  <configs.json>
Writes: <out_dir>/<run name>.h5 (+ .config.json, .log) and <out_dir>/status.txt, ending in DONE.
        The .h5 files are the trajectories in Data/.
Tools:  Linux (the pool relies on fork), numpy, scipy, h5py; the solver in simulation/.
        Launchers: run_sails1_4.sh, run_sails2_3.sh.
"""
import json
import os
import sys
import time

THREADS = os.environ.get("RUN_THREADS", "64")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = THREADS
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "simulation"))
from multiprocessing import Pool  # noqa: E402


def run_one(item):
    name, cfgd = item
    from config import SimulationConfig
    from simulator import run_simulation
    out = os.path.join(OUT, f"{name}.h5")
    if os.path.exists(out):
        return out
    cfg = SimulationConfig().with_updates(**cfgd)
    sys.stdout = open(os.path.join(OUT, f"{name}.log"), "w")      # the simulator reports on stdout
    t0 = time.time()
    run_simulation(cfg, out + ".part")
    os.replace(out + ".part", out)
    side = out + ".part.config.json"
    if os.path.exists(side):
        os.replace(side, out[:-3] + ".config.json")
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    CONFIGS, OUT = sys.argv[1], sys.argv[2]
    os.makedirs(OUT, exist_ok=True)
    status = os.path.join(OUT, "status.txt")
    open(status, "a").write(f"START {time.ctime()} ({THREADS} threads per run)\n")
    items = sorted(json.load(open(CONFIGS)).items(), key=lambda kv: not kv[1].get("enable_particle_coupling", True))
    try:
        with Pool(len(items), maxtasksperchild=1) as pool:
            for path in pool.imap_unordered(run_one, items):
                open(status, "a").write(f"{os.path.basename(path)} {time.ctime()}\n")
        open(status, "a").write(f"DONE {time.ctime()}\n")
    except Exception as e:                                         # noqa: BLE001
        open(status, "a").write(f"FAILED {time.ctime()}: {e!r}\n")
        raise
