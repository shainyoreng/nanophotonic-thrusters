"""Writes the configurations of the eight time-domain runs of Fig. 3d.

Produces Data/run_configs_sails1_4.json and Data/run_configs_sails2_3.json, the two batch files that
run_time_domain.py executes: {run name: SimulationConfig as a dict}, the run name being the stem of the
HDF5 file the run writes (sail<k>_d<d>_theta<theta>_{coupled,uncoupled}).

Every run is the thruster, beam and membrane of simulation/configs/optimized_disk_config.py with

    sail radius R = 50 um, beam radius w0 = 300 um (beam power unchanged, 628.3 W)
    mass and moments of inertia of the uniform membrane disk (m = sigma pi R^2,
        Ixx = Iyy = m R^2 / 4, Izz = m R^2 / 2)
    lattice constant d and thruster tilt theta of the sail (config.theta = -theta: toward the centre)
    coupling on or off (enable_particle_coupling)
    start: 5 um off the beam axis along x, tilted 0.5 deg about y, at rest, no spin
    unpolarized beam (polarization = "unpolarized": mean of the two orthogonal linear polarizations)
    force model: gradient of the total (incident + scattered) field and the dipoles' own torque
        (include_scattered_field_gradient = include_dipole_torque = True)
    RK4, time step 5 us, state stored every 0.1 ms, 50 ms, automatic stop once the sail is
        10 w0 + R from the beam axis

Reads:  simulation/configs/optimized_disk_config.py
Writes: Data/run_configs_sails1_4.json, Data/run_configs_sails2_3.json (or the folder given by --out)
Run:    python make_run_configs.py            (re)writes the two files
        python make_run_configs.py --check    compares with the files in Data/ and writes nothing
Tools:  numpy; simulation/config.py.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = HERE.parent / "Data"
sys.path.insert(0, str(REPO / "simulation"))
BASE_CONFIG_PATH = REPO / "simulation" / "configs" / "optimized_disk_config.py"

SAIL_RADIUS_UM = 50.0
BEAM_WAIST_UM = 300.0
INITIAL_POSITION = [5e-6, 0.0, 0.0]                 # m
INITIAL_TILT_DEG = 0.5                              # about y
INITIAL_QUAT = [0.0, float(np.sin(np.radians(INITIAL_TILT_DEG) / 2)), 0.0,
                float(np.cos(np.radians(INITIAL_TILT_DEG) / 2))]      # scalar-last
SIMULATION_TIME_S = 50e-3
DT_S = 5e-6
DT_SAVE_S = 1e-4
# sail number -> (lattice constant d [um], inward thruster tilt theta [deg])
SAILS = {1: (2.12, 22.0), 2: (2.12, 30.0), 3: (2.09, 22.0), 4: (2.09, 30.0)}
# the two batches, with the sails in the order in which they appear in each file
BATCHES = {"run_configs_sails1_4.json": (1, 4), "run_configs_sails2_3.json": (3, 2)}


def base_config():
    """The thruster, beam and membrane of the base configuration on the R = 50 um sail in the
    w0 = 300 um beam."""
    spec = importlib.util.spec_from_file_location("_base_config", BASE_CONFIG_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    r = SAIL_RADIUS_UM * 1e-6
    return mod.config.with_updates(
        sail_radius=r, beam_waist=BEAM_WAIST_UM * 1e-6,
        mass=mod.AREAL_DENSITY * np.pi * r ** 2,
        moment_of_inertia=np.diag([0.25, 0.25, 0.5]) * mod.AREAL_DENSITY * np.pi * r ** 4)


def run_config(d_um: float, theta_deg: float, coupled: bool):
    return base_config().with_updates(
        particle_spacing=d_um * 1e-6, theta=float(np.radians(-theta_deg)),
        enable_particle_coupling=coupled, initial_position=list(INITIAL_POSITION),
        initial_orientation_quat=list(INITIAL_QUAT), initial_velocity=[0.0, 0.0, 0.0],
        initial_angular_velocity=[0.0, 0.0, 0.0], simulation_time=SIMULATION_TIME_S,
        dt=DT_S, dt_save=DT_SAVE_S, auto_stop_sail_when_escaping=True,
        field_angle=float(np.radians(0.0)), polarization="unpolarized",
        include_scattered_field_gradient=True, include_dipole_torque=True)


def run_name(sail: int, coupled: bool) -> str:
    d_um, theta_deg = SAILS[sail]
    return (f"sail{sail}_d{d_um:.2f}_theta{theta_deg:g}_".replace(".", "p")
            + ("coupled" if coupled else "uncoupled"))


def batch(sails) -> dict:
    out = {}
    for sail in sails:
        for coupled in (True, False):
            cfg = run_config(*SAILS[sail], coupled).to_json_dict()
            cfg.pop("omega")                        # derived from the wavelength; not a constructor field
            out[run_name(sail, coupled)] = cfg
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DATA, help="output folder (default: ../Data)")
    ap.add_argument("--check", action="store_true",
                    help="compare with the files in ../Data, field by field, and write nothing")
    args = ap.parse_args()
    for fname, sails in BATCHES.items():
        new = batch(sails)
        text = json.dumps(new, indent=1) + "\n"
        if args.check:
            shipped = json.loads((DATA / fname).read_text())
            assert list(shipped) == list(new), f"{fname}: run names differ"
            for name in new:
                assert list(shipped[name]) == list(new[name]), f"{fname}/{name}: fields differ"
                bad = [k for k in new[name] if shipped[name][k] != new[name][k]]
                assert not bad, f"{fname}/{name}: values differ in {bad}"
            same_text = (DATA / fname).read_text() == text
            print(f"{fname}: {len(new)} runs, {len(next(iter(new.values())))} fields each, all equal"
                  f" ({'text identical' if same_text else 'text differs in formatting only'})")
        else:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / fname).write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {fname}: " + ", ".join(new))


if __name__ == "__main__":
    main()
