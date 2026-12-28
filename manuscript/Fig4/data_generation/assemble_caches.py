"""Assemble the caches of Fig. 4a, b, c, e (four of the five files of ../Data) from the output of
run_tilt_scan.py and reduce_scan.py. Step 3 of the data pipeline (../README.md); only small files are
read, so it can run on a laptop and fetch them from the compute machine through ssh.

  halftorque  the per-lattice-constant sums (summary/d*.npz of the coupled and of the uncoupled scan) ->
              halftorque_unpolcorr[_unc]_disk_R50um_w300um_theta30_a1.7-2.7_n401_b-15-15_n601.npz,
              each quantity the mean of the two polarizations (also kept per polarization, *_fa0, *_fa90)
  reduced     reduce_scan.py's patch.npz and sails.npz, one per polarization
              (fig4r50_out_unpolcorr_fa0/, fig4r50_out_unpolcorr_fa90/), averaged ->
              fig4r50_patch_response_unpolcorr_R50um_w300um_theta30_a1.7-2.7_n401.npz and
              fig4r50_sails_unpolcorr_R50um_w300um_theta30.npz (also kept per polarization).
              Field ratios |E . e / E_inc . e| are averaged over the two polarizations; the push change,
              forces and torques likewise (they add for the two incoherent halves of the beam).

Reads   $LIGHTSAIL_DATA_DIR/h205d331/percell_unpol_corr_R50um_w300um_theta30/summary/d*.npz
        $LIGHTSAIL_DATA_DIR/h205d331/percell_unpol_corr_R50um_w300um_theta30_unc/summary/d*.npz
        $LIGHTSAIL_DATA_DIR/fig4r50_out_unpolcorr_fa{0,90}/{patch,sails}.npz
        -- on this machine, or, if LIGHTSAIL_SERVER (user@host) is set, on that machine through one
        `ssh ... tar` stream per directory (LIGHTSAIL_SSH_KEY: optional private-key file)
Writes  the four files above into ../Data (or --out-dir=<dir>)
Run     python assemble_caches.py [halftorque] [reduced] [--out-dir=<dir>]      (both parts by default)
Needs   numpy; ssh and tar when LIGHTSAIL_SERVER is set; the solver's config (../../../simulation)
"""
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("LIGHTSAIL_SIM_DIR", str(HERE.parents[2] / "simulation")))
from configs.optimized_disk_config import config as BASE, AREAL_DENSITY  # noqa: E402

R_UM, W0_UM, THETA_DEG = 50.0, 300.0, 30.0
SPACINGS = np.round(np.arange(1.70, 2.70001, 0.0025), 4)
TILTS = np.round(np.arange(-15.0, 15.00001, 0.05), 3)
FA = ("0", "90")
SERVER = os.environ.get("LIGHTSAIL_SERVER")              # user@host; unset: the files are on this machine
SSH_KEY = os.environ.get("LIGHTSAIL_SSH_KEY")
REMOTE = os.environ.get("LIGHTSAIL_DATA_DIR", "")
SCAN = f"h205d331/percell_unpol_corr_R50um_w300um_theta{THETA_DEG:g}"
BASE_DIR = f"{REMOTE}/{SCAN}"
_out = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out-dir=")]
DATA = Path(_out[0]) if _out else HERE.parent / "Data"
TAG = f"R{R_UM:g}um_w{W0_UM:g}um_theta{THETA_DEG:g}"
GRID = "a1.7-2.7_n401_b-15-15_n601"


def cfg_at(d_um, coupled):
    r = R_UM * 1e-6
    return BASE.with_updates(
        particle_spacing=float(d_um) * 1e-6, sail_radius=r, beam_waist=W0_UM * 1e-6,
        mass=AREAL_DENSITY * np.pi * r**2,
        moment_of_inertia=np.diag([0.25, 0.25, 0.5]) * AREAL_DENSITY * np.pi * r**4,
        theta=float(np.radians(-THETA_DEG)), enable_particle_coupling=coupled,
        initial_position=[0.0, 0.0, 0.0], initial_velocity=[0.0, 0.0, 0.0],
        initial_orientation_quat=[0.0, 0.0, 0.0, 1.0], initial_angular_velocity=[0.0, 0.0, 0.0],
        include_scattered_field_gradient=True, include_dipole_torque=True)


def fetch_tar(remote_dir, pattern="*.npz") -> dict:
    """{file name: bytes} of remote_dir/pattern: read directly, or through one ssh tar stream."""
    if not SERVER:
        return {p.name: p.read_bytes() for p in sorted(Path(remote_dir).glob(pattern))}
    cmd = ["ssh"] + (["-i", SSH_KEY] if SSH_KEY else []) + [
        SERVER, f"cd {remote_dir} 2>/dev/null && tar cf - {pattern} 2>/dev/null"]
    out = subprocess.run(cmd, capture_output=True, check=False).stdout
    files = {}
    if out:
        with tarfile.open(fileobj=io.BytesIO(out)) as t:
            for m in t.getmembers():
                files[m.name] = t.extractfile(m).read()
    return files


def halftorque(coupled: bool):
    remote = (BASE_DIR if coupled else BASE_DIR + "_unc") + "/summary"
    got = {k: dict(np.load(io.BytesIO(v))) for k, v in fetch_tar(remote).items()}
    rows = [got.get(f"d{d:.4f}.npz") for d in SPACINGS]
    missing = [float(d) for d, r in zip(SPACINGS, rows) if r is None]
    if missing:
        print(f"{'coupled' if coupled else 'uncoupled'}: {len(missing)} spacings missing; not written")
        return len(missing)
    out = {k: np.stack([np.asarray(r[k], float) for r in rows]) for k in rows[0]}
    meta = {"spacings_um": SPACINGS.tolist(), "tilts_deg": TILTS.tolist(), "per_half": True,
            "polarization": "unpolarized: mean of field_angle 0 and 90 deg (also kept per angle, *_fa0/_fa90)",
            "server": "compute-server", "server_dir": f"$LIGHTSAIL_DATA_DIR/{SCAN}",
            "missing_spacings_um": missing,
            "config": {k: v for k, v in cfg_at(SPACINGS[0], coupled).to_json_dict().items()
                       if k != "particle_spacing"}}
    path = DATA / (f"halftorque_unpolcorr_disk_{TAG}_{GRID}.npz" if coupled
                   else f"halftorque_unpolcorr_unc_disk_{TAG}_{GRID}.npz")
    np.savez(path, spacings_um=SPACINGS, tilts_deg=TILTS, meta=np.array(json.dumps(meta)), **out)
    print(f"wrote {path.name}: {len(SPACINGS)} spacings")
    return 0


def _avg(arrs):
    a0 = arrs[0]
    if a0.dtype.kind in "fc":
        return np.mean(arrs, axis=0)
    return a0                                             # counts, names, positions: identical


def average_polarizations(name: str, out_path: Path) -> bool:
    """The file `name` of the two per-polarization output directories (fig4r50_out_unpolcorr_fa0/,
    _fa90/) -> out_path: every float or complex array averaged over the two polarizations and also kept
    per polarization (<key>_fa0, <key>_fa90); the rest (counts, positions, text) taken from the first."""
    per = []
    for a in FA:
        f = fetch_tar(f"{REMOTE}/fig4r50_out_unpolcorr_fa{a}", name)
        if name not in f:
            print(f"{name}: not found for fa{a}")
            return False
        per.append(dict(np.load(io.BytesIO(f[name]), allow_pickle=False)))
    out = {}
    for k in per[0]:
        arrs = [np.asarray(p[k]) for p in per]
        if k in ("meta", "patches", "patch", "groups") or arrs[0].dtype.kind in "USO":
            out[k] = arrs[0]
        else:
            out[k] = _avg(arrs)
            if arrs[0].dtype.kind in "fc":
                for a, arr in zip(FA, arrs):
                    out[f"{k}_fa{a}"] = arr
    np.savez(out_path, **out)
    print(f"wrote {Path(out_path).name}")
    return True


def reduced():
    for name, out_name in (("patch.npz", f"fig4r50_patch_response_unpolcorr_{TAG}_a1.7-2.7_n401.npz"),
                           ("sails.npz", f"fig4r50_sails_unpolcorr_{TAG}.npz")):
        average_polarizations(name, DATA / out_name)


if __name__ == "__main__":
    if not REMOTE:
        sys.exit("set LIGHTSAIL_DATA_DIR (and LIGHTSAIL_SERVER=user@host if it is on another machine)")
    what = [a for a in sys.argv[1:] if not a.startswith("--")] or ["halftorque", "reduced"]
    DATA.mkdir(parents=True, exist_ok=True)
    if "halftorque" in what:
        halftorque(True)
        halftorque(False)
    if "reduced" in what:
        reduced()
