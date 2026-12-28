"""Assemble the cache of Supplementary Note 5 (../Data) from the two per-polarization files written by
extract_far_share.py --um 40. Step 3 of the data pipeline (../README.md); only two small files are read,
so it can run on a laptop and fetch them from the compute machine through ssh.

Every float array is averaged over the two incident polarizations (E along x, "fa0", and E along y,
"fa90"), the two incoherent halves of the unpolarized beam, and also kept per polarization (<key>_fa0,
<key>_fa90); counts and the patch definition are taken from the first. The averaging is that of the
caches of Fig. 4 (average_polarizations of ../../Fig4/data_generation/assemble_caches.py).

Reads   $LIGHTSAIL_DATA_DIR/fig4r50_out_unpolcorr_fa{0,90}/far40um_share_l50r10.npz
        -- on this machine, or, if LIGHTSAIL_SERVER (user@host) is set, on that machine through ssh
        (LIGHTSAIL_SSH_KEY: optional private-key file)
Writes  ../Data/fig4r50_far40um_share_l50r10_unpolcorr_theta30.npz (or --out-dir=<dir>)
Run     LIGHTSAIL_DATA_DIR=<dir> python assemble_far_share.py [--out-dir=<dir>]
Needs   numpy; ssh and tar when LIGHTSAIL_SERVER is set; assemble_caches.py (../../Fig4/data_generation,
        or the folder named by FIG4_DATA_GENERATION_DIR) and the solver's config (../../../simulation)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("FIG4_DATA_GENERATION_DIR", str(HERE.parents[1] / "Fig4" / "data_generation")))
import assemble_caches as A  # noqa: E402

NAME = "far40um_share_l50r10.npz"
_out = [a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out-dir=")]
DATA = Path(_out[0]) if _out else HERE.parent / "Data"
OUT = DATA / f"fig4r50_far40um_share_l50r10_unpolcorr_theta{A.THETA_DEG:g}.npz"

if __name__ == "__main__":
    if not A.REMOTE:
        sys.exit("set LIGHTSAIL_DATA_DIR (and LIGHTSAIL_SERVER=user@host if it is on another machine)")
    DATA.mkdir(parents=True, exist_ok=True)
    if not A.average_polarizations(NAME, OUT):
        sys.exit(1)
