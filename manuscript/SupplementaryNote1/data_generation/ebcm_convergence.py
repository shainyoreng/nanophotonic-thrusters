"""EBCM (null-field method, NFM-DS) T-matrix of the thruster at one expansion rank, compared with the reference
finite-element T-matrix.

Produces: the EBCM entries at ranks 32, 48 and 64 of the convergence figure of Supplementary Note 1.
Reads:    ../Data/si_data.npz (the reference T-matrix)
Writes:   ../Data/validation/ebcm_<prec>_<rank>.json  (largest element-wise difference dT, dT / max|T|, run time,
          unitarity defect)
Run:      python ebcm_convergence.py <rank> <dbl|quad>      e.g.  python ebcm_convergence.py 48 dbl
Needs:    NumPy, smuthi 2.2.4 (Python part) and the NFM-DS executables built by build_nfmds.sh ('quad' needs
          ./build_nfmds.sh quad).
"""
import sys, time, json, numpy as np
from pathlib import Path
DATA = Path(__file__).resolve().parent.parent / 'Data'
from tmq import tmatrix
from kerker_scan import n_si
R, H = 165.48530273437495, 204.98613281250005
nr, prec = int(sys.argv[1]), sys.argv[2]
nint = max(400, 12 * nr)
t = time.time()
T = tmatrix(nr, nint, 5, n=n_si(1064.0), prec=prec, rad=R, hgt=H, lam=1064.0)
Tref = np.load(DATA / "si_data.npz")["T_reference"]
d = float(np.abs(T - Tref).max()); S = np.eye(70) + 2 * T
out = dict(nrank=nr, prec=prec, nint=nint, dT=d, rel=d / float(np.abs(Tref).max()), time=time.time() - t,
           unit=float(np.abs(S.conj().T @ S - np.eye(70)).max()))
json.dump(out, open(DATA / "validation" / ("ebcm_%s_%d.json" % (prec, nr)), "w")); print(out)
