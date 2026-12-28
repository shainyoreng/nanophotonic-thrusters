"""Recoil over the full sphere of incidence directions from the solver results (Fig. 1c).

Library module: the coarse incidence grid of the solver runs (polar angle TH every 5 deg, azimuth PH every
45 deg), its interpolation onto a 0.5 deg x 2 deg sphere (periodic cubic in azimuth, cubic in polar angle),
and, for the Wu et al. type I motor, the reader of its COMSOL RESULT lines and the completion of the sphere
by the motor's symmetries.

Wu type I data: RESULT lines tagged "I/end/sph<lambda>/h<gold mesh nm>" in Data/wu_motor_recoil.txt
(make_comsol_wu_motor_java.py).  Solved: polar 0-90 deg in 5 deg steps, azimuths 0, 45, 90, 270, 315 deg,
both helicities; the lower hemisphere follows from z -> -z (F -> diag(1,1,-1) F), the missing azimuths
from x -> -x (phi -> 180 - phi, F -> diag(-1,1,1) F); both mirrors exchange the two helicities.

Reads:  Data/wu_motor_recoil.txt (load())
Writes: nothing
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
DATA = [HERE.parent / "Data" / "wu_motor_recoil.txt"]     # COMSOL, tags I/end/sph<lam>/h<mesh>
TH = np.arange(0, 181, 5.0)
PH = np.arange(0, 360, 45.0)
MX, MZ = np.diag([-1.0, 1, 1]), np.diag([1.0, 1, -1])


def interpolate_fine(F):
    """Coarse (len(TH), len(PH), 3) -> fine 0.5 x 2 deg sphere: periodic cubic in azimuth, cubic in polar.
    Returns (theta_f, phi_f, F_fine) with angles in radians and F_fine of shape (n_theta, n_phi, 3)."""
    th_f = np.radians(np.arange(0.25, 180, 0.5))
    ph_f = np.radians(np.arange(1.0, 360, 2.0))
    ph_c = np.radians(np.append(PH, 360.0))
    rows = []
    for i in range(len(TH)):            # periodic cubic in azimuth, row by row
        vals = np.concatenate([F[i], F[i, :1]], axis=0)
        rows.append(CubicSpline(ph_c, vals, axis=0, bc_type="periodic")(ph_f))
    rows = np.array(rows)               # (n_theta_coarse, n_phi_fine, 3)
    return th_f, ph_f, CubicSpline(np.radians(TH), rows, axis=0)(th_f)


def load():
    data = {}
    lines = [l for p in DATA if p.exists() for l in p.read_text().splitlines()]
    for line in lines:
        r = line.split()
        if not line.startswith("RESULT") or not ("/sph" in r[1] or "/dda" in r[1]):
            continue
        kind, _, method, mesh = r[1].split("/")
        key = (kind, "COMSOL" if method.startswith("sph") else "DDA", float(mesh[1:]))
        data.setdefault(key, {})[(float(r[3]), float(r[4]), int(r[5]))] = np.array([float(v) for v in r[9:12]])
    return data


def grid(rec, kind, hel=None):
    """Polarisation-averaged (hel=None) or single-helicity recoil on the full coarse grid."""
    F = np.full((len(TH), len(PH), 3), np.nan)

    def get(a, f, h):          # h = helicity to read (None = average); a mirror swaps the helicities
        if a == 0:
            f = 0.0
        if h is None:
            return 0.5 * (rec[(a, f, 1)] + rec[(a, f, -1)])
        return rec[(a, f, h)]

    for i, a in enumerate(TH):
        for j, f in enumerate(PH):
            lower = a > 90
            up = 180 - a if lower else a
            h = None if hel is None else (-hel if lower else hel)
            if (up, f, 1) in rec or up == 0:
                v = get(up, f, h)
            elif kind == "I" and ((up, (180 - f) % 360, 1) in rec):
                v = MX @ get(up, (180 - f) % 360, None if h is None else -h)   # x -> -x: phi -> 180 - phi
            else:
                continue
            F[i, j] = MZ @ v if lower else v
    return F
