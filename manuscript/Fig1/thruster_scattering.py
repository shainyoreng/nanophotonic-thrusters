"""Dipole model of one thruster under unpolarized light at any angle to its axis: polarizability volumes and recoil.

Library module (imported by plot_fig1.py and by data_generation/compute_thruster_directionality.py).

Uniaxial p = alpha_e E, m = alpha_m B (polarizability volumes, B0 = E0); unpolarized = mean of the two
polarizations (E perpendicular to and in the plane of incidence); recoil F_rec = -(8 pi/3) k^4 Re(p x m*) in units
of I/c.

Reads:  the thruster polarizabilities (thruster_polarizabilities.py)
Writes: nothing
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "simulation"))
import thruster_polarizabilities as H  # noqa: E402
from constants import EPS0, MU0  # noqa: E402

LAM_UM = H.LAM * 1e6
KUM = 2 * np.pi / LAM_UM
E_VOL = 1.0 / (4 * np.pi * EPS0) * 1e18
M_VOL = MU0 / (4 * np.pi) * 1e18
PSI = np.linspace(0, 2 * np.pi, 721)
THETAS = np.arange(0, 91, 1)            # beam angles of the comparison in compute_thruster_directionality [deg]


def vols(al):
    return {"Ep": al["ee_perp"] * E_VOL, "Ea": al["ee_parallel"] * E_VOL,
            "Mp": al["mm_perp"] * M_VOL, "Ma": al["mm_parallel"] * M_VOL}


def thruster():
    """The thruster's four polarizability volumes [um^3]."""
    return vols(H.thruster_alphas())


def recoil_in_plane(P, theta_deg):
    """Particle frame, axis n = z; beam k at theta from n in the xz plane. Recoil force F_rec/(I/c) [um^2] (x, z)."""
    t = np.radians(theta_deg)
    n = np.array([0.0, 0.0, 1.0])
    kh = np.array([np.sin(t), 0.0, np.cos(t)])
    N, I3 = np.outer(n, n), np.eye(3)
    Ae = P["Ep"] * (I3 - N) + P["Ea"] * N
    Am = P["Mp"] * (I3 - N) + P["Ma"] * N
    F = np.zeros(3)
    for e in (np.array([0.0, 1.0, 0.0]), np.array([np.cos(t), 0.0, -np.sin(t)])):   # s and p
        p, m = Ae @ e, Am @ np.cross(kh, e)
        F += -(8 * np.pi / 3) * KUM**4 * np.real(np.cross(p, np.conj(m))) / 2
    return np.array([F[0], F[2]])
