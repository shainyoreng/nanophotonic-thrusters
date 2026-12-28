"""Directionality P (and 2P - 1) of the nanophotonic thruster and of the two ideal dipole particles of Fig. 1c.

Dipole model, unpolarized light: for a unit-intensity plane wave along k the induced dipoles are
p = alpha_e E and m = alpha_m B (uniaxial polarizability volumes, B0 = E0) and the recoil of the scattered
light is F_rec = -(8 pi/3) k^4 Re(p x m*) in units of I/c, averaged over two orthogonal polarizations.
F_rec is evaluated on the 0.5 x 2 deg sphere of incidence directions of recoil_sphere.interpolate_fine and
passed to directionality.P_of.

  thruster                 the four polarizabilities of simulation/configs/optimized_disk_config.py
                           (Si cylinder, diameter 331 nm, height 205 nm, 1064 nm), axis along z
  ideal in-plane Kerker    alpha_e_perp = alpha_m_perp, no axial response:  F_rec = -k_z z,  P = 1
  ideal Kerker particle    isotropic alpha_e = alpha_m:                     F_rec = -k,      P = 1/2

The recoil of the thruster is checked against panel_d_scattering.scatter (the function that draws Fig. 1d).

Run:    python compute_thruster_directionality.py
Reads:  the thruster polarizabilities (../thruster_polarizabilities.py)
Writes: nothing (prints the table; compute_all_directionality.py writes Results/directionality_numbers.txt)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import directionality as Pm  # noqa: E402
import panel_d_scattering as Sc  # noqa: E402

TH_F = np.radians(np.arange(0.25, 180, 0.5))        # the sphere of recoil_sphere.interpolate_fine
PH_F = np.radians(np.arange(1.0, 360, 2.0))
IDEAL = 1.0                                         # polarizability volume of the ideal particles (P is scale-free)
PARTICLES = {
    "thruster": None,                                                                  # filled in particles()
    "ideal in-plane Kerker particle": {"Ep": IDEAL, "Ea": 0.0, "Mp": IDEAL, "Ma": 0.0},
    "ideal Kerker particle": {"Ep": IDEAL, "Ea": IDEAL, "Mp": IDEAL, "Ma": IDEAL},
}


def particles():
    return {**PARTICLES, "thruster": Sc.thruster()}


def recoil(P, kh):
    """F_rec/(I/c) [um^2] for unpolarized light along the unit vectors kh (..., 3); particle axis along z."""
    n = np.array([0.0, 0.0, 1.0])
    N, I3 = np.outer(n, n), np.eye(3)
    Ae = P["Ep"] * (I3 - N) + P["Ea"] * N
    Am = P["Mp"] * (I3 - N) + P["Ma"] * N
    # two polarizations orthogonal to k and to each other
    ref = np.where(np.abs(kh[..., 2:3]) < 0.9, n, np.array([1.0, 0.0, 0.0]))
    e1 = np.cross(ref, kh)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    e2 = np.cross(kh, e1)
    F = np.zeros(kh.shape)
    for e in (e1, e2):
        b = np.cross(kh, e)
        p, m = e @ Ae.T, b @ Am.T
        F += -(8 * np.pi / 3) * Sc.KUM**4 * np.real(np.cross(p, np.conj(m))) / 2
    return F


def check_against_panel_d(P):
    """Largest relative difference from panel_d_scattering.scatter over the beam angles 0-90 deg."""
    worst = 0.0
    for t in Sc.THETAS:
        kh = np.array([np.sin(np.radians(t)), 0.0, np.cos(np.radians(t))])
        F = recoil(P, kh)
        ref = Sc.scatter(P, t)[1]
        worst = max(worst, np.abs(F[[0, 2]] - ref).max() / np.linalg.norm(ref), abs(F[1]) / np.linalg.norm(ref))
    return worst


def evaluate():
    """-> {name: dict(P, n)} for the thruster and the two ideal particles."""
    kh = Pm.unit(*np.meshgrid(TH_F, PH_F, indexing="ij"))
    res = {}
    for name, P in particles().items():
        val, n = Pm.P_of(TH_F, PH_F, recoil(P, kh))
        res[name] = dict(P=val, n=n)
    return res


def main():
    print(Pm.self_test())
    print(f"thruster recoil against panel_d_scattering.scatter: largest relative difference "
          f"{check_against_panel_d(Sc.thruster()):.1e}")
    for name, r in evaluate().items():
        print(f"{name}: P = {r['P']:.4f}  2P-1 = {2 * r['P'] - 1:.4f}   {Pm.describe(r['n'])}")


if __name__ == "__main__":
    main()
