"""Directionality P (and 2P - 1) of the Wu et al. type I motor of Fig. 1c, for one circular helicity.

Reads the COMSOL RESULT lines of Data/wu_motor_recoil.txt (jobs written by make_comsol_wu_motor_java.py: the
recoil of the scattered light for both helicities on the solved incidence directions, gold meshes of 7 and
10 nm), completes the sphere with the motor's mirror symmetries (recoil_sphere.grid; a mirror exchanges the
helicities), interpolates (recoil_sphere.interpolate_fine) and evaluates directionality.P_of.

The motor is driven by circularly polarized light, so the value of Fig. 1c is that of ONE helicity; the two
helicities give the same P with n* mirrored in z.  Value quoted: 7 nm mesh; uncertainty: its difference from
the 10 nm mesh.  The helicity average (unpolarized light) is printed for reference only.

Run:    python compute_wu_directionality.py
Writes: nothing (prints the table; compute_all_directionality.py writes Results/directionality_numbers.txt)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import directionality as Pm  # noqa: E402
import recoil_sphere as R  # noqa: E402

KIND = "I"                      # motor type
HELICITIES = (1, -1)
NAMES = {None: "helicity average", 1: "helicity +1", -1: "helicity -1"}


def evaluate(helicities=HELICITIES):
    """-> (res, lines): res[(mesh nm, helicity)] = dict(P, n, solves), and the printed lines."""
    res, lines = {}, []
    for (kind, method, mesh), rec in sorted(R.load().items()):
        if kind != KIND or method != "COMSOL":
            continue
        for hel in helicities:
            F = R.grid(rec, kind, hel)
            if np.isnan(F).any():
                lines.append(f"Wu type I, mesh {mesh:g} nm, {NAMES[hel]}: incomplete ({len(rec)} solves)")
                continue
            P, n = Pm.P_of(*R.interpolate_fine(F))
            res[(mesh, hel)] = dict(P=P, n=n, solves=len(rec))
            lines.append(f"Wu type I, mesh {mesh:g} nm ({len(rec)} solves), {NAMES[hel]}: "
                         f"P = {P:.4f}  2P-1 = {2 * P - 1:.4f}   {Pm.describe(n)}")
    meshes = sorted({m for m, _ in res})
    if len(meshes) >= 2:
        for hel in helicities:
            P1, P2, n1 = res[(meshes[0], hel)]["P"], res[(meshes[1], hel)]["P"], res[(meshes[0], hel)]["n"]
            lines.append(f"RESULT Wu type I, {NAMES[hel]}: P = {P1:.4f} +- {abs(P1 - P2):.4f}   2P-1 = {2 * P1 - 1:.4f} +- "
                         f"{2 * abs(P1 - P2):.4f} (meshes {meshes[0]:g}/{meshes[1]:g} nm)   {Pm.describe(n1)}")
    return res, lines


def main():
    print("\n".join(evaluate((1, -1, None))[1]))


if __name__ == "__main__":
    main()
