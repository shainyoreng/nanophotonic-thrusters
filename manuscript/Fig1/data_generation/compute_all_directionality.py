"""The directionality of all ten structures of Fig. 1c, recomputed from the shipped data, in one table.

For each bar: P, the plotted 2P - 1, the uncertainty of P (difference between the two finest grids, where
two exist) and the thrust direction n* (polar angle from z and azimuth, in the frame of the solver), next to
the value entered in panel_c_directionality_bars.PARTICLES, which is what the figure draws.

  thruster, ideal in-plane Kerker particle, ideal Kerker particle   compute_thruster_directionality.py
  Wu et al. type I (one circular helicity)                          compute_wu_directionality.py
  Norder, Andren, Gao, Decker, Srivastava, Paniagua-Dominguez       compute_reference_cells_directionality.py

n* is compared with the drawn arrow up to the symmetries of the structure (and, for Srivastava et al., the
half-turn about x with which that cell is drawn).  Takes 15-20 minutes (18 suprema over n).

Run:    python compute_all_directionality.py
Reads:  ../Data/reference_cells_recoil.txt, ../Data/wu_motor_recoil.txt, the thruster polarizabilities
Writes: ../Results/directionality_numbers.txt
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import directionality as Pm  # noqa: E402
import compute_reference_cells_directionality as Cells  # noqa: E402
import compute_thruster_directionality as Dip  # noqa: E402
import compute_wu_directionality as Wu  # noqa: E402
import panel_c_directionality_bars as Bars  # noqa: E402

OUT = HERE.parent / "Results" / "directionality_numbers.txt"
MZ = np.diag([1.0, 1.0, -1.0])
RX180 = np.diag([1.0, -1.0, -1.0])           # the half-turn about x with which the Srivastava cell is drawn
NAMES = {"inplane": "Ideal in-plane Kerker particle", "refdisk": "Nanophotonic thruster (this work)",
         "wuI": "Wu et al., type I", "norder": "Norder et al.", "andren": "Andren et al.", "gao": "Gao et al.",
         "decker": "Decker et al.", "srivastava": "Srivastava et al.", "paniagua": "Paniagua-Dominguez et al.",
         "sphere": "Ideal Kerker particle"}
AXIAL = "axial"                              # any rotation about z and z -> -z
# geometry key of PARTICLES -> (source, data key, equivalent thrust directions, how the value was obtained)
ROWS = {
    "inplane": ("dipole", "ideal in-plane Kerker particle", AXIAL, "dipole model, unpolarized"),
    "refdisk": ("dipole", "thruster", AXIAL, "dipole model, unpolarized"),
    "wuI": ("wu", None, [np.eye(3), MZ], "COMSOL, one circular helicity, gold mesh 7 / 10 nm"),
    "norder": ("cell", "norder[unpol]", Cells.GROUPS["norder"], "FFT-DDA, unpolarized, grids 20 / 25 nm"),
    "andren": ("cell", "andren[E||x]", Cells.GROUPS_LIN["andren"], "COMSOL, E along x"),
    "gao": ("cell", "gao[E||y]", Cells.GROUPS_LIN["gao"], "COMSOL, E along y"),
    "decker": ("cell", "decker[E||x]", Cells.GROUPS_LIN["decker"], "FFT-DDA, E along x, grids 7.33 / 11 nm"),
    "srivastava": ("cell", "srivastava[E||x]", [RX180 @ g for g in Cells.GROUPS_LIN["srivastava"]], "COMSOL, E along x"),
    "paniagua": ("cell", "paniagua[unpol]", Cells.GROUPS["paniagua"], "COMSOL, unpolarized, meshes m2 / m1"),
    "sphere": ("dipole", "ideal Kerker particle", None, "dipole model, unpolarized"),
}


def angles(n):
    return np.degrees(np.arccos(np.clip(n[2], -1, 1))), np.degrees(np.arctan2(n[1], n[0]))


def decimals(x):
    """Decimals of a value entered in PARTICLES (trailing zeros do not count: 0.980 is 0.98)."""
    return len(repr(float(x)).split(".")[1])


def arrow_angle(n, drawn, equivalent):
    """Smallest angle [deg] between the drawn arrow and the directions equivalent to n."""
    if equivalent is AXIAL:
        return abs(np.degrees(np.arccos(np.clip(abs(n[2]), -1, 1))) - np.degrees(np.arccos(np.clip(abs(drawn[2]), -1, 1))))
    return min(np.degrees(np.arccos(np.clip((g @ n) @ drawn, -1, 1))) for g in equivalent)


def main():
    dip = Dip.evaluate()
    wu, wu_lines = Wu.evaluate()
    cells, cell_lines = Cells.evaluate()
    lines = ["Directionality of the structures of Fig. 1c, recomputed by compute_all_directionality.py.",
             "P = sup_n <F_rec.n>/<|F_rec|> over the hemisphere of incidence directions; the bars show 2P - 1.",
             "+- : difference of P between the two finest grids (absent where one grid was solved, or the model is analytic).",
             "n* : thrust direction in the frame of the solver, (polar angle from z, azimuth) in degrees.",
             "figure : the value entered in panel_c_directionality_bars.PARTICLES and its drawn arrow;",
             "         'arrow' is the angle between that arrow and n* (up to the symmetries of the structure).",
             "", Pm.self_test(), ""]
    head = (f"{'structure':34s} {'P':>7s} {'+-':>7s} {'2P-1':>7s}  {'n* (polar, azimuth)':>20s} | "
            f"{'figure P':>8s} {'+-':>7s} {'2P-1':>5s} {'arrow':>6s}  {'agree':5s}  obtained by")
    lines += [head, "-" * len(head)]
    for part in sorted(Bars.PARTICLES, key=lambda p: -p["P"]):
        src, key, equivalent, how = ROWS[part["geo"]]
        err = None
        if src == "dipole":
            P, n = dip[key]["P"], dip[key]["n"]
        elif src == "wu":
            meshes = sorted({m for m, _ in wu})
            hel = max(Wu.HELICITIES, key=lambda h: wu[(meshes[0], h)]["n"] @ part["n"])     # the helicity drawn
            other = -hel                                     # its mirror image in z
            P, n = wu[(meshes[0], hel)]["P"], wu[(meshes[0], hel)]["n"]
            err = abs(P - wu[(meshes[1], hel)]["P"])
            Po = wu[(meshes[0], other)]["P"]
            how += (f" (helicity {hel:+d}; helicity {other:+d}: P = {Po:.4f} +- {abs(Po - wu[(meshes[1], other)]['P']):.4f}, "
                    f"n* mirrored in z)")
        else:
            ds = sorted(d for c, d in cells if c == key)
            P, n = cells[(key, ds[0])]["P"], cells[(key, ds[0])]["n"]
            err = abs(P - cells[(key, ds[1])]["P"]) if len(ds) >= 2 else None
        nd = decimals(part["P"])
        ok = round(P, nd) == part["P"] and round(2 * P - 1, 2) == round(2 * part["P"] - 1, 2)
        if part["err"]:
            ok = ok and err is not None and round(err, decimals(part["err"])) == part["err"]
        if part["n"] is None:
            ns, arrow = f"{'none (isotropic)':>20s}", f"{'-':>6s}"
        else:
            t, p = angles(n)
            ang = arrow_angle(n, part["n"], equivalent)
            ns = f"{'(%.1f, %+.1f)' % (t, p):>20s}" if equivalent is not AXIAL else f"{'(%.1f, any)' % min(t, 180 - t):>20s}"
            arrow = f"{ang:6.1f}"
            ok = ok and ang < 1.0
        lines.append(f"{NAMES[part['geo']]:34s} {P:7.4f} {'' if err is None else '%.4f' % err:>7s} {2 * P - 1:7.4f}  {ns} | "
                     f"{part['P']:8.{max(nd, 3)}f} {'' if not part['err'] else '%g' % part['err']:>7s} {2 * part['P'] - 1:5.2f} {arrow}  "
                     f"{'yes' if ok else 'NO':5s}  {how}")
    lines += ["", "agree: P rounded to the decimals of the figure's entry (trailing zeros not counted) equals it, the bar label",
              "       (2P - 1, two decimals) is the same, the uncertainty (where entered) rounds to the entry, and the",
              "       arrow is within 1 degree of n*.",
              "", "Details (every grid):"] + wu_lines + cell_lines
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
