"""Directionality P (and 2P - 1) of the published unit cells of Fig. 1c from the solver results.

Cells: Norder et al. and Paniagua-Dominguez et al. (unpolarized), Andren et al., Srivastava et al., Decker
et al. (linear, E along x) and Gao et al. (linear, E along y).

Reads Data/reference_cells_recoil.txt (RESULT lines of the FFT-DDA scripts norder_dda_recoil.py and
decker_dda_recoil.py, tag "<cell>/.../dda<lambda>/d<spacing>", and of the COMSOL jobs written by
make_comsol_cell_recoil_java.py and make_comsol_paniagua_recoil_java.py, tag "<cell>/<pol>/c<lambda>/m<level>").
For each (cell, grid): the recoil on the solved directions (helicity average for unpolarized light; the
linear-polarization value otherwise) is spread over the whole 5 x 45 deg sphere with the cell's symmetry
group (F(g k) = g F(k)), then P and n* as defined in directionality.P_of, after the interpolation of
recoil_sphere.interpolate_fine.  The value quoted is the finest grid; the uncertainty is its difference
from the next grid (where two exist).

Run:    python compute_reference_cells_directionality.py [cell ...]     (default: all cells)
Writes: nothing (prints the table; compute_all_directionality.py writes Results/directionality_numbers.txt)
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import directionality as Pm  # noqa: E402
import recoil_sphere as R  # noqa: E402

DATA = HERE.parent / "Data" / "reference_cells_recoil.txt"   # DDA and COMSOL RESULT lines


def mirrors(*axes):
    gs = [np.eye(3)]
    for a in axes:
        M = np.eye(3); M[a, a] = -1
        gs = gs + [M @ g for g in gs]
    return gs


GROUPS = {"norder": mirrors(2), "paniagua": mirrors(1, 2)}
# linear polarisation along the paper's axis e0: only symmetries with g e0 = +-e0 survive
GROUPS_LIN = {"andren": mirrors(1, 2), "gao": mirrors(1), "srivastava": mirrors(1), "decker": mirrors(0, 1, 2)}


def solved(rec, ths, phs, lin):
    """Force at a solved direction: helicity average (unpolarised) or the linear-polarisation value
    (code 0; where k || e0 the projection vanishes and the two orthogonal waves +-2 are averaged)."""
    pair = (2, -2) if lin else (1, -1)
    if lin and (ths, phs, 0) in rec:
        return rec[(ths, phs, 0)]
    if (ths, phs, pair[0]) in rec and (ths, phs, pair[1]) in rec:
        return 0.5 * (rec[(ths, phs, pair[0])] + rec[(ths, phs, pair[1])])
    return None


def to_grid(k):
    th = np.degrees(np.arccos(np.clip(k[2], -1, 1)))
    ph = np.degrees(np.arctan2(k[1], k[0])) % 360
    return th, ph


def full_grid(rec, group, lin=False):
    F = np.full((len(R.TH), len(R.PH), 3), np.nan)
    for i, t in enumerate(R.TH):
        for j, p in enumerate(R.PH):
            kt = Pm.unit(np.radians(t), np.radians(p))
            for g in group:
                th, ph = to_grid(g.T @ kt)
                ths, phs = 5 * round(th / 5), (45 * round(ph / 45)) % 360
                if abs(th - ths) > 0.01 or (ths not in (0, 180) and min(abs(ph - phs), 360 - abs(ph - phs)) > 0.01):
                    continue
                if ths in (0, 180):
                    phs = 0
                f = solved(rec, ths, phs, lin)
                if f is not None:
                    F[i, j] = g @ f
                    break
    return F


def load():
    data = {}
    for line in DATA.read_text().splitlines():
        if not line.startswith("RESULT"):
            continue
        r = line.split()
        tag = r[1].split("/")
        cell = "norder" if tag[0] == "N" else tag[0]
        pol = tag[1][3:] if tag[1].startswith("lin") else "unpol"     # "x" / "y" / "unpol"
        # grid size: DDA "d<nm>"; COMSOL "m<level>" (a higher level is finer: stored as 1/level)
        d = float(tag[-1][1:]) if tag[-1][0] == "d" else 1.0 / float(tag[-1][1:])
        rel = [float(x.split("=")[1]) for x in r if x.startswith("ext_minus_sca_rel=")]
        key = (cell, pol, d)
        data.setdefault(key, {"rec": {}, "ext": []})
        data[key]["rec"][(float(r[3]), float(r[4]), int(r[5]))] = np.array([float(v) for v in r[9:12]])
        if not rel and len(r) >= 14:          # COMSOL: lossless cell, so P_abs / P_sca is the power-balance error
            rel = [float(r[13]) / float(r[12])]
        data[key]["ext"] += rel
    return data


def grid_name(d):
    """Printed name of a grid: the DDA spacing, or the COMSOL mesh level (stored as 1/level by load())."""
    return f"mesh m{round(1 / d)}" if d <= 1 else f"d={d:g} nm"


def evaluate(only=()):
    """-> (res, lines): res[(name, d)] = dict(P, n, solves, balance) per cell and grid, and the printed lines."""
    data = load()
    if only:
        data = {k: v for k, v in data.items() if k[0] in only}
    res, lines = {}, []
    for (cell, pol, d), v in sorted(data.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[0][2])):
        lin = pol != "unpol"
        F = full_grid(v["rec"], (GROUPS_LIN if lin else GROUPS)[cell], lin)
        name = f"{cell}[{'E||' + pol if lin else 'unpol'}]"
        if np.isnan(F).any():
            lines.append(f"{name} {grid_name(d)}: incomplete ({len(v['rec'])} solves, {int(np.isnan(F[..., 0]).sum())} grid points missing)")
            continue
        P, n = Pm.P_of(*R.interpolate_fine(F))
        res[(name, d)] = dict(P=P, n=n, solves=len(v["rec"]), balance=max(map(abs, v["ext"])))
        lines.append(f"{name} {grid_name(d)} ({len(v['rec'])} solves, max power-balance error {max(map(abs, v['ext'])):.1e}): "
                     f"P = {P:.4f}  2P-1 = {2 * P - 1:.4f}   {Pm.describe(n)}")
    for cell in sorted({c for c, _ in res}):
        ds = sorted(d for c, d in res if c == cell)
        if len(ds) >= 2:
            (P1, n1), (P2, _) = [(res[(cell, x)]["P"], res[(cell, x)]["n"]) for x in ds[:2]]
            lines.append(f"RESULT {cell}: P = {P1:.4f} +- {abs(P1 - P2):.4f}   2P-1 = {2 * P1 - 1:.4f} +- "
                         f"{2 * abs(P1 - P2):.4f} ({grid_name(ds[0])} against {grid_name(ds[1])})   {Pm.describe(n1)}")
    return res, lines


def main():
    print("\n".join(evaluate(sys.argv[1:])[1]))


if __name__ == "__main__":
    main()
