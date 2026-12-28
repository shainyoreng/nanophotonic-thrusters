"""Supplementary Note 6: recoil directionality of the thruster and of the reference structures (Fig. 1c).

What it produces
    Results/recoil_directionality_numbers.txt   every number quoted in Supplementary Note 6
    Results/recoil_directionality_macros.tex    the same numbers as LaTeX macros (\\input by notes/note6.tex)
    Results/recoil_directionality_values.json   P and n* of every case, with a fingerprint of its input field
    Results/fig_recoil_maps.pdf / .png          Supplementary figure: recoil maps over the incidence sphere

What it does
    For each structure the recoil F_rec(k) of the scattered light is assembled on the sphere of incidence
    directions and the directionality P = max_n <F_rec.n>_H(n) / <|F_rec|>_H(n) is evaluated with the code of
    Fig. 1c (../Fig1/data_generation: directionality.P_of, recoil_sphere, compute_reference_cells_directionality,
    compute_thruster_directionality). Nothing of that code or of its data is duplicated here. On top of the
    values of Fig. 1c the script evaluates: the two analytic limits; the coarser discretization of each solver;
    P with every second polar sample (10 deg) and with every second azimuth (90 deg) of the incidence grid; the
    symmetry residual of redundant solves; the power or momentum balance of every solve; and the thruster with
    its full-wave (T-matrix, l <= 5) recoil instead of the dipole model.

Reads
    ../Fig1/Data/reference_cells_recoil.txt, ../Fig1/Data/wu_motor_recoil.txt      solver results (RESULT lines)
    ../SupplementaryNote1/Data/si_data.npz                                         full-wave recoil of the thruster
    ../Fig1/Results/directionality_numbers.txt (if present)                        consistency check only

How to run
    python recoil_directionality.py [--workers N] [--recompute] [--figure-only]
    One evaluation of P takes about one minute and about 1.5 GB of memory; N (default 2) run side by side.
    Cases whose input field is unchanged since the last run are taken from the json file unless --recompute.

Tools: Python 3 with NumPy, SciPy and Matplotlib.
"""
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG1 = HERE.parent / "Fig1"
sys.path.insert(0, str(FIG1 / "data_generation"))
import directionality as Pm  # noqa: E402
import recoil_sphere as R  # noqa: E402
import compute_reference_cells_directionality as C  # noqa: E402

RESULTS = HERE / "Results"
SI_DATA = HERE.parent / "SupplementaryNote1" / "Data" / "si_data.npz"
FIG1_NUMBERS = FIG1 / "Results" / "directionality_numbers.txt"
C_LIGHT = 299792458.0
N_HSQ = 1.4                      # host index of the Wu et al. motor (momentum-balance check)
WU_SOURCE_PEAK = 0.146           # peak lateral force of the type I motor read from Fig. 2b of Wu et al. [pN per mW/um^2]

# order of Fig. 1c; key, label, macro stem
ORDER = [("inplane", "Ideal in-plane Kerker particle", "Inplane"),
         ("thruster", "Nanophotonic thruster", "Thruster"),
         ("wu", "Wu et al.", "Wu"),
         ("paniagua", "Paniagua-Dom\u00ednguez et al.", "Paniagua"),
         ("norder", "Norder et al.", "Norder"),
         ("andren", "Andr\u00e9n et al.", "Andren"),
         ("gao", "Gao et al.", "Gao"),
         ("srivastava", "Srivastava et al.", "Srivastava"),
         ("decker", "Decker et al.", "Decker"),
         ("sphere", "Ideal Kerker particle", "Sphere")]
# 2P - 1 as printed on the bars of Fig. 1c of the main text (the Wu bar is compared through FIG1_NUMBERS)
PRINTED = {"inplane": 1.00, "thruster": 0.96, "paniagua": 0.50, "norder": 0.29, "andren": 0.24, "gao": 0.22,
           "srivastava": 0.22, "decker": 0.20, "sphere": 0.00}
CELL_POL = {"norder": "unpol", "paniagua": "unpol", "andren": "x", "gao": "y", "srivastava": "x", "decker": "x"}
FIG1_NAMES = {"inplane": "Ideal in-plane Kerker particle", "thruster": "Nanophotonic thruster (this work)",
              "wu": "Wu et al., type I", "paniagua": "Paniagua-Dominguez et al.", "norder": "Norder et al.",
              "andren": "Andren et al.", "gao": "Gao et al.", "srivastava": "Srivastava et al.",
              "decker": "Decker et al.", "sphere": "Ideal Kerker particle"}       # rows of FIG1_NUMBERS
WU_SYM = [np.eye(3), R.MX @ R.MZ]
WU_HEL = -1                      # helicity label (solver convention) of the Wu et al. entry; its n* has n_z > 0
SHORT = {"inplane": "Ideal in-plane Kerker", "thruster": "Thruster", "wu": "Wu", "paniagua": "Paniagua-Dom\u00ednguez",
         "norder": "Norder", "andren": "Andr\u00e9n", "gao": "Gao", "srivastava": "Srivastava", "decker": "Decker",
         "sphere": "Ideal Kerker"}      # panel titles of the figure          # operations of the motor that keep the helicity


# ----------------------------------------------------------------------------------------------- fields
def fine_grid():
    th, ph = np.radians(np.arange(0.25, 180, 0.5)), np.radians(np.arange(1.0, 360, 2.0))
    return th, ph, Pm.unit(*np.meshgrid(th, ph, indexing="ij"))


def interpolate(F, st=1, sp=1):
    """recoil_sphere.interpolate_fine on every st-th polar and sp-th azimuthal sample of the solver grid."""
    TH, PH = R.TH, R.PH
    try:
        R.TH, R.PH = TH[::st], PH[::sp]
        return R.interpolate_fine(F[::st, ::sp])
    finally:
        R.TH, R.PH = TH, PH


def thruster_from_scan(key):
    """Unpolarized recoil of the thruster on the fine sphere from the 1 deg scan of si_data.npz.
    The scan is in the frame of the cylinder (axis z) with k = (-sin t, 0, cos t), t = 0..90 deg, and linear
    polarizations chi = 0 (in the plane of incidence) ... 90 deg (normal to it); unpolarized = mean of the two.
    Other directions follow from the rotation about z and the mirror z -> -z of the cylinder."""
    d = np.load(SI_DATA)
    t, chi = np.radians(d["TH"]), d["CHI"]
    Fu = 0.5 * (d[key][:, np.argmin(abs(chi - 0))] + d[key][:, np.argmin(abs(chi - 90))])
    th, ph, _ = fine_grid()
    up = np.where(th <= np.pi / 2, th, np.pi - th)
    f = CubicSpline(t, Fu, axis=0)(up)                                   # (n_theta, 3), k azimuth 180 deg
    f[th > np.pi / 2, 2] *= -1
    c, s = np.cos(ph - np.pi), np.sin(ph - np.pi)
    F = np.empty((len(th), len(ph), 3))
    F[..., 0] = f[:, None, 0] * c - f[:, None, 1] * s
    F[..., 1] = f[:, None, 0] * s + f[:, None, 1] * c
    F[..., 2] = f[:, None, 2]
    return th, ph, F


def wu_lines():
    out = {}
    for p in R.DATA:
        for line in p.read_text().splitlines():
            r = line.split()
            if line.startswith("RESULT") and "/sph" in r[1]:
                out.setdefault(r[1], []).append([float(v) for v in r[2:14]])
    return {k: np.array(v) for k, v in out.items()}


def build_cases():
    """-> cases {name: (theta, phi, F on the fine sphere)}, meta (bookkeeping per structure)."""
    import compute_thruster_directionality as T
    cases, meta = {}, {}
    th, ph, kh = fine_grid()
    parts = T.particles()
    cases["inplane"] = (th, ph, T.recoil(parts["ideal in-plane Kerker particle"], kh))
    cases["sphere"] = (th, ph, T.recoil(parts["ideal Kerker particle"], kh))
    cases["thruster"] = (th, ph, T.recoil(parts["thruster"], kh))
    cases["thruster_fullwave"] = thruster_from_scan("Frec_body")
    cases["thruster_dipole_scan"] = thruster_from_scan("Frec_body_d")
    meta["thruster"] = dict(panel_d=T.check_against_panel_d(parts["thruster"]))

    # Wu et al. type I motor (one helicity; the mirrors exchange the helicities)
    wl = wu_lines()
    lam = sorted({float(v) for a in wl.values() for v in a[:, 0]})
    assert len(lam) == 1, f"wu_motor_recoil.txt holds more than one wavelength: {lam}"
    recs = {m: r for (kind, method, m), r in R.load().items() if kind == "I" and method == "COMSOL"}
    meshes = sorted(recs)
    for m in meshes:
        for hel in (1, -1):
            cases[f"wu/h{m:g}/hel{hel:+d}"] = interpolate(R.grid(recs[m], "I", hel))
    fine = meshes[0]
    grids = {h: R.grid(recs[fine], "I", h) for h in (1, -1, None)}
    cases["wu/unpolarized"] = interpolate(grids[None])
    cases["wu/polar10"] = interpolate(grids[WU_HEL], st=2)
    cases["wu/azimuth90"] = interpolate(grids[WU_HEL], sp=2)
    # redundant solves: azimuths 90 and 270 deg map onto themselves under x -> -x, polar 90 deg under z -> -z
    rec, res = recs[fine], []
    scale = np.mean([np.linalg.norm(v) for v in rec.values()])
    for (a, f, h), v in rec.items():
        if f in (90.0, 270.0) and (a, f, -h) in rec:
            res.append(np.linalg.norm(R.MX @ v - rec[(a, f, -h)]) / scale)
        if a == 90.0 and (a, f, -h) in rec:
            res.append(np.linalg.norm(R.MZ @ v - rec[(a, f, -h)]) / scale)
    bal, lat = {}, {}
    for tag, a in wl.items():
        ar, fr = np.radians(a[:, 1]), np.radians(a[:, 2])
        k = np.stack([np.sin(ar) * np.cos(fr), np.sin(ar) * np.sin(fr), np.cos(ar)], 1)
        ext = N_HSQ * (a[:, 10] + a[:, 11]) * 1e-18 * 1e9 / C_LIGHT * 1e12          # pN per mW/um^2
        bal[tag] = float(np.max(np.linalg.norm(a[:, 4:7] - a[:, 7:10] - ext[:, None] * k, axis=1) / ext))
        nrm = a[a[:, 1] == 0]
        lat[tag] = [float(abs(nrm[nrm[:, 3] == h][0, 4])) for h in (1, -1)]         # |F_x| at normal incidence
    meta["wu"] = dict(lam=lam[0], meshes=meshes, solves=len(recs[fine]), directions=len(recs[fine]) // 2,
                      sym=float(max(res)), nsym=len(res), balance=max(bal.values()),
                      lateral=lat[[t for t in lat if t.endswith(f"h{fine:g}")][0]],
                      grid=grids[WU_HEL], solved=sorted({(a, f) for a, f, _ in rec}))

    # published unit cells
    data = C.load()
    extra = {}
    for line in C.DATA.read_text().splitlines():
        r = line.split()
        if line.startswith("RESULT"):
            kv = dict(x.split("=") for x in r if "=" in x)
            e = extra.setdefault(r[1], dict(N=set(), it=[], res=[], lam=set()))
            e["lam"].add(float(r[2]))
            if kv:
                e["N"].add(int(kv["N"])); e["it"].append(int(kv["it"])); e["res"].append(float(kv["res"]))
    for (cell, pol, d), v in data.items():
        lin = pol != "unpol"
        group = (C.GROUPS_LIN if lin else C.GROUPS)[cell]
        F = C.full_grid(v["rec"], group, lin)
        assert not np.isnan(F).any(), (cell, d)
        cases[f"{cell}/{d:.6g}"] = interpolate(F)
        ds = sorted(x for (c, _, x) in data if c == cell)
        m = meta.setdefault(cell, dict(ds=ds, balance={}, solves={}, pol=pol))
        m["balance"][d] = float(max(map(abs, v["ext"])))
        m["solves"][d] = len(v["rec"])
        if d == ds[0]:
            cases[f"{cell}/polar10"] = interpolate(F, st=2)
            cases[f"{cell}/azimuth90"] = interpolate(F, sp=2)
            dirs = {}
            for t in R.TH:
                for p in R.PH:
                    f = C.solved(v["rec"], t, 0 if t in (0, 180) else p, lin)
                    if f is not None:
                        dirs[(float(t), 0.0 if t in (0, 180) else float(p))] = f
            scale = np.mean([np.linalg.norm(f) for f in dirs.values()])
            res = []
            for (t, p), f in dirs.items():
                kt = Pm.unit(np.radians(t), np.radians(p))
                for g in group[1:]:
                    t2, p2 = C.to_grid(g @ kt)
                    key = (float(5 * round(t2 / 5)), float((45 * round(p2 / 45)) % 360))
                    if key[0] in (0.0, 180.0):
                        key = (key[0], 0.0)
                    if key in dirs:
                        res.append(np.linalg.norm(g @ f - dirs[key]) / scale)
            m.update(directions=len(dirs), sym=float(max(res)), nsym=len(res), grid=F, solved=sorted(dirs),
                     group=group)
    for tag, e in extra.items():
        cell = "norder" if tag.startswith("N/") else tag.split("/")[0]
        meta[cell].setdefault("lam", set()).update(e["lam"])
        if e["N"]:
            d = float(tag.split("/")[-1][1:])
            meta[cell].setdefault("dda", {})[d] = dict(N=sorted(e["N"]), it=max(e["it"]), res=max(e["res"]))
    return cases, meta


# ----------------------------------------------------------------------------------------------- P
def fingerprint(case):
    h = hashlib.sha1()
    for a in case:
        h.update(np.ascontiguousarray(np.round(np.asarray(a, float), 12)).tobytes())
    return h.hexdigest()


def _p_of(item):
    name, case = item
    P, n = Pm.P_of(*case)
    return name, float(P), [float(x) for x in n]


def evaluate(cases, workers, recompute):
    path = RESULTS / "recoil_directionality_values.json"
    stored = json.loads(path.read_text()) if path.exists() and not recompute else {}
    vals, todo = {}, []
    for name, case in cases.items():
        fp = fingerprint(case)
        if name in stored and stored[name]["fingerprint"] == fp:
            vals[name] = stored[name]
        else:
            vals[name] = dict(fingerprint=fp)
            todo.append((name, case))
    print(f"{len(cases)} cases, {len(todo)} to evaluate", flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for name, P, n in ex.map(_p_of, todo):
                vals[name].update(P=P, n=n)
                print(f"  {name}: P = {P:.4f}", flush=True)
                path.write_text(json.dumps({k: v for k, v in vals.items() if "P" in v}, indent=1), newline="\n")
    path.write_text(json.dumps(vals, indent=1), newline="\n")
    return vals


# ----------------------------------------------------------------------------------------------- report
def angles(n):
    return float(np.degrees(np.arccos(np.clip(n[2], -1, 1)))), float(np.degrees(np.arctan2(n[1], n[0])) % 360)


def canonical(n, group):
    """Representative of the symmetry-equivalent maximisers {g n}: largest z, then x, then y."""
    return max((np.round(g @ np.asarray(n), 9) + 0.0 for g in group), key=lambda v: (v[2], v[0], v[1]))


def angle_between(n1, n2, group):
    return min(float(np.degrees(np.arccos(np.clip(np.dot(g @ np.asarray(n1), n2), -1, 1)))) for g in group)


def hemisphere_stats(case, n):
    """<F.n>_H, <|F|>_H with the weights of directionality.P_of; and the integrand F.n / <|F|>_H on the grid."""
    th, ph, F = case
    k = Pm.unit(*np.meshgrid(th, ph, indexing="ij"))
    w = np.sin(th)[:, None] * np.ones(len(ph))
    H = np.clip(0.5 - (k @ n) / Pm.EDGE, 0.0, 1.0)
    den = (w * H * np.linalg.norm(F, axis=-1)).sum() / (w * H).sum()
    return (F @ n) / den, k @ n


def summarize(vals, meta):
    """-> (lines of the numbers file, macros {name: text}, rows used by the figure)."""
    L, M, rows = [], {}, {}

    def pct(x):
        return f"{100 * x:.1f}"

    def sci(x):
        if x < 1e-12:
            return "<10^{-12}"
        m, e = f"{x:.0e}".split("e")
        return rf"{m}\times 10^{{{int(e)}}}"

    def put(stem, P, err=None):
        M[stem + "P"] = f"{P:.3f}"
        M[stem + "D"] = f"{2 * P - 1 + 0.0:.2f}".replace("-0.00", "0.00")
        if err is not None:
            M[stem + "Perr"] = f"{err:.3f}" if err >= 5e-4 else f"{err:.4f}"
            M[stem + "Derr"] = f"{2 * err:.3f}" if 2 * err >= 5e-4 else f"{2 * err:.4f}"

    L += ["Supplementary Note 6 -- numbers (written by recoil_directionality.py)", "=" * 100,
          "P = max_n <F_rec.n>_H(n) / <|F_rec|>_H(n); the bars of Fig. 1c show 2P - 1.",
          "n*: polar angle from +z and azimuth from +x in the frame of each structure (deg).", ""]

    L.append("[analytic limits, evaluated with the code and the angular grids used for every structure]")
    for key, exact in (("sphere", 0.5), ("inplane", 1.0)):
        v = vals[key]
        L.append(f"{key}: P = {v['P']:.5f} (exact {exact:g}); P - exact = {v['P'] - exact:+.1e}; 2P - 1 = {2 * v['P'] - 1:.4f}")
        put({"sphere": "Sphere", "inplane": "Inplane"}[key], v["P"])
        M[{"sphere": "Sphere", "inplane": "Inplane"}[key] + "Dev"] = sci(abs(v["P"] - exact))
    t, p = angles(vals["inplane"]["n"])
    L += [f"inplane: n* at polar angle {t:.2f} deg (the axis; +z and -z are equivalent)", ""]
    rows["inplane"] = np.array(vals["inplane"]["n"]); rows["sphere"] = np.array([0.0, 0.0, 1.0])

    L.append("[nanophotonic thruster, unpolarized light]")
    v, fw, ds = vals["thruster"], vals["thruster_fullwave"], vals["thruster_dipole_scan"]
    t, p = angles(v["n"])
    L += [f"dipole model (polarizabilities of the sail simulations): P = {v['P']:.4f}, 2P - 1 = {2 * v['P'] - 1:.4f}; n* at {min(t, 180 - t):.2f} deg from the axis",
          f"   recoil against Fig. 1d (panel_d_scattering.scatter), largest relative difference: {meta['thruster']['panel_d']:.1e}",
          f"dipole model (dipole block of the reference T-matrix, 1 deg scan): P = {ds['P']:.4f}, 2P - 1 = {2 * ds['P'] - 1:.4f}",
          f"full wave (T-matrix, l <= 5, 1 deg scan): P = {fw['P']:.4f}, 2P - 1 = {2 * fw['P'] - 1:.4f}; n* at {min(angles(fw['n'])[0], 180 - angles(fw['n'])[0]):.2f} deg from the axis",
          f"full wave minus dipole model: dP = {fw['P'] - v['P']:+.4f}, d(2P - 1) = {2 * (fw['P'] - v['P']):+.4f}", ""]
    put("Thruster", v["P"]); put("ThrusterFW", fw["P"]); put("ThrusterScan", ds["P"])
    M["ThrusterFWDiff"] = f"{2 * (fw['P'] - v['P']):.3f}"
    rows["thruster"] = np.array(v["n"])

    L.append("[Wu et al. type I motor, circularly polarized light]")
    w = meta["wu"]
    fine, coarse = w["meshes"][0], w["meshes"][1]
    hp, hm = f"hel{WU_HEL:+d}", f"hel{-WU_HEL:+d}"
    P1, P2 = vals[f"wu/h{fine:g}/{hp}"]["P"], vals[f"wu/h{coarse:g}/{hp}"]["P"]
    n1 = canonical(vals[f"wu/h{fine:g}/{hp}"]["n"], WU_SYM)
    t, p = angles(n1)
    Pm1 = vals[f"wu/h{fine:g}/{hm}"]["P"]
    nm1 = np.array(vals[f"wu/h{fine:g}/{hm}"]["n"])
    shift = angle_between(vals[f"wu/h{coarse:g}/{hp}"]["n"], n1, WU_SYM)
    L += [f"wavelength {w['lam']:g} nm; gold meshes {fine:g} and {coarse:g} nm; {w['solves']} solves per mesh ({w['directions']} directions x 2 helicities)",
          f"helicity {WU_HEL:+d} (quoted): P = {P1:.4f} ({fine:g} nm), {P2:.4f} ({coarse:g} nm); |difference| = {abs(P1 - P2):.4f}; 2P - 1 = {2 * P1 - 1:.4f} +- {2 * abs(P1 - P2):.4f}",
          f"   n* = ({n1[0]:+.3f}, {n1[1]:+.3f}, {n1[2]:+.3f}): polar {t:.1f} deg, azimuth {p:.1f} deg; equivalent: (x, z) -> (-x, -z)",
          f"   n* between the two meshes: {shift:.2f} deg",
          f"helicity {-WU_HEL:+d}: P = {Pm1:.4f}; n* = ({nm1[0]:+.3f}, {nm1[1]:+.3f}, {nm1[2]:+.3f}); angle to the mirror image (x -> -x) of the quoted direction: {angle_between(R.MX @ nm1, n1, WU_SYM):.2f} deg",
          f"helicity average (unpolarized light, not plotted): P = {vals['wu/unpolarized']['P']:.4f}, 2P - 1 = {2 * vals['wu/unpolarized']['P'] - 1:.4f}",
          f"angular sampling: P = {vals['wu/polar10']['P']:.4f} with 10 deg polar steps (change {vals['wu/polar10']['P'] - P1:+.4f}), {vals['wu/azimuth90']['P']:.4f} with 90 deg azimuth steps (change {vals['wu/azimuth90']['P'] - P1:+.4f})",
          f"symmetry residual of redundant solves ({w['nsym']} pairs), max |g F(k) - F(g k)| / mean |F|: {w['sym']:.1e}",
          f"momentum balance, max |F - F_rec - (n/c)(P_abs + P_sca) k| / ((n/c)(P_abs + P_sca)) over all solves: {w['balance']:.1e}",
          f"lateral force at normal incidence, |F_x|: {w['lateral'][0]:.4f} (helicity +1), {w['lateral'][1]:.4f} (helicity -1) pN per mW/um^2",
          f"   mean of the two / peak of the type I curve in Fig. 2b of the source ({WU_SOURCE_PEAK:g}, read from the figure): {np.mean(w['lateral']) / WU_SOURCE_PEAK:.2f}", ""]
    put("Wu", P1, abs(P1 - P2))
    M.update(WuLambda=f"{w['lam']:g}", WuTheta=f"{t:.1f}", WuPhi=f"{p:.1f}", WuSolves=str(w["solves"]),
             WuDirections=str(w["directions"]), WuBalance=pct(w["balance"]), WuSym=sci(w["sym"]),
             WuOtherP=f"{Pm1:.3f}", WuUnpolD=f"{2 * vals['wu/unpolarized']['P'] - 1:.2f}",
             WuPolarTen=f"{abs(vals['wu/polar10']['P'] - P1):.3f}", WuAzimuthNinety=f"{abs(vals['wu/azimuth90']['P'] - P1):.3f}",
             WuLateral=f"{np.mean(w['lateral']):.2f}", WuLateralRatio=f"{np.mean(w['lateral']) / WU_SOURCE_PEAK:.1f}",
             WuUnpolP=f"{vals['wu/unpolarized']['P']:.3f}", WuFine=f"{fine:g}", WuCoarse=f"{coarse:g}",
             WuNstarShift=f"{shift:.1f}")
    rows["wu"] = n1

    for key, label, stem in ORDER:
        if key not in CELL_POL:
            continue
        m = meta[key]
        ds_ = m["ds"]
        Ps = [vals[f"{key}/{d:.6g}"]["P"] for d in ds_]
        n1 = canonical(vals[f"{key}/{ds_[0]:.6g}"]["n"], m["group"])
        t, p = angles(n1)
        lam = sorted(m["lam"])
        pol = "unpolarized light" if m["pol"] == "unpol" else f"linear polarization, E along {m['pol']}"
        L.append(f"[{label}, {pol}]")
        L.append(f"wavelength {lam[0]:g} nm; {m['solves'][ds_[0]]} solves, {m['directions']} solved incidence directions; symmetry group of order {len(m['group'])}")
        names = [f"d = {d:g} nm" if "dda" in m else f"mesh level m{round(1 / d)}" for d in ds_]
        for d, nm_, P in zip(ds_, names, Ps):
            extra = ""
            if "dda" in m:
                e = m["dda"][d]
                extra = f"; N = {'/'.join(map(str, e['N']))} dipoles, largest residual {e['res']:.1e}, at most {e['it']} iterations"
            L.append(f"{nm_}: P = {P:.4f}, 2P - 1 = {2 * P - 1:.4f}; largest power-balance error {m['balance'][d]:.1e}{extra}")
        err = abs(Ps[0] - Ps[1]) if len(Ps) > 1 else None
        if err is not None:
            L.append(f"   |difference| between the two finest: {err:.4f} in P, {2 * err:.4f} in 2P - 1; n* shift {angle_between(vals[f'{key}/{ds_[1]:.6g}']['n'], n1, m['group']):.2f} deg")
            M[stem + "NstarShift"] = f"{angle_between(vals[f'{key}/{ds_[1]:.6g}']['n'], n1, m['group']):.1f}"
        else:
            L.append("   single discretization")
        L.append(f"   n* = ({n1[0]:+.3f}, {n1[1]:+.3f}, {n1[2]:+.3f}): polar {t:.1f} deg, azimuth {p:.1f} deg (representative of {len(m['group'])} symmetry-equivalent directions)")
        dp, da = vals[f"{key}/polar10"]["P"] - Ps[0], vals[f"{key}/azimuth90"]["P"] - Ps[0]
        L.append(f"angular sampling: P = {vals[f'{key}/polar10']['P']:.4f} with 10 deg polar steps (change {dp:+.4f}), {vals[f'{key}/azimuth90']['P']:.4f} with 90 deg azimuth steps (change {da:+.4f})")
        L.append(f"symmetry residual of redundant solves ({m['nsym']} pairs), max |g F(k) - F(g k)| / mean |F|: {m['sym']:.1e}")
        L.append("")
        put(stem, Ps[0], err)
        M.update({stem + "Lambda": f"{lam[0]:g}", stem + "Theta": f"{t:.1f}", stem + "Phi": f"{p:.1f}",
                  stem + "Solves": str(m["solves"][ds_[0]]), stem + "Directions": str(m["directions"]),
                  stem + "Balance": sci(m["balance"][ds_[0]]) if "dda" in m else pct(m["balance"][ds_[0]]),
                  stem + "Sym": sci(m["sym"]), stem + "PolarTen": f"{abs(dp):.3f}", stem + "AzimuthNinety": f"{abs(da):.3f}"})
        if "dda" in m:
            M[stem + "Dipoles"] = "/".join(f"{x / 1000:.0f}" for d in ds_[:2] for x in m["dda"][d]["N"][:1])
            M[stem + "DipolesFine"] = f"{m['dda'][ds_[0]]['N'][0]}"
            M[stem + "Residual"] = sci(max(m["dda"][d]["res"] for d in ds_))
        if len(ds_) > 2:
            M[stem + "Pthird"] = f"{Ps[2]:.3f}"
        if len(ds_) > 1:
            M[stem + "Psecond"] = f"{Ps[1]:.3f}"
            if "dda" not in m:
                M[stem + "BalanceSecond"] = pct(m["balance"][ds_[1]])
        if key == "srivastava":
            M[stem + "FromY"] = f"{np.degrees(np.arccos(abs(n1[1]))):.0f}"       # angle between n* and the ridges
            L.insert(-1, f"   angle between n* and the y axis (direction of the ridges): {np.degrees(np.arccos(abs(n1[1]))):.1f} deg")
        rows[key] = n1

    L.append("[comparison with the bars printed in Fig. 1c of the main text]")
    quoted = {"inplane": vals["inplane"]["P"], "thruster": vals["thruster"]["P"], "sphere": vals["sphere"]["P"]}
    quoted.update({k: vals[f"{k}/{meta[k]['ds'][0]:.6g}"]["P"] for k in CELL_POL})
    ok = True
    for key, label, _ in ORDER:
        if key in PRINTED:
            d = round(2 * quoted[key] - 1 + 1e-12, 2) + 0.0
            ok &= abs(d - PRINTED[key]) < 5e-3
            L.append(f"{label}: 2P - 1 = {2 * quoted[key] - 1:.4f} -> {d:.2f}; printed {PRINTED[key]:.2f}: {'agrees' if abs(d - PRINTED[key]) < 5e-3 else 'DIFFERS'}")
    L.append(f"Wu et al.: 2P - 1 = {2 * P1 - 1:.4f} -> {2 * P1 - 1:.2f} (compared through Fig1/Results/directionality_numbers.txt below)")
    L.append(f"all nine: {'agree' if ok else 'NOT ALL AGREE'}")
    L.append("")
    L.append("[comparison with Fig1/Results/directionality_numbers.txt]")
    if FIG1_NUMBERS.exists():
        rows_fig1 = {}
        for line in FIG1_NUMBERS.read_text(encoding="utf-8", errors="replace").splitlines():
            for key, name in FIG1_NAMES.items():
                if line.startswith(name + " ") and key not in rows_fig1:
                    try:
                        rows_fig1[key] = float(line[len(name):].split()[0])
                    except (ValueError, IndexError):
                        pass
        mine = {"wu": P1, **quoted}
        worst = 0.0
        for key, label, _ in ORDER:
            if key in rows_fig1:
                worst = max(worst, abs(rows_fig1[key] - mine[key]))
                L.append(f"{label}: P here {mine[key]:.4f}; in that file {rows_fig1[key]:.4f}; difference {abs(rows_fig1[key] - mine[key]):.1e}")
            else:
                L.append(f"{label}: P here {mine[key]:.4f}; no row found in that file")
        L.append(f"largest difference over the {len(rows_fig1)} rows found: {worst:.1e}")
    else:
        L.append("file not present when this script was run")
    return L, M, rows, quoted


# ----------------------------------------------------------------------------------------------- figure
def figure(cases, vals, meta, rows, quoted):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fine = meta["wu"]["meshes"][0]
    field = {"inplane": "inplane", "thruster": "thruster", "sphere": "sphere", "wu": f"wu/h{fine:g}/hel{WU_HEL:+d}"}
    field.update({k: f"{k}/{meta[k]['ds'][0]:.6g}" for k in CELL_POL})
    quoted = dict(quoted, wu=vals[field["wu"]]["P"])
    fig, axs = plt.subplots(2, 5, figsize=(6.3, 3.6), sharex=True, sharey=True)
    for i, (ax, (key, label, _)) in enumerate(zip(axs.ravel(), ORDER)):
        th, ph, F = cases[field[key]]
        n = np.asarray(rows[key], float)
        integrand, kn = hemisphere_stats((th, ph, F), n)
        x, y = np.degrees(ph), np.cos(th)
        im = ax.pcolormesh(x, y, integrand, cmap="RdBu_r", vmin=-2, vmax=2, shading="nearest", rasterized=True)
        ax.contourf(x, y, kn, levels=[0, 2], colors="white", alpha=0.55)
        ax.contour(x, y, kn, levels=[0], colors="k", linewidths=0.6, linestyles="--")
        if key in meta and "solved" in meta[key]:
            s = np.array(meta[key]["solved"])
            s = s[(s[:, 0] > 0) & (s[:, 0] < 180)]
            ax.plot(s[:, 1], np.cos(np.radians(s[:, 0])), ".", color="k", ms=1.3, mew=0)
        ax.set_title(f"{SHORT[key]}\n$2P-1={abs(round(2 * quoted[key] - 1, 2)):.2f}$", fontsize=7.5, pad=3)
        ax.text(0.04, 0.05, "abcdefghij"[i], transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
        ax.set_xlim(0, 360); ax.set_ylim(-1, 1)
        ax.set_xticks([0, 90, 180, 270]); ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    for ax in axs[1]:
        ax.set_xlabel(r"azimuth $\varphi$ [deg]")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$\cos\vartheta=\hat{k}_z$")
    fig.subplots_adjust(left=0.075, right=0.89, bottom=0.115, top=0.905, wspace=0.14, hspace=0.42)
    cax = fig.add_axes([0.905, 0.115, 0.013, 0.79])
    cb = fig.colorbar(im, cax=cax, extend="both")
    cb.set_label(r"$\mathbf{F}_{\mathrm{rec}}\cdot\hat{\mathbf{n}}^{*}\,/\,\langle|\mathbf{F}_{\mathrm{rec}}|\rangle$")
    cb.outline.set_linewidth(0.6)
    fig.savefig(RESULTS / "fig_recoil_maps.pdf", dpi=600)
    fig.savefig(RESULTS / "fig_recoil_maps.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--figure-only", action="store_true")
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    cases, meta = build_cases()
    vals = evaluate(cases, a.workers, a.recompute)
    L, M, rows, quoted = summarize(vals, meta)
    if not a.figure_only:
        (RESULTS / "recoil_directionality_numbers.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        tex = ["% written by recoil_directionality.py -- do not edit"]
        tex += [rf"\newcommand{{\NSix{k}}}{{{v}}}" for k, v in sorted(M.items())]
        (RESULTS / "recoil_directionality_macros.tex").write_text("\n".join(tex) + "\n", encoding="utf-8", newline="\n")
    figure(cases, vals, meta, rows, quoted)
    print("\n".join(L))


if __name__ == "__main__":
    main()
