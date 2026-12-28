"""Numbers and tables of Supplementary Note 1 (dipole polarizabilities of the silicon disk) and of Table 1 of the paper.

Produces: every number quoted in Supplementary Note 1 -- geometry, refractive index, the four polarizabilities in
          all normalizations, radiation-reaction (optical-theorem) check, T-matrix structure, numerical
          convergence, the validations (Mie spheres, three-dimensional finite elements, EBCM, COMSOL), the
          resonance wavelengths, the values used in the sail simulations and their deviation from the full
          precision -- and the two LaTeX tables of the Note.
Reads:    Data/si_data.npz, Data/si_data.json                          (T-matrix data of the thruster)
          Data/validation/T_sphere_*.npy, T_fem3d_*.npy, ebcm_*.json   (validation data)
          Data/comsol/polarizability_retrieval_results.txt             (COMSOL cross-check)
          data_generation/kerker_scan.py, compute_tmatrix_data.py      (parsed, not imported: silicon table, geometry)
          ../../simulation/config.py, constants.py                     (polarizabilities used by the sail simulations)
Writes:   Results/note1_numbers.txt, Results/table_polarizabilities.tex, Results/table_simulation_values.tex
Run:      python analyze_polarizabilities.py      (from any folder; a few seconds; NumPy and SciPy only)
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "simulation"))
import tmatrix_tools as TT  # noqa: E402
from config import SimulationConfig  # noqa: E402
from constants import C0, EPS0, MU0  # noqa: E402

DATA = HERE / "Data"
RES = HERE / "Results"
LAM0 = 1064.0                                 # nm
L = 5
NAMES = ["e_perp", "e_par", "m_perp", "m_par"]
TEX = [r"\alpha_{e\perp}", r"\alpha_{e\parallel}", r"\alpha_{m\perp}", r"\alpha_{m\parallel}"]
# Table 1 of the paper as printed (normalized polarizability, and volume in 10^6 nm^3), for the consistency check
PAPER_TABLE1 = [(0.4855 + 0.6187j, 3.537 + 4.506j), (0.4512 + 0.2849j, 3.286 + 2.075j),
                (-0.4191 + 0.7706j, -3.053 + 5.613j), (-0.3962 + 0.1951j, -2.886 + 1.421j)]

_lines = []


def out(s=""):
    _lines.append(s)
    print(s)


def cfmt(z, nd):
    return "%.*f %s %.*f i" % (nd, z.real, "+" if z.imag >= 0 else "-", nd, abs(z.imag))


def ctex(z, nd):
    s = r"%.*f %s %.*f\,\ii" % (nd, abs(z.real), "+" if z.imag >= 0 else "-", nd, abs(z.imag))
    return ("-" if z.real < 0 else r"\phantom{-}") + s


def parse_assignment(path, name):
    """Value node of the module-level assignment `name = ...` (or of `name, ... = ...`) in a Python source file."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == name:
                return node.value
            if isinstance(tgt, ast.Tuple):
                ids = [e.id for e in tgt.elts]
                if name in ids:
                    return node.value.elts[ids.index(name)]
    raise KeyError(name)


def silicon_index(lam, GK):
    """Green & Keevers table -> n + i kappa: linear interpolation of n, log-linear of the absorption coefficient
    (1/cm); the formula of data_generation/kerker_scan.n_si."""
    n = np.interp(lam, GK[:, 0], GK[:, 2])
    a = np.exp(np.interp(lam, GK[:, 0], np.log(GK[:, 1])))
    return n + 1j * a * lam * 1e-7 / (4 * np.pi)


def main():
    d = np.load(DATA / "si_data.npz")
    js = json.load(open(DATA / "si_data.json"))
    T = d["T_reference"]
    at = d["at_reference"]
    k = 2 * np.pi / LAM0                       # 1/nm
    ksi = k * 1e9                              # 1/m

    out("Supplementary Note 1 -- numbers (written by analyze_polarizabilities.py)")
    out("=" * 100)

    # ------------------------------------------------------------------ geometry and material
    gen = HERE / "data_generation" / "compute_tmatrix_data.py"
    R = float(ast.literal_eval(parse_assignment(gen, "R_CYL")))
    H = float(ast.literal_eval(parse_assignment(gen, "H_CYL")))
    V = np.pi * R**2 * H                       # nm^3
    GK = np.array(ast.literal_eval(parse_assignment(HERE / "data_generation" / "kerker_scan.py", "GK").args[0]))
    nsi = silicon_index(LAM0, GK)
    n_grid = np.array([silicon_index(l_, GK) for l_ in d["spec_lam"]])
    chk = np.abs(n_grid - (d["spec_n"][:, 0] + 1j * d["spec_n"][:, 1])).max()
    out("[geometry and material]")
    out("radius r = %.4f nm, height h = %.4f nm (diameter %.4f nm); to the precision of the paper: %.1f nm, %.0f nm"
        % (R, H, 2 * R, R, H))
    out("volume V = pi r^2 h = %.4e nm^3 = %.4f x 10^6 nm^3; geometric cross section pi r^2 = %.5f um^2"
        % (V, V * 1e-6, np.pi * R**2 * 1e-6))
    out("n_Si(1064 nm) = %.4f + %.4e i  (Green & Keevers 1995 table: n(1060) = %.3f, n(1070) = %.3f; "
        "absorption coefficient %.1f and %.1f cm^-1)" % (nsi.real, nsi.imag, GK[GK[:, 0] == 1060][0, 2],
                                                        GK[GK[:, 0] == 1070][0, 2], GK[GK[:, 0] == 1060][0, 1],
                                                        GK[GK[:, 0] == 1070][0, 1]))
    out("check: this interpolation reproduces the index stored with the spectrum at all %d wavelengths to %.1e"
        % (len(n_grid), chk))
    out("k = 2 pi / lambda0 = %.7e m^-1;  2 k^3 / 3 = %.8f per 10^6 nm^3" % (ksi, 2 * k**3 / 3 * 1e6))
    out()

    # ------------------------------------------------------------------ polarizabilities
    assert np.abs(TT.dipole_polarizabilities(T) - at).max() < 1e-15
    vol = at * 3 / (2 * k**3) * 1e-6           # 10^6 nm^3
    a_si = np.array([vol[0] * 1e-21 * 4 * np.pi * EPS0, vol[1] * 1e-21 * 4 * np.pi * EPS0,
                     vol[2] * 1e-21 * 4 * np.pi / MU0, vol[3] * 1e-21 * 4 * np.pi / MU0])
    a_si_direct = np.array([6 * np.pi * EPS0 / ksi**3 * at[0], 6 * np.pi * EPS0 / ksi**3 * at[1],
                            6 * np.pi / (MU0 * ksi**3) * at[2], 6 * np.pi / (MU0 * ksi**3) * at[3]])
    assert np.abs(a_si / a_si_direct - 1).max() < 1e-12
    passiv = np.imag(1 / at)
    out("[polarizabilities at 1064 nm, reference T-matrix]   alpha~ = -i T(l=1) = (2 k^3/3) alpha")
    out("%-8s %-26s %-8s %-9s %-24s %-10s %-26s %s" % ("comp.", "alpha~", "|alpha~|", "arg (deg)", "alpha (10^6 nm^3)",
                                                       "|alpha|/V", "alpha_ee or alpha_mm (SI)", "Im(1/alpha~)"))
    for i in range(4):
        unit = "x 1e-31 F m^2" if i < 2 else "x 1e-14 A m^2/T"
        sc = 1e31 if i < 2 else 1e14
        out("%-8s %-26s %-8.4f %-9.2f %-24s %-10.4f %-26s %.6f" % (
            NAMES[i], cfmt(at[i], 7), abs(at[i]), np.degrees(np.angle(at[i])), cfmt(vol[i], 5), abs(vol[i]) / (V * 1e-6),
            cfmt(a_si[i] * sc, 4) + " " + unit, passiv[i]))
    out("stored passivity values (si_data.json) agree to %.1e" % np.abs(passiv - np.array(js["passivity"])).max())
    out("-Im(1/alpha~) - 1: " +
        ", ".join("%.2e" % (-p - 1) for p in passiv))
    out("ratios: |a~_e_par|/|a~_e_perp| = %.3f, |a~_m_par|/|a~_m_perp| = %.3f" % (abs(at[1] / at[0]), abs(at[3] / at[2])))
    out("phase differences: arg(a~_m_par) - arg(a~_e_perp) = %.1f deg, arg(a~_m_perp) - arg(a~_e_par) = %.1f deg, "
        "arg(a~_m_perp) - arg(a~_e_perp) = %.1f deg" % (np.degrees(np.angle(at[3] / at[0])), np.degrees(np.angle(at[2] / at[1])),
                                                       np.degrees(np.angle(at[2] / at[0]))))
    out()
    out("[consistency with Table 1 of the paper]")
    for i in range(4):
        pa, pv = PAPER_TABLE1[i]
        mine_a = complex(float("%.4f" % at[i].real), float("%.4f" % at[i].imag))
        mine_v = complex(float("%.3f" % vol[i].real), float("%.3f" % vol[i].imag))
        ok = abs(mine_a - pa) < 1e-9 and abs(mine_v - pv) < 1e-9
        out("%-8s paper %s / %s ; full precision %s / %s rounds to %s / %s : %s" % (
            NAMES[i], cfmt(pa, 4), cfmt(pv, 3), cfmt(at[i], 8), cfmt(vol[i], 6), cfmt(mine_a, 4), cfmt(mine_v, 3),
            "identical" if ok else "differs in the last digit (by %.0f and %.0f units)" % (abs(mine_a - pa) * 1e4, abs(mine_v - pv) * 1e3)))
    out("largest difference between Table 1 as printed and the full-precision values: %.1e (alpha~), %.1e (10^6 nm^3)" % (
        max(abs(at[i] - PAPER_TABLE1[i][0]) for i in range(4)), max(abs(vol[i] - PAPER_TABLE1[i][1]) for i in range(4))))
    out()

    # ------------------------------------------------------------------ values used in the sail simulations
    cfg = SimulationConfig()
    sim_si = np.array([complex(getattr(cfg, "uniaxial_alpha_%s_re" % key), getattr(cfg, "uniaxial_alpha_%s_im" % key))
                       for key in ("ee_perp", "ee_parallel", "mm_perp", "mm_parallel")])
    sim_vol = np.array([sim_si[0] / (4 * np.pi * EPS0), sim_si[1] / (4 * np.pi * EPS0),
                        sim_si[2] * MU0 / (4 * np.pi), sim_si[3] * MU0 / (4 * np.pi)]) * 1e21     # 10^6 nm^3
    sim_at = sim_vol * 1e6 * 2 * k**3 / 3
    dev = np.abs(sim_vol - vol) / np.abs(vol)
    sim_pass = np.imag(1 / sim_at)
    out("[values used in the sail simulations: simulation/config.py defaults, converted back to 10^6 nm^3]")
    for i in range(4):
        r3 = complex(float("%.3g" % vol[i].real), float("%.3g" % vol[i].imag))
        same = abs(r3 - sim_vol[i]) < 1e-6
        out("%-8s simulation %s; full precision %s rounds (3 significant figures) to %s: %s; relative deviation %.3f%%; "
            "alpha~ = %s; Im(1/alpha~) = %.5f" % (NAMES[i], cfmt(sim_vol[i], 4), cfmt(vol[i], 6), cfmt(r3, 2),
                                                  "same" if same else "simulation value differs by one unit of the last digit",
                                                  100 * dev[i], cfmt(sim_at[i], 6), sim_pass[i]))
    out("relative deviation: min %.3f%%, max %.3f%%" % (100 * dev.min(), 100 * dev.max()))
    out("passivity bound Im(1/alpha~) <= -1 after rounding: violated by %s (by %s of the radiative rate)" % (
        ", ".join(NAMES[i] for i in range(4) if sim_pass[i] > -1) or "none",
        ", ".join("%.2f%%" % (100 * (sim_pass[i] + 1)) for i in range(4) if sim_pass[i] > -1) or "-"))
    out("single-dipole absorbed fraction of the extinction, 1 - |alpha~|^2 / Im(alpha~) (negative = gain): " +
        ", ".join("%s %+.2e" % (NAMES[i], (np.imag(sim_at[i]) - abs(sim_at[i])**2) / np.imag(sim_at[i])) for i in range(4)))
    out("(same quantity, full precision: " + ", ".join("%+.2e" % ((np.imag(at[i]) - abs(at[i])**2) / np.imag(at[i]))
                                                       for i in range(4)) + ")")
    out()

    # ------------------------------------------------------------------ T-matrix structure
    lab = TT.labels(L)
    order = np.array([l_ for (_, l_, _) in lab])
    out("[T-matrix, l <= 5, %d x %d]" % T.shape)
    out("largest |T| = %.5f" % np.abs(T).max())
    out("largest diagonal |T_ll| per order l = 1..5: " + ", ".join("%.4e" % np.abs(np.diag(T))[order == l_].max() for l_ in range(1, 6)))
    l1 = [TT.idx(t, 1, m, L) for t in (1, 0) for m in (-1, 0, 1)]
    blk = T[np.ix_(l1, l1)]
    out("dipole block: largest off-diagonal element %.2e (json %.2e)" % (np.abs(blk - np.diag(np.diag(blk))).max(), js["l1_offdiag_max"]))
    S = np.eye(len(T)) + 2 * T
    out("unitarity defect max|S^H S - 1|, S = 1 + 2T: %.3e with the absorbing index (json %.3e); %.2e for the lossless "
        "index n = %.4f (json, T-matrix not stored)" % (np.abs(S.conj().T @ S - np.eye(len(T))).max(), js["unitarity"],
                                                        js["unitarity_lossless"], nsi.real))
    out("origin of -Im(1/alpha~) - 1 = (1 - |S_ii|^2) / (4 |alpha~|^2): power that a dipole wave loses to absorption, "
        "1 - sum_j |S_ji|^2, and to outgoing waves of higher order, sum_{j != i} |S_ji|^2 (both as fractions of the incoming wave)")
    for nm, (tau, m) in zip(NAMES, ((1, 1), (1, 0), (0, 1), (0, 0))):
        i = TT.idx(tau, 1, m, L)
        absd = 1 - np.sum(np.abs(S[:, i]) ** 2)
        conv = np.sum(np.abs(S[:, i]) ** 2) - abs(S[i, i]) ** 2
        a_ = -1j * T[i, i]
        out("   %-7s absorbed %.3e, converted to l >= 2: %.3e; (sum)/(4|alpha~|^2) = %.3e [absorption %.2e + conversion %.2e]; "
            "-Im(1/alpha~) - 1 = %.3e" % (nm, absd, conv, (absd + conv) / (4 * abs(a_) ** 2), absd / (4 * abs(a_) ** 2),
                                         conv / (4 * abs(a_) ** 2), -np.imag(1 / a_) - 1))
    cpl = [(abs(T[i, j]), lab[i], lab[j]) for i in l1 for j in range(len(T)) if lab[j][1] >= 2]
    cpl.sort(key=lambda c: -c[0])
    out("largest couplings between the dipole block and higher orders, |T_(tau,l,m),(tau',l',m')|: " +
        "; ".join("%s<-%s %.4f" % (c[1], c[2], c[0]) for c in cpl[:6:2]))
    out()

    # ------------------------------------------------------------------ numerical convergence and validation
    Tmax = float(np.abs(T).max())
    import bor_tmatrix as B                    # importable through tmatrix_tools; NGSolve is not needed for the settings
    out("[settings of the finite-element model (data_generation/bor_tmatrix.py); lengths in nm]")
    out("circumscribed radius of the disk sqrt(r^2 + (h/2)^2) = %.2f nm" % np.hypot(R, H / 2))
    for s_ in ("fast", "accurate", "reference"):
        o = B.SETTINGS[s_]
        out("%-9s order p = %d; element size: silicon %g, vacuum %g, PML %g, edges %g; vacuum gap %g; PML thickness %g, sigma = %g; "
            "outer radius of the vacuum region %.1f" % (s_, o["p"], o["h_mat"], o["h_air"], o["h_pml"], o["h_corner"], o["gap"], o["dpml"],
                                                       o["sigma"], np.hypot(R, H / 2) + o["gap"]))
    out()
    out("[numerical convergence: axisymmetric finite elements, three settings; dT = max |T - T_reference| over all elements]")
    for s, p in (("fast", 3), ("accurate", 5), ("reference", 6)):
        da = np.abs(d["at_" + s] - at)
        out("%-9s order p = %d: dT = %.3e (relative to max|T|: %.3e); |d alpha~| = %s; run time %.1f s (one core)" % (
            s, p, js["dT_" + s], js["dT_" + s] / Tmax, ", ".join("%.2e" % v for v in da), js["time_" + s]))
    out()
    out("[validation 1: Mie theory, silicon spheres, setting 'accurate']")
    for Rs in (150, 200):
        Ts = np.load(DATA / "validation" / ("T_sphere_%d_accurate.npy" % Rs))
        mc = TT.mie_coefficients(float(Rs), nsi, LAM0, L)
        worst = 0.0
        for l_ in range(1, L + 1):
            for tau in (0, 1):
                ref = -mc[l_][0] if tau == 1 else -mc[l_][1]
                worst = max(worst, max(abs(Ts[TT.idx(tau, l_, m, L), TT.idx(tau, l_, m, L)] - ref) / abs(ref) for m in range(-l_, l_ + 1)))
        out("sphere R = %d nm: largest relative error of the diagonal elements, all l <= 5 and m: %.2e; largest "
            "off-diagonal element %.1e" % (Rs, worst, np.abs(Ts - np.diag(np.diag(Ts))).max()))
    out()
    out("[validation 2: independent three-dimensional finite-element T-matrices of the same disk]")
    for f, lbl in (("T_fem3d_accurate.npy", "fine"), ("T_fem3d_fast.npy", "coarse")):
        T3 = np.load(DATA / "validation" / f)
        out("%-22s dT = %.3e (relative %.3e); |d alpha~| = %s" % (f + " (" + lbl + ")", np.abs(T3 - T).max(), np.abs(T3 - T).max() / Tmax,
                                                                 ", ".join("%.1e" % v for v in np.abs(TT.dipole_polarizabilities(T3) - at))))
    out()
    out("[validation 3: extended-boundary-condition method (NFM-DS), dT versus expansion rank]")
    for nr in (16, 20, 24, 28):
        out("rank %2d double precision: dT = %.3e (relative %.3e)" % (nr, js["dT_ebcm%d" % nr], js["dT_ebcm%d" % nr] / Tmax))
    for f in ("ebcm_dbl_32", "ebcm_dbl_48", "ebcm_dbl_64", "ebcm_quad_24", "ebcm_quad_64"):
        e = json.load(open(DATA / "validation" / (f + ".json")))
        out("rank %2d %-6s precision: dT = %.3e (relative %.3e), unitarity defect %.2e" % (
            e["nrank"], {"dbl": "double", "quad": "quad"}[e["prec"]], e["dT"], e["dT"] / Tmax, e["unit"]))
    out()

    # ------------------------------------------------------------------ COMSOL cross-check
    out("[validation 4: COMSOL (3D, n = 3.5518 + 8.34258e-5 i, r = 165.5 nm, h = 205 nm): exact dipole moments for three plane waves]")
    out("quantity: induced moment / incident field at the disk centre, in polarizability-volume units (10^6 nm^3);")
    out("'T-matrix, all orders' = the same quantity from the reference T-matrix (b = T a for the plane wave, l = 1 part);")
    out("'dipole block' = Table 1 (response to the field at the centre only).")
    res = {}
    for line in open(DATA / "comsol" / "polarizability_retrieval_results.txt"):
        mm = re.match(r"RESULT mesh=(\d) case=(\w+) (\w+) (\S+)", line)
        if mm:
            res[(int(mm[1]), mm[2], mm[3])] = float(mm[4])
    pw = TT.PlaneWaveExpansion(k, L)
    Td = np.zeros_like(T)
    for n in l1:
        Td[n, n] = T[n, n]
    cases = [("kz_Ex", (0, 0, 1), (1, 0, 0), "k || axis, E perp. axis"), ("kx_Ez", (1, 0, 0), (0, 0, 1), "k perp. axis, E || axis"),
             ("kx_Ey", (1, 0, 0), (0, 1, 0), "k perp. axis, E perp. axis")]
    vE = 1e21 / (4 * np.pi * EPS0)             # p / E0 -> 10^6 nm^3
    vM = 1e21 * MU0 / (4 * np.pi) * C0         # m / (E0/c) -> 10^6 nm^3
    worst_full = {1: 0.0, 2: 0.0}
    worst_dip = 0.0
    worst_eff = 0.0
    worst_mesh = 0.0
    for cs, kh, eh, desc in cases:
        a = pw.coefficients(kh, eh)
        b = T @ a
        p, m = pw.dipole_moments(b)
        pd, md = pw.dipole_moments(Td @ a)
        bh = np.cross(kh, eh)
        ie, ib = int(np.argmax(np.abs(eh))), int(np.argmax(np.abs(bh)))
        sb = bh[ib]
        ncomp = {"kz_Ex": ("e_perp", "m_perp"), "kx_Ez": ("e_par", "m_perp"), "kx_Ey": ("e_perp", "m_par")}[cs]
        tfull = (p[ie] * vE, m[ib] / sb * vM)
        tdip = (pd[ie] * vE, md[ib] / sb * vM)
        out("case %s (%s): sigma_sca T-matrix %.5f um^2, COMSOL %.5f (mesh 2, %d elements), %.5f (mesh 1, %d elements)" % (
            cs, desc, pw.scattering(b) * 1e-6, res[(2, cs, "sig_sca")] * 1e12, res[(2, cs, "nelem")], res[(1, cs, "sig_sca")] * 1e12,
            res[(1, cs, "nelem")]))
        for q, comp in enumerate(ncomp):
            c = {}
            for mesh in (2, 1):
                key = ("p" if q == 0 else "m") + "xyz"[ie if q == 0 else ib]
                z = res[(mesh, cs, key + "_re")] - 1j * res[(mesh, cs, key + "_im")]      # conjugate: exp(+j omega t) -> exp(-i omega t)
                c[mesh] = z * vE if q == 0 else z / sb * vM
            dfull = {mesh: abs(c[mesh] - tfull[q]) / abs(tfull[q]) for mesh in (1, 2)}
            ddip = abs(c[1] - tdip[q]) / abs(tdip[q])
            deff = abs(tfull[q] - tdip[q]) / abs(tdip[q])
            for mesh in (1, 2):
                worst_full[mesh] = max(worst_full[mesh], dfull[mesh])
            worst_dip = max(worst_dip, ddip)
            worst_eff = max(worst_eff, deff)
            worst_mesh = max(worst_mesh, abs(c[1] - c[2]) / abs(c[1]))
            out("   %-7s COMSOL mesh 2: %s, mesh 1: %s | T-matrix, all orders: %s | dipole block: %s" % (
                comp, cfmt(c[2], 3), cfmt(c[1], 3), cfmt(tfull[q], 3), cfmt(tdip[q], 3)))
            out("           COMSOL vs T-matrix (all orders): %.2f%% (mesh 2), %.2f%% (mesh 1); COMSOL (mesh 1) vs dipole block: %.2f%%; "
                "T-matrix all orders vs dipole block: %.2f%%" % (100 * dfull[2], 100 * dfull[1], 100 * ddip, 100 * deff))
    out("summary: COMSOL vs T-matrix (all orders): at most %.2f%% (mesh 1), %.2f%% (mesh 2); COMSOL mesh 1 vs mesh 2: at most %.2f%%; "
        "COMSOL (mesh 1) vs dipole block: at most %.2f%%; plane-wave response (T-matrix, all orders) vs dipole block: at most %.2f%%"
        % (100 * worst_full[1], 100 * worst_full[2], 100 * worst_mesh, 100 * worst_dip, 100 * worst_eff))
    out()

    # ------------------------------------------------------------------ sensitivity to the refractive index (estimate)
    lam = d["spec_lam"]
    sat = d["spec_at"]
    i0, i1 = int(np.where(lam == 1060.0)[0][0]), int(np.where(lam == 1065.0)[0][0])
    dadl = (sat[i1] - sat[i0]) / (lam[i1] - lam[i0])                    # per nm, setting 'fast'
    dn = 3.5518 - nsi.real
    dlam = LAM0 * dn / nsi.real                                         # equivalent wavelength shift (resonances scale with n)
    est = np.abs(dadl) * dlam / np.abs(at)
    out("[sensitivity to the refractive index, estimate]")
    out("an index change dn = %.4f (to n = 3.5518) is equivalent, for the resonance positions, to a wavelength shift of "
        "%.2f nm; with d alpha~/d lambda from the spectrum between 1060 and 1065 nm this changes alpha~ by about %s"
        % (dn, dlam, ", ".join("%.2f%%" % (100 * e) for e in est)))
    out()

    # ------------------------------------------------------------------ spectrum
    out("[spectrum 900-1300 nm, step %.0f nm, setting 'fast', l <= 4; 1064 nm is not a grid point]" % (lam[1] - lam[0]))
    for j, nm in enumerate(NAMES):
        r_ = sat[:, j].real
        s = np.where(np.sign(r_[:-1]) * np.sign(r_[1:]) < 0)[0]
        zc = [lam[i] + (lam[i + 1] - lam[i]) * r_[i] / (r_[i] - r_[i + 1]) for i in s]
        y = sat[:, j].imag
        i = int(np.argmax(y))
        if 0 < i < len(lam) - 1:
            a_, b_, c_ = y[i - 1], y[i], y[i + 1]
            pk = lam[i] + 0.5 * (a_ - c_) / (a_ - 2 * b_ + c_) * (lam[1] - lam[0])
        else:
            pk = float("nan")
        out("%-7s zero of Re alpha~ (resonance): %s nm; maximum of Im alpha~ in the window: %.1f nm (value %.4f)%s" % (
            nm, ", ".join("%.1f" % z for z in zc) or "none in the window", pk if np.isfinite(pk) else lam[i], y[i],
            "" if np.isfinite(pk) else "  [at the window edge]"))
    for i in (i0, i1):
        tot = d["spec_sca"][i]
        dip = d["spec_part_E1"][i] + d["spec_part_M1"][i]
        quad = d["spec_part_E2"][i] + d["spec_part_M2"][i]
        hi = sum(d["spec_part_%s%d" % (t, l_)][i] for t in "EM" for l_ in (3, 4))
        out("lambda = %.0f nm, normal incidence: sigma_sca = %.4f um^2; dipoles %.3f%%, quadrupoles %.3f%%, l >= 3: %.4f%%" % (
            lam[i], tot * 1e-6, 100 * dip / tot, 100 * quad / tot, 100 * hi / tot))
    out()
    out("[1064 nm, normal incidence, reference T-matrix]")
    ext0 = d["ext"][0, 0]
    out("extinction cross section %.4f um^2 = %.2f x geometric cross section (pi r^2)" % (ext0 * 1e-6, ext0 / (np.pi * R**2)))
    a = pw.coefficients((0, 0, 1), (1, 0, 0))
    b = T @ a
    sca0 = pw.scattering(b)
    share = [np.sum(np.abs(b[order == l_]) ** 2) / np.sum(np.abs(b) ** 2) for l_ in range(1, 6)]
    out("scattering cross section %.4f um^2; absorption %.2e um^2 (%.3f%% of the extinction)" % (
        sca0 * 1e-6, (pw.extinction(a, b) - sca0) * 1e-6, 100 * (pw.extinction(a, b) - sca0) / pw.extinction(a, b)))
    out("share of the scattered power per multipole order l = 1..5: " + ", ".join("%.4f%%" % (100 * s) for s in share))
    out("share of l >= 2: %.3f%% (stored phi_scan %.3f%%, json m_phi %.3f%%)" % (100 * sum(share[1:]), 100 * d["phi_scan"][0, 0], 100 * js["m_phi"]))

    RES.mkdir(exist_ok=True)
    (RES / "note1_numbers.txt").write_text("\n".join(_lines) + "\n", encoding="utf-8", newline="\n")

    # ------------------------------------------------------------------ LaTeX tables
    rows = []
    for i in range(4):
        sc = 1e31 if i < 2 else 1e14
        rows.append(" & ".join(["$%s$" % TEX[i], "$%s$" % ctex(at[i], 6), "$%.3f$" % abs(at[i]), r"$%.1f^\circ$" % np.degrees(np.angle(at[i])),
                                "$%s$" % ctex(vol[i], 4), "$%s$" % ctex(a_si[i] * sc, 4), "$%.4f$" % passiv[i]]) + r" \\")
    tab = "\n".join([r"\begin{tabular}{l c c c c c c}", r"\toprule",
                     r" & $\at$ & $|\at|$ & $\arg\at$ & $\alpha$ ($10^{6}\,\mathrm{nm}^3$) & $\alpha_{ee}$, $\alpha_{mm}$ (SI) & "
                     r"$\operatorname{Im}(1/\at)$ \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"])
    (RES / "table_polarizabilities.tex").write_text("% written by analyze_polarizabilities.py\n" + tab + "\n", encoding="utf-8", newline="\n")
    rows = []
    for i in range(4):
        rows.append(" & ".join(["$%s$" % TEX[i], "$%s$" % ctex(sim_vol[i], 2), "$%s$" % ctex(sim_at[i], 4), "$%.2f\\%%$" % (100 * dev[i]),
                                "$%.4f$" % sim_pass[i]]) + r" \\")
    tab = "\n".join([r"\begin{tabular}{l c c c c}", r"\toprule",
                     r" & $\alpha$ ($10^{6}\,\mathrm{nm}^3$) & $\at$ & deviation & $\operatorname{Im}(1/\at)$ \\", r"\midrule"] + rows +
                    [r"\bottomrule", r"\end{tabular}"])
    (RES / "table_simulation_values.tex").write_text("% written by analyze_polarizabilities.py\n" + tab + "\n", encoding="utf-8", newline="\n")
    print("\nwritten:", RES / "note1_numbers.txt", RES / "table_polarizabilities.tex", RES / "table_simulation_values.tex")


if __name__ == "__main__":
    main()
