"""Numbers of Supplementary Note 2 (validity of the dipole description of a single thruster).

Produces: every number quoted in Supplementary Note 2 -- share of the scattered power carried by multipoles of order
          l >= 2; errors of the dipole model in the extinction cross section, the force and the recoil force over
          tilt and polarization, with several normalizations; direction of the recoil force; radiation-pattern
          errors; the induced dipole moments for a plane wave (all multipole orders vs dipole block); the comparison
          of the force routine of the sail simulations with the dipole model of the Note; the COMSOL cross-check.
Reads:    ../SupplementaryNote1/Data/si_data.npz, si_data.json   (reference T-matrix; tilt x polarization scans)
          Data/si_pattern.npz                                    (radiation patterns at normal incidence)
          Data/comsol/tilted_disk_results.txt, tilted_disk_fine_results.txt, tilted_disk_scan_results.txt
          ../../simulation/{config,constants,forces,polarizability}.py, configs/optimized_disk_config.py
          ../SupplementaryNote1/tmatrix_tools.py                 (plane-wave expansion; imported)
Writes:   Results/note2_numbers.txt
Run:      python analyze_dipole_validity.py      (from any folder; a few seconds; NumPy and SciPy only)

Conventions of the stored scans: beam along +z; thruster axis n = cos(theta) z + sin(theta) x; E = cos(chi) x + sin(chi) y
(chi = 0: E in the plane of tilt, chi = 90 deg: E perpendicular to it); forces in units of (I0/c) nm^2, cross sections in nm^2.
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOTE1 = HERE.parent / "SupplementaryNote1"
sys.path.insert(0, str(NOTE1))
sys.path.insert(0, str(REPO / "simulation"))
import tmatrix_tools as TT  # noqa: E402
import forces as FO  # noqa: E402
import polarizability as PO  # noqa: E402
from constants import C0, EPS0, MU0  # noqa: E402
from configs.optimized_disk_config import config as CONFIG  # noqa: E402

RES = HERE / "Results"
LAM0 = 1064.0
L = 5
U = 1e-6                                       # nm^2 -> um^2
_lines = []


def out(s=""):
    _lines.append(s)
    print(s)


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def measures(X, Xd, TH, CHI, vec=False):
    """Error measures of the dipole model Xd against the full wave X, arrays (tilt, polarization[, 3])."""
    dif = np.linalg.norm(Xd - X, axis=-1) if vec else np.abs(Xd - X)
    mag = np.linalg.norm(X, axis=-1) if vec else np.abs(X)
    pk = dif / mag.max(0)[None, :]             # normalized by the largest full-wave value over tilt, per polarization
    i, j = np.unravel_index(np.argmax(pk), pk.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = np.where(mag > 0, dif / mag, np.nan)     # normalized by the full-wave value at the same tilt
    ii, jj = np.unravel_index(np.nanargmax(pt), pt.shape)
    return dict(pk=pk, pk_worst=pk.max(), pk_at=(TH[i], CHI[j]), pk_mean=pk.mean(), pk_rms=np.sqrt(np.mean(pk**2)),
                pt_worst=np.nanmax(pt), pt_at=(TH[ii], CHI[jj]), pt_mean=np.nanmean(pt))


def line(name, m, pointwise=True):
    s = "%-34s peak-normalized: worst %.2f%% (theta = %.0f deg, chi = %.0f deg), mean %.2f%%, rms %.2f%%" % (
        name, 100 * m["pk_worst"], m["pk_at"][0], m["pk_at"][1], 100 * m["pk_mean"], 100 * m["pk_rms"])
    if pointwise:
        s += "; pointwise: worst %.2f%% (theta = %.0f deg, chi = %.0f deg), mean %.2f%%" % (
            100 * m["pt_worst"], m["pt_at"][0], m["pt_at"][1], 100 * m["pt_mean"])
    out(s)


def simulation_force(config, TH, CHI):
    """Force on one disk in a plane wave from the force routine of the sail simulations, in (I0/c) nm^2."""
    k = 2 * np.pi / (LAM0 * 1e-9)
    om = k * C0
    F = np.zeros((len(TH), len(CHI), 3))
    tq = np.zeros((len(TH), len(CHI), 3))
    for i, th in enumerate(np.radians(TH)):
        n = np.array([[np.sin(th), 0.0, np.cos(th)]])
        a6 = PO.uniaxial_constant_alpha6(config, n)[0]
        for j, ch in enumerate(np.radians(CHI)):
            E = np.array([np.cos(ch), np.sin(ch), 0.0], complex)          # E0 = 1 V/m
            Bf = np.cross([0, 0, 1.0], E) / C0
            p, m = a6[:3, :3] @ E, a6[3:, 3:] @ Bf
            gE = np.zeros((3, 3), complex)
            gB = np.zeros((3, 3), complex)
            gE[:, 2], gB[:, 2] = 1j * k * E, 1j * k * Bf
            F[i, j] = FO.compute_forces(p[None], m[None], om, E[None], Bf[None], gE[None], gB[None], config)[0]
            tq[i, j] = FO.dipole_torque(p[None], m[None], E[None], Bf[None], om)[0]
    return F / (0.5 * EPS0) * 1e18, tq / (0.5 * EPS0) * 1e27          # (I0/c) nm^2, (I0/c) nm^3


def main():
    d = np.load(NOTE1 / "Data" / "si_data.npz")
    pt = np.load(HERE / "Data" / "si_pattern.npz")
    T, at = d["T_reference"], d["at_reference"]
    TH, CHI = d["TH"], d["CHI"]
    jp, js_ = list(CHI).index(0.0), list(CHI).index(90.0)
    k = 2 * np.pi / LAM0
    ext, extd, F, Fd, Fr, Frd = d["ext"], d["ext_d"], d["F"], d["F_d"], d["Frec_body"], d["Frec_body_d"]

    out("Supplementary Note 2 -- numbers (written by analyze_dipole_validity.py)")
    out("=" * 100)
    out("tilt theta = %.0f ... %.0f deg in steps of %.0f deg (%d values); polarization angle chi = %s deg" % (
        TH[0], TH[-1], TH[1] - TH[0], len(TH), ", ".join("%.0f" % c for c in CHI)))
    out()

    # ------------------------------------------------------------------ independent recomputation from the T-matrix
    pw = TT.PlaneWaveExpansion(k, L)
    order = np.array([l_ for (_, l_, _) in TT.labels(L)])
    ext_chk = np.zeros_like(ext)
    phi_chk = np.zeros_like(ext)
    sca = np.zeros_like(ext)
    hi = np.zeros_like(ext)
    dp = np.zeros_like(ext)
    dm = np.zeros_like(ext)
    C3 = 3 / (2 * k**3)
    for i, th in enumerate(np.radians(TH)):
        R = Ry(th)
        kb = R.T @ np.array([0, 0, 1.0])
        for j, ch in enumerate(np.radians(CHI)):
            eb = R.T @ np.array([np.cos(ch), np.sin(ch), 0.0])
            a = pw.coefficients(kb, eb)
            b = T @ a
            ext_chk[i, j] = pw.extinction(a, b)
            sca[i, j] = pw.scattering(b)
            hi[i, j] = np.sum(np.abs(b[order >= 2]) ** 2) / np.sum(np.abs(b) ** 2) * sca[i, j]
            phi_chk[i, j] = hi[i, j] / sca[i, j]
            p, m = pw.dipole_moments(b)                                  # SI, for E0 = 1 V/m
            pv = p / (4 * np.pi * EPS0) * 1e27                           # nm^3
            mv = m * MU0 * C0 / (4 * np.pi) * 1e27
            bb = np.cross(kb, eb)
            pd = C3 * np.array([at[0], at[0], at[1]]) * eb
            md = C3 * np.array([at[2], at[2], at[3]]) * bb
            dp[i, j] = np.linalg.norm(pv - pd) / np.linalg.norm(pd)
            dm[i, j] = np.linalg.norm(mv - md) / np.linalg.norm(md)
    out("[checks of the stored scans against an independent plane-wave expansion (tmatrix_tools.py)]")
    out("extinction cross section: largest relative difference %.1e; multipole share: largest difference %.1e" % (
        np.abs(ext_chk / ext - 1).max(), np.abs(phi_chk - d["phi_scan"]).max()))
    out("stored peak-normalized error arrays reproduced to %.1e" % max(
        np.abs(measures(X, Xd, TH, CHI, v)["pk"] - d["err_" + nm]).max() for nm, X, Xd, v in (
            ("extinction", ext, extd, False), ("force_along_beam", F[..., 2], Fd[..., 2], False),
            ("force_across_beam", F[..., 0], Fd[..., 0], False), ("total_force", F, Fd, True), ("recoil_force", Fr, Frd, True))))
    out()

    # ------------------------------------------------------------------ multipole content
    phi = d["phi_scan"]
    i, j = np.unravel_index(np.argmax(phi), phi.shape)
    i2, j2 = np.unravel_index(np.argmin(phi), phi.shape)
    out("[share of the scattered power carried by multipoles of order l >= 2]")
    out("normal incidence: %.3f%%" % (100 * phi[0, 0]))
    out("over all tilts and polarizations: %.3f%% (theta = %.0f deg, chi = %.0f deg) to %.3f%% (theta = %.0f deg, chi = %.0f deg)" % (
        100 * phi[i2, j2], TH[i2], CHI[j2], 100 * phi[i, j], TH[i], CHI[j]))
    for jj, nm in ((jp, "chi = 0"), (js_, "chi = 90 deg")):
        out("%-13s: %.3f%% to %.3f%% (largest at theta = %.0f deg)" % (nm, 100 * phi[:, jj].min(), 100 * phi[:, jj].max(), TH[np.argmax(phi[:, jj])]))
    un = (hi[:, jp] + hi[:, js_]) / (sca[:, jp] + sca[:, js_])
    out("unpolarized (sum of chi = 0 and 90 deg): %.3f%% to %.3f%% (largest at theta = %.0f deg)" % (100 * un.min(), 100 * un.max(), TH[np.argmax(un)]))
    out()

    # ------------------------------------------------------------------ normal incidence
    out("[normal incidence, theta = 0]")
    out("extinction cross section: full wave %.4f um^2, dipole model %.4f um^2 (%+.2f%%)" % (ext[0, 0] * U, extd[0, 0] * U, 100 * (extd[0, 0] / ext[0, 0] - 1)))
    out("force along the beam F_z c/I0: full wave %.4f um^2, dipole model %.4f um^2 (%+.2f%%)" % (F[0, 0, 2] * U, Fd[0, 0, 2] * U, 100 * (Fd[0, 0, 2] / F[0, 0, 2] - 1)))
    out("recoil force along the beam c/I0: full wave %.4f um^2, dipole model %.4f um^2 (%+.2f%%); F_z / sigma_ext = %.4f (full), %.4f (dipole)" % (
        Fr[0, 0, 2] * U, Frd[0, 0, 2] * U, 100 * (Frd[0, 0, 2] / Fr[0, 0, 2] - 1), F[0, 0, 2] / ext[0, 0], Fd[0, 0, 2] / extd[0, 0]))
    out("ranges over tilt and polarization (full wave): sigma_ext %.4f-%.4f um^2; |F| c/I0 %.4f-%.4f um^2; |F_rec| c/I0 %.4f-%.4f um^2; "
        "largest |F_x| c/I0 %.4f um^2 (theta = %.0f deg, chi = %.0f deg)" % (
            ext.min() * U, ext.max() * U, np.linalg.norm(F, axis=-1).min() * U, np.linalg.norm(F, axis=-1).max() * U,
            np.linalg.norm(Fr, axis=-1).min() * U, np.linalg.norm(Fr, axis=-1).max() * U, np.abs(F[..., 0]).max() * U,
            TH[np.unravel_index(np.argmax(np.abs(F[..., 0])), F[..., 0].shape)[0]],
            CHI[np.unravel_index(np.argmax(np.abs(F[..., 0])), F[..., 0].shape)[1]]))
    for jj, nm in ((jp, "chi = 0"), (js_, "chi = 90 deg")):
        ix = np.argmax(np.abs(F[:, jj, 0]))
        out("%-13s: largest |F_x| c/I0 = %.4f um^2 at theta = %.0f deg (F_x/F_z = %+.4f; sign of F_x: %s)" % (
            nm, abs(F[ix, jj, 0]) * U, TH[ix], F[ix, jj, 0] / F[ix, jj, 2], "+" if F[ix, jj, 0] > 0 else "-"))
    out()

    # ------------------------------------------------------------------ errors of the dipole model
    out("[errors of the dipole model, all %d tilts x %d polarizations]" % (len(TH), len(CHI)))
    out("peak-normalized: |X_dipole - X_full| / max over tilt of |X_full| (per polarization); pointwise: |X_dipole - X_full| / |X_full| at the same tilt")
    sets = (("extinction cross section", ext, extd, False, True), ("force along the beam F_z", F[..., 2], Fd[..., 2], False, True),
            ("force across the beam F_x", F[..., 0], Fd[..., 0], False, False), ("force vector", F, Fd, True, True),
            ("recoil force vector", Fr, Frd, True, True))
    for nm, X, Xd, vec, pwise in sets:
        line(nm, measures(X, Xd, TH, CHI, vec), pwise)
    e = np.abs(Fd[..., 0] - F[..., 0])
    out("force across the beam F_x, other normalizations: |dF_x| / |F| at the same tilt: worst %.2f%%, mean %.2f%%; "
        "|dF_x| / F_z(theta = 0): worst %.2f%%" % (100 * (e / np.linalg.norm(F, axis=-1)).max(), 100 * (e / np.linalg.norm(F, axis=-1)).mean(),
                                                 100 * (e / F[0, 0, 2]).max()))
    sel = np.abs(F[..., 0]) > 0.5 * np.abs(F[..., 0]).max(0)[None, :]
    out("force across the beam F_x, pointwise, where |F_x| exceeds half its peak: worst %.2f%%, mean %.2f%%" % (
        100 * (e[sel] / np.abs(F[..., 0][sel])).max(), 100 * (e[sel] / np.abs(F[..., 0][sel])).mean()))
    for tmax in (45.0, 60.0, 75.0):
        q = TH <= tmax
        er = np.linalg.norm(Frd[q] - Fr[q], axis=-1) / np.linalg.norm(Fr[q], axis=-1)
        out("recoil force vector, pointwise, theta <= %.0f deg: worst %.2f%%, mean %.2f%%" % (tmax, 100 * er.max(), 100 * er.mean()))
    rat = Fd[..., 0][sel] / F[..., 0][sel]
    out("ratio F_x(dipole) / F_x(full wave) where |F_x| exceeds half its peak: %.3f to %.3f (mean %.3f); at the tilt of largest |F_x|: "
        "%.3f (chi = 0), %.3f (chi = 90 deg)" % (rat.min(), rat.max(), rat.mean(),
                                                Fd[np.argmax(np.abs(F[:, jp, 0])), jp, 0] / F[np.argmax(np.abs(F[:, jp, 0])), jp, 0],
                                                Fd[np.argmax(np.abs(F[:, js_, 0])), js_, 0] / F[np.argmax(np.abs(F[:, js_, 0])), js_, 0]))
    out("the two principal polarizations only (chi = 0 and 90 deg):")
    for nm, X, Xd, vec, pwise in sets:
        line("   " + nm, measures(X[:, [jp, js_]], Xd[:, [jp, js_]], TH, CHI[[jp, js_]], vec), pwise)
    out("unpolarized light (mean of chi = 0 and 90 deg):")
    for nm, X, Xd, vec, pwise in sets:
        Xu, Xdu = X[:, [jp, js_]].mean(1, keepdims=True), Xd[:, [jp, js_]].mean(1, keepdims=True)
        line("   " + nm, measures(Xu, Xdu, TH, np.array([0.0]), vec), pwise)
    out("sign of the error: dipole model minus full wave, extinction: %+.2f%% to %+.2f%% of the full-wave value; |F|: %+.2f%% to %+.2f%%" % (
        100 * (extd / ext - 1).min(), 100 * (extd / ext - 1).max(), 100 * (np.linalg.norm(Fd, axis=-1) / np.linalg.norm(F, axis=-1) - 1).min(),
        100 * (np.linalg.norm(Fd, axis=-1) / np.linalg.norm(F, axis=-1) - 1).max()))
    out()

    # ------------------------------------------------------------------ recoil force: direction
    out("[recoil force in the frame of the thruster (axis = z)]")
    par, parD = -Fr[..., 2], -Frd[..., 2]
    perp, perpD = np.linalg.norm(Fr[..., :2], axis=-1), np.linalg.norm(Frd[..., :2], axis=-1)
    ang = np.degrees(np.arctan2(perp, par))
    angD = np.degrees(np.arctan2(perpD, parD))
    out("component along -n: full wave %.4f to %.4f um^2, dipole model %.4f to %.4f um^2 (c/I0)" % (par.min() * U, par.max() * U, parD.min() * U, parD.max() * U))
    out("component perpendicular to n, relative to F_z(theta = 0): full wave at most %.2f%% (theta = %.0f deg, chi = %.0f deg), "
        "dipole model at most %.2f%%; rms over tilt and polarization: %.2f%% (full), %.2f%% (dipole)" % (
            100 * d["side"].max(), TH[np.unravel_index(np.argmax(d["side"]), d["side"].shape)[0]],
            CHI[np.unravel_index(np.argmax(d["side"]), d["side"].shape)[1]], 100 * d["side_d"].max(),
            100 * np.sqrt(np.mean(d["side"] ** 2)), 100 * np.sqrt(np.mean(d["side_d"] ** 2))))
    cosang = np.sum(Fr * Frd, -1) / (np.linalg.norm(Fr, axis=-1) * np.linalg.norm(Frd, axis=-1))
    dev = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    rmag = np.linalg.norm(Frd, axis=-1) / np.linalg.norm(Fr, axis=-1)
    fmag = np.linalg.norm(Fr, axis=-1) / np.linalg.norm(Fr, axis=-1).max()
    for tmax in (30.0, 45.0, 60.0, 75.0, 90.0):
        q = TH <= tmax
        out("theta <= %2.0f deg: |F_rec| >= %.1f%% of its largest value; angle between the recoil force and -n at most %.2f deg (full wave), "
            "%.2f deg (dipole model); angle between the full-wave and dipole-model recoil forces at most %.2f deg; |F_rec| dipole/full %.3f to %.3f" % (
                tmax, 100 * fmag[q].min(), ang[q].max(), angD[q].max(), dev[q].max(), rmag[q].min(), rmag[q].max()))
    out()

    # ------------------------------------------------------------------ radiation pattern
    out("[radiation pattern d sigma_sca / d Omega at normal incidence, E along x; polar angle in steps of %.0f deg]" % (pt["th"][1] - pt["th"][0]))
    for key, nm in (("E", "plane containing E (xz)"), ("H", "plane containing B (yz)")):
        f, g = pt[key + "_full"], pt[key + "_dip"]
        i0, i180 = 0, int(np.argmin(np.abs(pt["th"] - 180)))
        out("%-24s: largest |difference| / largest full-wave value %.2f%% (at %.0f deg), rms %.2f%%; forward %.4f (full) / %.4f (dipole) um^2/sr; "
            "backward %.5f / %.5f um^2/sr; backward/forward %.4f / %.4f" % (
                nm, 100 * np.abs(g - f).max() / f.max(), pt["th"][np.argmax(np.abs(g - f))], 100 * np.sqrt(np.mean((g - f) ** 2)) / f.max(),
                f[i0] * U, g[i0] * U, f[i180] * U, g[i180] * U, f[i180] / f[i0], g[i180] / g[i0]))
    out()

    # ------------------------------------------------------------------ induced dipole moments: all orders vs dipole block
    out("[induced dipole moments for a plane wave: full T-matrix (b = T a, l = 1 part) vs dipole block alone (alpha E, alpha B at the center)]")
    i, j = np.unravel_index(np.argmax(dp), dp.shape)
    i2, j2 = np.unravel_index(np.argmax(dm), dm.shape)
    out("|p_full - p_dipole| / |p_dipole|: %.2f%% to %.2f%% (largest at theta = %.0f deg, chi = %.0f deg), mean %.2f%%" % (
        100 * dp.min(), 100 * dp.max(), TH[i], CHI[j], 100 * dp.mean()))
    out("|m_full - m_dipole| / |m_dipole|: %.2f%% to %.2f%% (largest at theta = %.0f deg, chi = %.0f deg), mean %.2f%%" % (
        100 * dm.min(), 100 * dm.max(), TH[i2], CHI[j2], 100 * dm.mean()))
    out("at normal incidence: %.2f%% (p), %.2f%% (m)" % (100 * dp[0, 0], 100 * dm[0, 0]))
    out()

    # ------------------------------------------------------------------ the force routine of the sail simulations
    out("[force routine of the sail simulations (simulation/forces.py with configs/optimized_disk_config.py) for one disk in a plane wave]")
    kk = 2 * np.pi / (LAM0 * 1e-9)
    full = dict(zip(("ee_perp", "ee_parallel", "mm_perp", "mm_parallel"),
                    (6 * np.pi * EPS0 / kk**3 * at[0], 6 * np.pi * EPS0 / kk**3 * at[1], 6 * np.pi / (MU0 * kk**3) * at[2], 6 * np.pi / (MU0 * kk**3) * at[3])))
    upd = {}
    for key, v in full.items():
        upd["uniaxial_alpha_%s_re" % key], upd["uniaxial_alpha_%s_im" % key] = float(v.real), float(v.imag)
    out("configuration: polarizability_model = %s, recoil_gamma = %g, wavelength = %.0f nm" % (
        CONFIG.polarizability_model, CONFIG.recoil_gamma, CONFIG.wavelength * 1e9))
    Fs_full, tq_full = simulation_force(CONFIG.with_updates(**upd), TH, CHI)
    Fs_cfg, tq_cfg = simulation_force(CONFIG, TH, CHI)
    out("with the full-precision polarizabilities: largest |F_simulation - F_dipole model| / |F_dipole model| = %.1e" % (
        np.linalg.norm(Fs_full - Fd, axis=-1) / np.linalg.norm(Fd, axis=-1)).max())
    out("with the polarizabilities of the configuration (three significant figures): largest difference from the full-precision dipole model %.2f%%, mean %.2f%%" % (
        100 * (np.linalg.norm(Fs_cfg - Fd, axis=-1) / np.linalg.norm(Fd, axis=-1)).max(),
        100 * (np.linalg.norm(Fs_cfg - Fd, axis=-1) / np.linalg.norm(Fd, axis=-1)).mean()))
    line("   force vector, simulation values vs full wave", measures(F, Fs_cfg, TH, CHI, True))
    tmag = np.linalg.norm(tq_cfg, axis=-1)
    i, j = np.unravel_index(np.argmax(tmag), tmag.shape)
    out("dipole-model torque on one disk (simulation/forces.dipole_torque; no full-wave counterpart was computed): largest |torque| c/I0 = %.4e um^3 "
        "(theta = %.0f deg, chi = %.0f deg), i.e. |torque| / (F_z(0) lambda0) = %.3f, a lever arm |torque| / F_z(0) of %.0f nm" % (
            tmag.max() * 1e-9, TH[i], CHI[j], tmag.max() / (F[0, 0, 2] * LAM0), tmag.max() / F[0, 0, 2]))
    for jj, nm in ((jp, "chi = 0"), (js_, "chi = 90 deg")):
        iy = np.argmax(np.abs(tq_cfg[:, jj, 1]))
        out("   %-13s: largest |torque_y| / (F_z(0) lambda0) = %.3f at theta = %.0f deg (lever arm %.0f nm); other components at most %.1e of it" % (
            nm, abs(tq_cfg[iy, jj, 1]) / (F[0, 0, 2] * LAM0), TH[iy], abs(tq_cfg[iy, jj, 1]) / F[0, 0, 2],
            np.abs(tq_cfg[:, jj][:, [0, 2]]).max() / abs(tq_cfg[iy, jj, 1])))
    out()

    # ------------------------------------------------------------------ COMSOL cross-check of the force
    out("[COMSOL cross-check (3D, n = 3.5518 + 8.34258e-5 i, r = 165.5 nm, h = 205 nm, Maxwell stress tensor on a sphere of radius 500 nm)]")
    out("forces as F c/I0 in um^2 with I0 = E0^2/(2 Z0); T-matrix (full wave) and dipole model from the stored scans")
    for fname, lbl in (("tilted_disk_results.txt", "mesh 2"), ("tilted_disk_fine_results.txt", "mesh 1"),
                       ("tilted_disk_scan_results.txt", "mesh 1, other tilts")):
        res = {}
        for ln in open(HERE / "Data" / "comsol" / fname):
            mm = re.match(r"RESULT theta=(-?\d+) pol=(\d+) (\w+) (\S+)", ln)
            if mm:
                res[(int(mm[1]), int(mm[2]), mm[3])] = float(mm[4])
        worst_fw = worst_dip = 0.0
        for (th, pol) in sorted({(kq[0], kq[1]) for kq in res}):
            Fc = np.array([res[(th, pol, c)] for c in ("Fx", "Fy", "Fz")]) / (0.5 * EPS0) * 1e12        # um^2
            it, jc = list(TH).index(abs(float(th))), list(CHI).index(float(pol))
            sgn = np.array([np.sign(th) if th else 1.0, 1.0, 1.0])       # theta -> -theta mirrors x
            Ff, Fdm = F[it, jc] * U * sgn, Fd[it, jc] * U * sgn
            sx = (res[(th, pol, "sig_sca")] + res[(th, pol, "sig_abs")]) * 1e12
            efw, edip = np.linalg.norm(Fc - Ff) / np.linalg.norm(Ff), np.linalg.norm(Fc - Fdm) / np.linalg.norm(Fc)
            worst_fw, worst_dip = max(worst_fw, efw), max(worst_dip, edip)
            out("%s (%d elements) theta = %+d deg, chi = %d deg: COMSOL F = (%+.4f, %+.4f, %+.4f), T-matrix (%+.4f, %+.4f, %+.4f), dipole model "
                "(%+.4f, %+.4f, %+.4f); |dF|/|F|: COMSOL vs T-matrix %.2f%%, dipole model vs COMSOL %.2f%%; F_x/F_z: %+.4f / %+.4f / %+.4f; "
                "sigma_ext %.4f (COMSOL, sca + abs) / %.4f / %.4f um^2" % (
                    lbl, res[(th, pol, "nelem")], th, pol, *Fc, *Ff, *Fdm, 100 * efw, 100 * edip, Fc[0] / Fc[2], Ff[0] / Ff[2], Fdm[0] / Fdm[2],
                    sx, ext[it, jc] * U, extd[it, jc] * U))
        out("%s summary: COMSOL vs T-matrix at most %.2f%%; dipole model vs COMSOL at most %.2f%%" % (lbl, 100 * worst_fw, 100 * worst_dip))

    RES.mkdir(exist_ok=True)
    (RES / "note2_numbers.txt").write_text("\n".join(_lines) + "\n", encoding="utf-8", newline="\n")
    print("\nwritten:", RES / "note2_numbers.txt")


if __name__ == "__main__":
    main()
