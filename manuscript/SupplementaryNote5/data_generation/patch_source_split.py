"""Where the light on each thruster of the patch of Fig. 4c (centre x = -R/2, y = 0, radius 10 um) comes
from: the rescattered field at every patch thruster, split by groups of source thrusters. Step 1 of the
data pipeline of Supplementary Note 5 (README.md of this folder's parent); run once per incident
polarization (run_source_split.sh), on the per-thruster files of the whole-sail tilt scan of Fig. 4
(../../Fig4/data_generation/run_tilt_scan.py: every thruster's solved p, m per (d, beta), lab frame).
Nothing is re-solved.

The rescattered field at patch thruster i is

    E_i = sum_j [ (1/eps0) G_EE(r_i - r_j) p_j  -  mu0 c G_cross(r_i - r_j) m_j ],   j != i

(the Green's functions of simulation/cda_solver.py and the prefactors of its _assemble_g6), summed over
groups of sources j. The groups used by Supplementary Note 5 are "far40" (sources whose in-plane distance
from patch thruster i exceeds 40 um) and "ALL"; the others stored are
  by half of the sail:          "L" x_j < 0,      "C" x_j = 0,      "R" x_j > 0
  by side of each patch thruster: "lft" x_j < x_i,  "col" x_j = x_i,  "rgt" x_j > x_i
  the same within the strip |y_j| < 15 um, other distance cutoffs "far<rho>" [um] and "far<n>d" [lattice
  constants]
(each thruster's own term excluded, as in the coupled-dipole system).

Everything is done in the sail frame (G is rotation-covariant): G built once per lattice constant from
the body-frame positions, the lab dipoles rotated into the sail frame per tilt, and E . e read with e
(the polarization, lab) rotated into the sail frame. Each part is given as r_g = (E_g . e) / (E_inc . e).
CHECK: 1 + sum_g r_g must equal f_E = (E_tot . e)/(E_inc . e) as Fig. 4c gets it, from p = alpha_ee E_tot
(reduce_scan.local_fields) -- a different route; its largest deviation is stored as check_A.

Per lattice constant, per tilt, over the patch thrusters: the mean of r_g (complex) and of |r_g|; the
mean projection share Re(r_g conj(r)) / |r|^2 (r = sum_g r_g; the shares add up to 1); the field without
that group, mean |1 + r - r_g|; with that group alone, mean |1 + r_g|; all, mean |1 + r|. For the far
groups the INTENSITY SHARE ishare_g = mean over the patch thrusters of |r_g|^2 / (|r_g|^2 + |r - r_g|^2)
(the beam not counted). Per thruster, at beta = 0 only: r_g for every group and the positions.

Also the ENERGY FRACTION of each group over the whole field vectors, f(g) = Re(E_g . conj E) / |E|^2
with E = E_tot (the beam is one more source), additive (f(L) + f(C) + f(R) + f(beam) = 1, checked) and
never clipped: fen_g over the patch's energy, fenm_g the mean of the per-thruster values, fens_g with the
rescattered field as the total. CHECK: E_tot = beam + Green's sum against alpha_ee^-1 p, whole vectors.

Reads   $FIG4R50_DIR/d<d>.npz    the per-thruster files of one polarization: <scan dir>/fa0 or <scan dir>/fa90
Writes  <out_dir>/source_split_<NAME>.npz (all groups; about 650 MB) and <out_dir>/source_split_<NAME>_small.npz
Run     FIG4R50_DIR=<scan dir>/fa0 python3 patch_source_split.py --patch l50r10 -0.5 10 <out_dir>
        (--patch NAME XC_OVER_R RADIUS_UM; --test: one lattice constant only; 16 processes x 4 threads)
Needs   numpy, scipy; the solver modules (../../../simulation, or the folder named by LIGHTSAIL_SIM_DIR)
        and reduce_scan.py (../../Fig4/data_generation, or the folder named by FIG4_DATA_GENERATION_DIR)
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("LIGHTSAIL_SIM_DIR", os.path.join(HERE, "..", "..", "..", "simulation")))
sys.path.insert(0, os.environ.get("FIG4_DATA_GENERATION_DIR", os.path.join(HERE, "..", "..", "Fig4", "data_generation")))
from multiprocessing import Pool  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from cda_solver import compute_green_functions  # noqa: E402
from constants import C0, EPS0, MU0  # noqa: E402
from fields import gaussian_beam_fields  # noqa: E402
from reduce_scan import D, cfg_from, local_fields  # noqa: E402
from polarizability import get_dynamic_alpha_blocks  # noqa: E402

PATCH = (-0.5, 0.0, 10.0)             # x/R, y/R, radius [um]: the patch of Fig. 4c, "l50r10"
PATCH_NAME = ""                       # "" = written to source_split.npz
# another patch: --patch NAME XC_OVER_R RADIUS_UM (set before the pool forks; workers inherit it),
# written to source_split_<NAME>.npz plus a small source_split_<NAME>_small.npz of the share maps
if "--patch" in sys.argv:
    _i = sys.argv.index("--patch")
    PATCH_NAME = sys.argv[_i + 1]
    PATCH = (float(sys.argv[_i + 2]), 0.0, float(sys.argv[_i + 3]))
    del sys.argv[_i:_i + 4]
STRIP_UM = 15.0                       # the strip of sources |y| < this (strictly; ties excluded)
FAR_N_SPACINGS = (5, 10, 15, 20, 25)  # the "far<n>d" groups: sources farther than n lattice spacings
GROUPS = ("L", "C", "R", "lft", "col", "rgt",
          # sources in the strip |y_j| < STRIP_UM only: relative to each patch disk ...
          "lft15", "col15", "rgt15",
          # ... and relative to the patch as a whole: left of its left edge, between its edges
          # (the patch's own x-range, the patch itself included), right of its right edge
          "pL15", "pM15", "pR15",
          "S15", "out15",                # the whole strip, and every source outside it
          "ALL") + tuple(f"far{rho:g}" for rho in (2.5, 5, 7.5, 10, 15, 20, 30, 40, 60, 80)) \
    + tuple(f"far{n:g}d" for n in FAR_N_SPACINGS)
# "far<rho>": sources farther than rho [um] from the patch disk (in-plane distance); "far<n>d": farther
# than n lattice spacings (the cutoff scales with d); "ALL": every source
NPAD = 160                            # per-disk arrays padded to this many disks


def split_one(path):
    t0 = time.time()
    z = np.load(path)
    cfg = cfg_from(z)
    pos = z["pos_body"]
    N = len(pos)
    x, y = pos[:, 0], pos[:, 1]
    # EXACTLY reduce_scan's selection (in um, centre from cfg.sail_radius): some lattice constants have
    # a thruster at exactly 10 um, and the same test in metres would decide that tie differently
    R_um = cfg.sail_radius * 1e6
    sel = np.flatnonzero(np.hypot(x * 1e6 - PATCH[0] * R_um, y * 1e6 - PATCH[1] * R_um) <= PATCH[2])
    npch = len(sel)
    # E at the patch disks from every disk: (npch, N, 3, 6) -> rows (i, component), cols (j, 6)
    G, Gc = compute_green_functions(pos, cfg.omega, cfg.cda_field_regime, pos_obs=pos[sel])
    G[np.arange(npch), sel] = 0.0                          # no self term (CDA Section 6.4)
    Gc[np.arange(npch), sel] = 0.0
    A = np.concatenate([(1.0 / EPS0) * G, (-MU0 * C0) * Gc], axis=3)
    del G, Gc
    A = A.transpose(0, 2, 1, 3).reshape(npch * 3, N * 6)
    eps = 1e-3 * cfg.particle_spacing
    rel = x[None, :] - x[sel][:, None]                     # (npch, N): x_j - x_i
    masks = {"L": np.broadcast_to(x < -eps, rel.shape), "C": np.broadcast_to(np.abs(x) <= eps, rel.shape),
             "R": np.broadcast_to(x > eps, rel.shape),
             "lft": rel < -eps, "col": np.abs(rel) <= eps, "rgt": rel > eps}
    tol_um = 1e-6                                          # 1 pm: a source exactly on an edge is
    x_um, y_um = x * 1e6, y * 1e6                          # never counted on the open side
    strip = np.broadcast_to(np.abs(y_um) < STRIP_UM - tol_um, rel.shape)
    x_lo, x_hi = PATCH[0] * R_um - PATCH[2], PATCH[0] * R_um + PATCH[2]   # the patch's x-range
    masks.update({"lft15": masks["lft"] & strip, "col15": masks["col"] & strip, "rgt15": masks["rgt"] & strip,
                  "pL15": strip & (x_um < x_lo - tol_um)[None, :],
                  "pM15": strip & ((x_um >= x_lo - tol_um) & (x_um <= x_hi + tol_um))[None, :],
                  "pR15": strip & (x_um > x_hi + tol_um)[None, :],
                  "S15": strip, "out15": ~strip, "ALL": np.ones(rel.shape, bool)})
    dist = np.hypot(x_um[None, :] - x_um[sel][:, None], y_um[None, :] - y_um[sel][:, None])   # (npch, N)
    d_um = cfg.particle_spacing * 1e6
    for g in GROUPS:
        if g.startswith("far") and g.endswith("d"):
            masks[g] = dist > float(g[3:-1]) * d_um + tol_um
        elif g.startswith("far"):
            masks[g] = dist > float(g[3:]) + tol_um
    # sources in each group (self excluded), averaged over the patch disks
    self_mask = np.zeros(rel.shape, bool)
    self_mask[np.arange(npch), sel] = True
    n_src = {g: float((masks[g] & ~self_mask).sum(1).mean()) for g in GROUPS}
    Q = z["q"]
    T = len(Q)
    Rm = Rotation.from_quat(Q).as_matrix()                 # (T, 3, 3), scalar-last like the project
    P = np.asarray(z["p"], np.complex128)
    M = np.asarray(z["m"], np.complex128)
    Db = np.concatenate([np.einsum("tji,tnj->tni", Rm, P), np.einsum("tji,tnj->tni", Rm, M)],
                        axis=2).reshape(T, N * 6)          # sail-frame dipoles, (T, 6N)
    del P, M
    a = float(cfg.field_angle)
    e = np.array([np.cos(a), np.sin(a), 0.0])
    e_body = np.einsum("tji,j->ti", Rm, e)                 # R^T e, (T, 3)
    einc = np.empty((T, npch), complex)
    Einc_b = np.empty((T, npch, 3), complex)               # the beam's whole field, sail frame
    for t in range(T):
        r_lab = pos[sel] @ Rm[t].T + np.asarray(cfg.initial_position, float)
        E_lab = gaussian_beam_fields(r_lab, 0.0, cfg)[0]
        einc[t] = E_lab @ e
        Einc_b[t] = E_lab @ Rm[t]                          # R^T E
    r = {}
    Ev = {}                                                # each group's whole field vector, sail frame
    for g in GROUPS:
        mk = np.repeat(np.repeat(masks[g], 3, axis=0), 6, axis=1)
        Eb = (Db @ (A * mk).T).reshape(T, npch, 3)
        Ev[g] = Eb
        r[g] = np.einsum("tkc,tc->tk", Eb, e_body) / einc
    rA = r["L"] + r["C"] + r["R"]
    # ENERGY FRACTION f(B) = Re(E_B . conj E) / |E|^2 over the whole vectors ("." not conjugating), the
    # sources A being the beam and every disk, so E = E_tot; additive over any partition of A, NOT
    # clipped (it can be < 0 or > 1). Undefined where |E| = 0, so the smallest |E|^2 / |E_inc|^2 on the
    # patch is recorded too. G is rotation-covariant and the dot products are rotation-invariant, so
    # the sail frame gives the lab-frame values.
    Escat = Ev["L"] + Ev["C"] + Ev["R"]
    Etot = Einc_b + Escat
    U = np.sum(np.abs(Etot) ** 2, axis=2)                  # (T, npch)
    Us = np.sum(np.abs(Escat) ** 2, axis=2)
    proj = lambda Eg, Er: np.real(np.sum(Eg * np.conj(Er), axis=2))   # noqa: E731
    # CHECK, whole vectors: E_tot = beam + Green's sum must equal alpha_ee^-1 p (the figure's route)
    f_b = z["f_hat"][sel]
    bl = get_dynamic_alpha_blocks(cfg, f_b, f_b, f_b, cfg.omega, cfg.omega / C0)
    E_alpha = np.einsum("kij,tkj->tki", np.linalg.inv(bl["alpha_ee"]), Db.reshape(T, N, 6)[:, sel, :3])
    rB = r["lft"] + r["col"] + r["rgt"]
    fE = local_fields(z, cfg, sel, range(T))[0]            # the figure's route: p = alpha E_tot
    r15 = r["lft15"] + r["col15"] + r["rgt15"]
    out = {"d": cfg.particle_spacing * 1e6, "n_patch": npch, "N": N,
           "check_A": float(np.abs(1 + rA - fE).max() / np.abs(fE).max()),
           "check_AB": float(np.abs(rA - rB).max() / np.abs(rA).max()),
           # the strip's splits must add up to the strip, and strip + outside to everything
           "check_strip": float(max(np.abs(r15 - r["S15"]).max(),
                                    np.abs(r["pL15"] + r["pM15"] + r["pR15"] - r["S15"]).max(),
                                    np.abs(r["S15"] + r["out15"] - rA).max()) / np.abs(rA).max()),
           "f_all": np.abs(1 + rA).mean(1)}
    for g in GROUPS:
        out[f"nsrc_{g}"] = n_src[g]
    den = np.abs(rA) ** 2
    for g in GROUPS:
        out[f"mr_{g}"] = r[g].mean(1)
        out[f"ma_{g}"] = np.abs(r[g]).mean(1)
        out[f"share_{g}"] = (np.real(r[g] * np.conj(rA)) / den).mean(1)
        out[f"fwo_{g}"] = np.abs(1 + rA - r[g]).mean(1)
        out[f"fonly_{g}"] = np.abs(1 + r[g]).mean(1)
        out[f"marest_{g}"] = np.abs(rA - r[g]).mean(1)     # the rescattered field WITHOUT group g
    j0 = int(np.argmin(np.abs(z["tilts_deg"])))
    for g in GROUPS:
        v = np.full(NPAD, np.nan + 0j)
        v[:npch] = r[g][j0]
        out[f"disk0_{g}"] = v
    xy = np.full((NPAD, 2), np.nan)
    xy[:npch] = pos[sel, :2] * 1e6
    out["disk0_xy"] = xy
    # intensity share of the light from the right, per patch disk, averaged over the patch: by the
    # side of each disk (the same column left out of both) and by half of the sail (x = 0 left out)
    out["ishare_rgt"] = (np.abs(r["rgt"]) ** 2 / (np.abs(r["rgt"]) ** 2 + np.abs(r["lft"]) ** 2)).mean(1)
    out["ishare_R"] = (np.abs(r["R"]) ** 2 / (np.abs(r["R"]) ** 2 + np.abs(r["L"]) ** 2)).mean(1)
    # the same intensity share for the far groups: from beyond the cutoff against from within it
    for g in GROUPS:
        if g.startswith("far"):
            near = rA - r[g]
            out[f"ishare_{g}"] = (np.abs(r[g]) ** 2 / (np.abs(r[g]) ** 2 + np.abs(near) ** 2)).mean(1)
    # the energy fraction: "fen" of the patch's whole electric energy, sum_i Re(E_g,i . conj E_i) / sum_i
    # |E_i|^2; "fenm" the plain mean over the patch disks of the per-disk fraction; "fens" with the
    # rescattered field alone as the total (the beam left out of A)
    for g in GROUPS:
        num = proj(Ev[g], Etot)
        out[f"fen_{g}"] = num.sum(1) / U.sum(1)
        out[f"fenm_{g}"] = (num / U).mean(1)
        out[f"fens_{g}"] = proj(Ev[g], Escat).sum(1) / Us.sum(1)
    num = proj(Einc_b, Etot)
    out["fen_beam"] = num.sum(1) / U.sum(1)
    out["fenm_beam"] = (num / U).mean(1)
    out["u_min"] = (U / np.sum(np.abs(Einc_b) ** 2, axis=2)).min(1)
    out["check_vec"] = float(np.abs(Etot - E_alpha).max() / np.abs(E_alpha).max())
    out["check_fen"] = float(max(np.abs(out["fen_L"] + out["fen_C"] + out["fen_R"] + out["fen_beam"] - 1).max(),
                                 np.abs(out["fenm_L"] + out["fenm_C"] + out["fenm_R"] + out["fenm_beam"] - 1).max(),
                                 np.abs(out["fens_L"] + out["fens_C"] + out["fens_R"] - 1).max()))
    out["seconds"] = time.time() - t0
    print(f"d={out['d']:.4f} N={N} patch={npch} check {out['check_A']:.1e} vec {out['check_vec']:.1e} "
          f"fen {out['check_fen']:.1e} {out['seconds']:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    test = "--test" in sys.argv[1:]
    out_dir = [a for a in sys.argv[1:] if not a.startswith("--")][0]
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f"{D}/{f}" for f in os.listdir(D) if f.endswith(".npz"))
    if test:
        files = [f"{D}/d2.1025.npz"]
    tilts = np.load(files[0])["tilts_deg"]
    with Pool(1 if test else 16) as pool:
        res = pool.map(split_one, files, chunksize=1)
    res.sort(key=lambda o: o["d"])
    pack = {"spacings_um": np.array([o["d"] for o in res]), "tilts_deg": tilts,
            "patch": np.array(PATCH), "groups": np.array(GROUPS)}
    for k in res[0]:
        if k != "d":
            pack[k] = np.array([o[k] for o in res])
    tag = (f"_{PATCH_NAME}" if PATCH_NAME else "") + ("_test" if test else "")
    np.savez(f"{out_dir}/source_split{tag}.npz", **pack)
    small = ("spacings_um", "tilts_deg", "patch", "n_patch", "check_A", "f_all", "ishare_rgt", "ishare_R",
             "ma_lft", "ma_rgt", "ma_col", "ma_L", "ma_R", "ma_C", "ma_ALL") \
        + tuple(f"{q}_far{n:g}d" for n in FAR_N_SPACINGS
                for q in ("ishare", "ma", "nsrc", "share", "fen", "fenm", "fens")) \
        + ("fen_beam", "fenm_beam", "u_min", "check_vec", "check_fen")
    np.savez(f"{out_dir}/source_split{tag}_small.npz", **{k: pack[k] for k in small})
    print("done:", len(res), "spacings; worst checks", pack["check_A"].max(), pack["check_AB"].max(),
          pack["check_strip"].max(), "vec", pack["check_vec"].max(), "fen", pack["check_fen"].max())
