"""Reductions of the per-thruster files of the whole-sail tilt scan (run_tilt_scan.py; one .npz per
lattice constant with every thruster's force F_particle and dipoles p, m at every sail tilt, lab frame)
to the maps of Fig. 4c and Fig. 4e, for ONE incident polarization. Step 2 of the data pipeline
(../README.md); run once per polarization (run_reductions.sh). Nothing is re-solved.

  patch.npz  for each region of the sail (PATCHES, body frame) and every (d, beta): the mean over its
             thrusters of |f_E| and |f_B|, f_E = (E_tot . e) / (E_inc . e), f_B = (B_tot . b) /
             (B_inc . b), e the beam's polarization and b = z x e; plus the complex means and the whole
             field's amplitude ratio. E_tot and B_tot are read off the solved dipoles exactly:
             p = alpha_ee E_tot and m = alpha_mm B_tot (uniaxial polarizability: alpha_em = alpha_me = 0),
             with alpha in the thruster's own frame -- so the lab dipoles are rotated into the sail frame
             first. Fig. 4c shows l50r10_absE (patch of radius 10 um centred at (-R/2, 0)).
  sails.npz  at SAIL_SPACINGS (Fig. 4e's two lattices): each thruster's change of push at the sail tilt
             BETA_C, 100 [F_i(beta) . n(beta) - F_z,i(0)] / mean_i F_z,i(0), its position and the sail's
             torque there. Also stored, not drawn in Fig. 4: at the tilt BETA_A the sail-frame forces on six
             thrusters of the y = 0 row (at A_FRACTIONS of the radius) and each half's mean field ratios.

Reads   $FIG4R50_DIR/d<d>.npz    the per-thruster files of one polarization: <scan dir>/fa0 or <scan dir>/fa90
Writes  <out_dir>/patch.npz, <out_dir>/sails.npz
Run     FIG4R50_DIR=<scan dir>/fa0 python3 reduce_scan.py <out_dir>      (32 processes, a few minutes)
        optional: FIG4R50_SAILS="2.09,2.12" (the default) picks the lattice constants of sails.npz
Needs   numpy; the solver modules (../../../simulation, or the folder named by LIGHTSAIL_SIM_DIR)
"""
import json
import math
import os
import sys
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("LIGHTSAIL_SIM_DIR", os.path.join(HERE, "..", "..", "..", "simulation")))
import numpy as np  # noqa: E402
from config import SimulationConfig  # noqa: E402
from constants import C0  # noqa: E402
from fields import gaussian_beam_fields  # noqa: E402
from polarizability import get_dynamic_alpha_blocks  # noqa: E402
from quaternion import quat_rotate, quat_rotate_inverse  # noqa: E402

# the per-thruster files of ONE polarization of the scan: FIG4R50_DIR = <scan dir>/fa0 or <scan dir>/fa90
D = os.environ.get("FIG4R50_DIR", "")
PATCHES = {"c50r10": (0.50, 0.0, 10.0), "l50r10": (-0.50, 0.0, 10.0), "c75r8": (0.75, 0.0, 8.0),
           "half": None}                                    # (x/R, y/R, r [um]); "half" = x > 0
# Fig. 4e's two lattices: FIG4R50_SAILS (env, comma-separated um) overrides the pair
SAIL_SPACINGS = (tuple(float(v) for v in os.environ["FIG4R50_SAILS"].split(","))
                 if os.environ.get("FIG4R50_SAILS") else (2.09, 2.12))
BETA_A = 0.5                                                # sail tilts [deg] of sails.npz: BETA_C is the
BETA_C = 0.5                                                # push-change maps' (Fig. 4e)
A_FRACTIONS = (1 / 6, 1 / 2, 5 / 6)


def cfg_from(z):
    d = json.loads(str(z["config_json"]))
    d.pop("omega", None)
    d.pop("num_particles", None)
    return SimulationConfig().with_updates(**d)


def local_fields(z, cfg, sel, tilt_idx, full=False):
    """f_E, f_B (len(tilt_idx), len(sel)) complex for the thrusters sel; with full=True also f_EM, the
    whole field's amplitude over the beam's, sqrt((|E|^2 + c^2 |B|^2) / (|E_inc|^2 + c^2 |B_inc|^2))
    -- all components of both fields: the square root of the EM energy density ratio u / u_inc."""
    a = float(cfg.field_angle)
    e = np.array([math.cos(a), math.sin(a), 0.0])
    bvec = np.cross([0.0, 0.0, 1.0], e)
    f = z["f_hat"][sel]
    bl = get_dynamic_alpha_blocks(cfg, f, f, f, cfg.omega, cfg.omega / C0)
    inv_e = np.linalg.inv(bl["alpha_ee"])                  # (n, 3, 3), sail frame
    inv_m = np.linalg.inv(bl["alpha_mm"])
    pos = z["pos_body"][sel]
    fE = np.empty((len(tilt_idx), len(sel)), complex)
    fB = np.empty_like(fE)
    fEM = np.empty(fE.shape)
    P, M, Q = z["p"], z["m"], z["q"]                       # each z[...] re-reads the file: once only
    for k, t in enumerate(tilt_idx):
        q = Q[t]
        p = np.asarray(P[t, sel], np.complex128)
        m = np.asarray(M[t, sel], np.complex128)
        rot_in = lambda v: quat_rotate_inverse(q, v.real) + 1j * quat_rotate_inverse(q, v.imag)  # noqa: E731
        rot_out = lambda v: quat_rotate(q, v.real) + 1j * quat_rotate(q, v.imag)                 # noqa: E731
        E_tot = rot_out(np.einsum("nij,nj->ni", inv_e, rot_in(p)))
        B_tot = rot_out(np.einsum("nij,nj->ni", inv_m, rot_in(m)))
        r_lab = quat_rotate(q, pos) + np.asarray(cfg.initial_position, float)
        E_inc, B_inc, _, _ = gaussian_beam_fields(r_lab, 0.0, cfg)
        fE[k] = (E_tot @ e) / (E_inc @ e)
        fB[k] = (B_tot @ bvec) / (B_inc @ bvec)
        sq = lambda E, B: np.sum(np.abs(E) ** 2, axis=1) + C0**2 * np.sum(np.abs(B) ** 2, axis=1)  # noqa: E731
        fEM[k] = np.sqrt(sq(E_tot, B_tot) / sq(E_inc, B_inc))
    return (fE, fB, fEM) if full else (fE, fB)


def patch_one(path):
    z = np.load(path)
    cfg = cfg_from(z)
    R_um = cfg.sail_radius * 1e6
    x, y = z["pos_body"][:, 0] * 1e6, z["pos_body"][:, 1] * 1e6
    masks = {}
    for name, spec in PATCHES.items():
        masks[name] = (x > 0) if spec is None else (np.hypot(x - spec[0] * R_um, y - spec[1] * R_um) <= spec[2])
    union = np.flatnonzero(np.any(np.stack(list(masks.values())), axis=0))
    T = len(z["tilts_deg"])
    fE, fB, fEM = local_fields(z, cfg, union, range(T), full=True)
    out = {"d": cfg.particle_spacing * 1e6}
    for name, mk in masks.items():
        cols = np.searchsorted(union, np.flatnonzero(mk))
        out[f"{name}_absE"] = np.abs(fE[:, cols]).mean(axis=1)
        out[f"{name}_absB"] = np.abs(fB[:, cols]).mean(axis=1)
        out[f"{name}_absEM"] = fEM[:, cols].mean(axis=1)
        out[f"{name}_meanE"] = fE[:, cols].mean(axis=1)
        out[f"{name}_n"] = int(mk.sum())
    print(f"d={out['d']:.4f}", flush=True)
    return out


def sail_one(d_um):
    z = np.load(f"{D}/d{d_um:.4f}.npz")
    cfg = cfg_from(z)
    tilts = z["tilts_deg"]
    j0, jc, ja = (int(np.argmin(np.abs(tilts - b))) for b in (0.0, BETA_C, BETA_A))
    pos = z["pos_body"]
    FP, Q = z["F_particle"], z["q"]
    F0, Fc, Fa = (np.asarray(FP[j], float) for j in (j0, jc, ja))
    n_c = quat_rotate(Q[jc], np.array([0.0, 0.0, 1.0]))
    push_change = 100.0 * (Fc @ n_c - F0[:, 2]) / F0[:, 2].mean()
    Fa_body = quat_rotate_inverse(Q[ja], Fa)
    R = cfg.sail_radius
    row = np.flatnonzero(np.abs(pos[:, 1]) < 1e-12)
    six = []
    for side in (-1, 1):
        for frac in (A_FRACTIONS if side > 0 else A_FRACTIONS[::-1]):
            i = row[np.argmin(np.abs(pos[row, 0] - side * frac * R))]
            six.append((pos[i, 0] * 1e6, Fa_body[i, 0], Fa_body[i, 2]))
    every = np.arange(len(pos))
    fE, _, fEM = local_fields(z, cfg, every, (j0, ja, jc), full=True)
    lowered, raised = pos[:, 0] > 0, pos[:, 0] < 0
    tau = lambda j: float(np.cross(quat_rotate(Q[j], pos), np.asarray(FP[j], float)).sum(0)[1])  # noqa: E731
    return {"d": d_um, "pos": pos, "push_change": push_change, "six": np.array(six),
            "tilt_c": float(tilts[jc]), "tilt_a": float(tilts[ja]),
            "r_low": np.array([(fE[k, lowered] - 1).mean() for k in range(3)]),
            "r_rai": np.array([(fE[k, raised] - 1).mean() for k in range(3)]),
            "f_low": np.array([np.abs(fE[k, lowered]).mean() for k in range(3)]),
            "f_rai": np.array([np.abs(fE[k, raised]).mean() for k in range(3)]),
            "em_low": np.array([fEM[k, lowered].mean() for k in range(3)]),
            "em_rai": np.array([fEM[k, raised].mean() for k in range(3)]),
            "tau_c": tau(jc), "tau_a": tau(ja), "F0z_mean": float(F0[:, 2].mean())}


if __name__ == "__main__":
    if not D or len(sys.argv) != 2:
        sys.exit("usage: FIG4R50_DIR=<scan dir>/fa<angle> python3 reduce_scan.py <out_dir>")
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f"{D}/{f}" for f in os.listdir(D) if f.endswith(".npz"))
    z0 = np.load(files[0])
    tilts = z0["tilts_deg"]
    with Pool(32) as pool:
        sails = pool.map(sail_one, SAIL_SPACINGS)
        res = pool.map(patch_one, files, chunksize=2)
    res.sort(key=lambda r: r["d"])
    d = np.array([r["d"] for r in res])
    pack = {"spacings_um": d, "tilts_deg": tilts}
    for key in res[0]:
        if key != "d":
            pack[key] = np.array([r[key] for r in res])
    pack["patches"] = np.array(json.dumps(PATCHES))
    np.savez(f"{out_dir}/patch.npz", **pack)
    sp = {}
    for s in sails:
        tag = f"d{s['d']:.4f}"
        for k, v in s.items():
            if k != "d":
                sp[f"{tag}_{k}"] = np.asarray(v)
    sp["meta"] = np.array(json.dumps({"spacings": SAIL_SPACINGS, "beta_a": BETA_A, "beta_c": BETA_C,
                                      "a_fractions": A_FRACTIONS, "tilt_index_order": ["0", "beta_a", "beta_c"]}))
    np.savez(f"{out_dir}/sails.npz", **sp)
    print("done:", len(res), "spacings;", {k: int(pack[f"{k}_n"].min()) for k in PATCHES}, "min thrusters per region")
