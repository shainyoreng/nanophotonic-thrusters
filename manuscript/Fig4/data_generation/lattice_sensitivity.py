"""Exact sensitivity of the rescattered field on every thruster to the lattice constant (Fig. 4d): the
derivative of the coupled-dipole solution with respect to a uniform dilation of the lattice, the set of
thrusters held fixed (no thruster enters or leaves the rim, which is what makes a finite difference
between two sails of different lattice constant step-size dependent). Step 4 of the data pipeline
(../README.md); one run per case, then merge_lattice_sensitivity.py.

With d_vec = alpha (inc + G d_vec) the coupled-dipole system (simulation/cda_solver.py), lattice constant a,
r_i - r_0 = a R(q) n_i (n_i the integer lattice), every r_ij scales with a at fixed direction, so

    (I - alpha G) d_vec' = alpha (inc' + G' d_vec),        ' = d/da,
    inc'_i = (grad inc)(r_i) . (r_i - r_0) / a,            the beam at the moving thruster,
    G'_ij  = (1/a) R_ij dG/dR |_{r_hat fixed},             the Green's dyadic under dilation (analytic),

one more solve with the SAME factorization. The rescattered field and its derivative are read off the
dipoles, E_sca,i = alpha_ee,i^-1 p_i - E_inc,i and E_sca,i' = alpha_ee,i^-1 p_i' - E_inc,i', and the
figure's quantity is (E_sca,i' . e) / (E_inc,i . e) along the beam's polarization e (stored complex,
SI 1/m; the plot takes its modulus in % per nm and averages the two polarizations).

Optionally (fd_steps_um) the same derivative by central differences of two FULL solves at a -+ h with the
thruster set fixed, for the convergence record (Supplementary Note 4 validates both on a small sail).

The dipoles are re-solved here in double precision from the geometry, tilt and config stored in the
per-thruster files of the scan (which keep p, m in single precision); the relative difference to the
stored p is saved as a check that the system rebuilt here is the scan's.

Reads   $LIGHTSAIL_DATA_DIR/h205d331/percell_unpol_corr_R50um_w300um_theta30/fa<0|90>/d<d>.npz
        (the per-thruster files written by run_tilt_scan.py)
Writes  <out.npz>: cases, angles, fd_steps_um, and per case and polarization d<d>_fa<a>_pos and
        d<d>_fa<a>_b<beta>_{sE, dsE, p, dp, p_resid, fd<h>nm}
Run     OMP_NUM_THREADS=32 python3 lattice_sensitivity.py <out.npz> '<json [[d_um, beta_deg], ...]>' \
            [fd_steps_um, e.g. 0.005,0.0025]
        (N ~ 1400-2000 thrusters: a 6N x 6N complex factorization per polarization, plus two per
        finite-difference step. The runs behind the shipped file took 13-34 s per polarization on 32
        threads with both finite-difference steps. One 6N x 6N complex matrix is 2.2 GB at N = 1952 and
        several are alive at once: about 10 GB at the peak by counting them, not measured)
Needs   numpy, scipy; the solver modules (../../../simulation, or the folder named by LIGHTSAIL_SIM_DIR)
"""
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "16")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("LIGHTSAIL_SIM_DIR", os.path.join(HERE, "..", "..", "..", "simulation")))
import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
from constants import C0, EPS0, MU0  # noqa: E402
from config import SimulationConfig  # noqa: E402
from cda_solver import compute_green_functions, _assemble_g6, flatten_g6  # noqa: E402
from fields import gaussian_beam_fields  # noqa: E402
from polarizability import get_dynamic_alpha_blocks  # noqa: E402
from quaternion import quat_to_rotmat  # noqa: E402

# the scan's per-thruster files (run_tilt_scan.py)
BASE = os.path.join(os.environ.get("LIGHTSAIL_DATA_DIR", ""), "h205d331", "percell_unpol_corr_R50um_w300um_theta30")
ANGLES = (0, 90)


def cfg_from(z) -> SimulationConfig:
    d = json.loads(str(z["config_json"]))
    d.pop("omega", None)
    d.pop("num_particles", None)
    return SimulationConfig().with_updates(**d)


def green_dilation_derivative(pos: np.ndarray, omega: float):
    """R dG/dR at fixed direction for every pair, (N,N,3,3) for G_EE and G_cross (self term zero):
    the derivative of compute_green_functions's tensors under r -> (1 + eps) r, divided by eps.
    phi = e^{ikR}/(4 pi R), R phi' = phi (ikR - 1);
    G_EE = phi [k^2 A + c B], A = I - rr, B = I - 3rr, c = ik/R - 1/R^2, R c' = -ik/R + 2/R^2;
    G_x  = s phi [r x],       s = k^2 + ik/R,                                R s' = -ik/R."""
    n = pos.shape[0]
    k = omega / C0
    diff = pos[:, None, :] - pos[None, :, :]
    R = np.linalg.norm(diff, axis=-1)
    Rs = np.where(R == 0.0, 1.0, R)
    rh = diff / Rs[..., None]
    I3 = np.eye(3)
    rr = np.einsum("ijk,ijl->ijkl", rh, rh)
    A = I3[None, None] - rr
    B = I3[None, None] - 3 * rr
    phi = np.exp(1j * k * Rs) / (4 * np.pi * Rs)
    c = 1j * k / Rs - 1.0 / Rs**2
    f = 1j * k * Rs - 1.0                                   # R phi' / phi
    dG_EE = phi[..., None, None] * (f[..., None, None] * (k**2 * A + c[..., None, None] * B)
                                    + (-1j * k / Rs + 2.0 / Rs**2)[..., None, None] * B)
    s = k**2 + 1j * k / Rs
    cross = np.zeros(diff.shape[:2] + (3, 3))
    cross[..., 0, 1] = -rh[..., 2]
    cross[..., 0, 2] = rh[..., 1]
    cross[..., 1, 0] = rh[..., 2]
    cross[..., 1, 2] = -rh[..., 0]
    cross[..., 2, 0] = -rh[..., 1]
    cross[..., 2, 1] = rh[..., 0]
    dG_x = (phi * (f * s - 1j * k / Rs))[..., None, None] * cross
    diag = np.arange(n)
    dG_EE[diag, diag] = 0.0
    dG_x[diag, diag] = 0.0
    return dG_EE, dG_x


def _alpha6(cfg, f_lab):
    bl = get_dynamic_alpha_blocks(cfg, f_lab, f_lab, f_lab, cfg.omega, cfg.omega / C0)
    n = f_lab.shape[0]
    a6 = np.zeros((n, 6, 6), complex)
    a6[:, 0:3, 0:3] = bl["alpha_ee"]
    a6[:, 0:3, 3:6] = bl["alpha_em"]
    a6[:, 3:6, 0:3] = bl["alpha_me"]
    a6[:, 3:6, 3:6] = bl["alpha_mm"]
    return a6, bl["alpha_ee"]


def _system(pos, a6, cfg):
    """LU of M = I - alpha G at these lab positions (the (6N,6N) Green's operator freed)."""
    G_EE, G_x = compute_green_functions(pos, cfg.omega, cfg.cda_field_regime)
    Gf = flatten_g6(_assemble_g6(G_EE, G_x))
    del G_EE, G_x
    n = pos.shape[0]
    for i in range(n):
        Gf[6 * i:6 * i + 6, :] = -a6[i] @ Gf[6 * i:6 * i + 6, :]
    Gf[np.arange(6 * n), np.arange(6 * n)] += 1.0
    return sla.lu_factor(Gf, overwrite_a=True, check_finite=False)


def _solve(lu, a6, rhs6):
    """d = M^-1 (alpha rhs6), rhs6 (N,6) -> (N,6)."""
    b = np.einsum("nij,nj->ni", a6, rhs6).reshape(-1)
    return sla.lu_solve(lu, b, check_finite=False).reshape(-1, 6)


def _inc(pos, cfg):
    E, B, gE, gB = gaussian_beam_fields(pos, 0.0, cfg)
    return np.concatenate([E, B], axis=1), gE, gB


def dsens(pos_body, f_body, q, r0, cfg, fd_steps_um=(), p_cache=None, log=print):
    """Per thruster: sE = (E_sca . e)/(E_inc . e), dsE = (dE_sca/da . e)/(E_inc . e) [1/m], and for each
    h in fd_steps_um the fixed-set central difference fd_<h> of the same; p_resid = the relative
    difference between the re-solved p and p_cache (the scan's single-precision dipoles)."""
    t0 = time.time()
    Rm = quat_to_rotmat(q)
    a = float(cfg.particle_spacing)
    pos = pos_body @ Rm.T + r0
    f_lab = f_body @ Rm.T
    ang = float(cfg.field_angle)
    e = np.array([np.cos(ang), np.sin(ang), 0.0])
    a6, aee = _alpha6(cfg, f_lab)
    inc6, gE, gB = _inc(pos, cfg)
    u = (pos - r0) / a                                       # dr_i / da
    dinc6 = np.concatenate([np.einsum("nij,nj->ni", gE, u), np.einsum("nij,nj->ni", gB, u)], axis=1)
    lu = _system(pos, a6, cfg)
    d = _solve(lu, a6, inc6)
    out = {}
    if p_cache is not None:
        out["p_resid"] = float(np.linalg.norm(d[:, :3] - p_cache) / np.linalg.norm(p_cache))
    dG_EE, dG_x = green_dilation_derivative(pos, cfg.omega)
    dGf = flatten_g6(_assemble_g6(dG_EE, dG_x)) / a
    del dG_EE, dG_x
    Gd = (dGf @ d.reshape(-1)).reshape(-1, 6)
    del dGf
    dd = _solve(lu, a6, dinc6 + Gd)
    del lu
    E_sca = np.linalg.solve(aee, d[:, :3, None])[..., 0] - inc6[:, :3]
    dE_sca = np.linalg.solve(aee, dd[:, :3, None])[..., 0] - dinc6[:, :3]
    Einc_e = inc6[:, :3] @ e
    out["sE"] = (E_sca @ e) / Einc_e
    out["dsE"] = (dE_sca @ e) / Einc_e
    out["p"] = d[:, :3]
    out["dp"] = dd[:, :3]
    log(f"    analytic: {time.time() - t0:.0f} s")
    for h_um in fd_steps_um:
        h = h_um * 1e-6
        Es = []
        for sgn in (+1.0, -1.0):
            s = (a + sgn * h) / a
            pos_s = (pos_body * s) @ Rm.T + r0
            inc_s, _, _ = _inc(pos_s, cfg)
            lu_s = _system(pos_s, a6, cfg)
            d_s = _solve(lu_s, a6, inc_s)
            del lu_s
            Es.append(np.linalg.solve(aee, d_s[:, :3, None])[..., 0] - inc_s[:, :3])
        out[f"fd{h_um * 1e3:g}nm"] = ((Es[0] - Es[1]) @ e) / (2 * h) / Einc_e
        log(f"    fd +-{h_um * 1e3:g} nm: {time.time() - t0:.0f} s")
    return out


def main(out_path, cases, fd_steps):
    out = {"cases": np.array([(float(d), float(b)) for d, b in cases]), "angles": np.array(ANGLES),
           "fd_steps_um": np.array(fd_steps)}
    for d, b in cases:
        d = round(float(d), 4)
        for fa in ANGLES:
            z = np.load(f"{BASE}/fa{fa}/d{d:.4f}.npz")
            cfg = cfg_from(z)
            tilts = z["tilts_deg"]
            t = int(np.argmin(np.abs(tilts - b)))
            assert abs(tilts[t] - b) < 1e-6, (d, b, tilts[t])
            tag = f"d{d:.4f}_fa{fa}"
            print(f"{tag} beta={b:+.2f} N={len(z['pos_body'])}", flush=True)
            r = dsens(z["pos_body"], z["f_hat"], z["q"][t], z["initial_position"], cfg, fd_steps,
                      p_cache=np.asarray(z["p"][t], np.complex128), log=lambda s: print(s, flush=True))
            out[f"{tag}_pos"] = z["pos_body"]
            case = f"{tag}_b{b:+.2f}"
            for k, v in r.items():
                out[f"{case}_{k}"] = v
            print(f"    p_resid={r['p_resid']:.2e}  max|dsE|={np.abs(r['dsE']).max() * 1e-6:.2f} /um", flush=True)
    np.savez(out_path, **out)
    print("saved", out_path, flush=True)


if __name__ == "__main__":
    if "LIGHTSAIL_DATA_DIR" not in os.environ or len(sys.argv) < 3:
        sys.exit("usage: LIGHTSAIL_DATA_DIR=<dir> python3 lattice_sensitivity.py <out.npz> "
                 "'[[d_um, beta_deg], ...]' [fd_steps_um]")
    steps = tuple(float(v) for v in sys.argv[3].split(",")) if len(sys.argv) > 3 else ()
    main(sys.argv[1], json.loads(sys.argv[2]), steps)
