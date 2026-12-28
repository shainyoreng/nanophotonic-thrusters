"""Supplementary Note 4: validation, on a small sail, of the exact derivative of the coupled-dipole
solution with respect to the lattice constant (../Fig4/data_generation/lattice_sensitivity.py, the code
behind Fig. 4d). One geometry (R = 8 um, d = 2 um, beta = 3.65 deg, N = 48 thrusters), both incident
polarizations; runs in seconds.

  1. the analytic dilation derivative of the Green's dyadics against a numeric dilation of
     cda_solver.compute_green_functions (relative step 1e-6);
  2. the dipoles solved by lattice_sensitivity against cda_solver.solve_cda on the same inputs (the
     system built there is the simulation's);
  3. the rescattered field read off the dipoles against the Green's-operator product;
  4. the analytic d/dd of the rescattered field against central differences of two complete solutions
     at d -+ h with the SAME thrusters, h = 5, 2.5, 1.25 nm: the difference must fall 4x per halving
     (second order), i.e. the finite differences converge onto the analytic value;
  5. the same finite difference with the set of thrusters RE-DRAWN at each lattice constant (all lattice
     sites inside the fixed radius R), to show that this one does not converge.

Reads   nothing (the small sail is solved here)
Writes  Results/dsens_check_small_sail_numbers.txt
Run     python dsens_check_small_sail.py          (no arguments)
Needs   numpy, scipy; ../Fig4/fig4_lib.py, ../Fig4/data_generation/lattice_sensitivity.py, ../../simulation
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "simulation"))
sys.path.insert(0, str(HERE.parent / "Fig4"))
sys.path.insert(0, str(HERE.parent / "Fig4" / "data_generation"))
from cda_solver import compute_green_functions, _assemble_g6, flatten_g6, solve_cda  # noqa: E402
from diagnostics_runner import _tilted_q  # noqa: E402
from fields import gaussian_beam_fields  # noqa: E402
from particles import init_particles  # noqa: E402
from quaternion import quat_to_rotmat  # noqa: E402
import lattice_sensitivity as D  # noqa: E402
import fig4_lib as F  # noqa: E402

R_UM, D_UM, BETA_DEG, THETA_DEG = 8.0, 2.0, 3.65, 30.0     # the thruster tilt of Fig. 4, 30 deg
STEPS_UM = (0.005, 0.0025, 0.00125)
OUT = HERE / "Results" / "dsens_check_small_sail_numbers.txt"


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def main() -> None:
    lines = [f"lattice_sensitivity check: R = {R_UM:g} um, d = {D_UM:g} um, beta = {BETA_DEG:g} deg, thrusters tilted "
             f"{THETA_DEG:g} deg inward, w0 = {F.W0_UM:g} um"]
    for fa in (0.0, 90.0):
        cfg = F.cfg_at(D_UM).with_updates(sail_radius=R_UM * 1e-6, field_angle=float(np.radians(fa)),
                                          theta=float(np.radians(-THETA_DEG)))
        parts = init_particles(cfg)
        pos_body, f_body = parts["pos_body"], parts["f_hat"]
        q = _tilted_q(1, float(np.radians(BETA_DEG)), F.Q_FLAT)
        r0 = np.zeros(3)
        Rm = quat_to_rotmat(q)
        pos = pos_body @ Rm.T + r0
        n = len(pos)
        lines.append(f"\npolarization {fa:g} deg, N = {n}")
        # 1. Green's dyadic under dilation
        eps = 1e-6
        Gp = compute_green_functions(pos * (1 + eps), cfg.omega)
        Gm = compute_green_functions(pos * (1 - eps), cfg.omega)
        dG = D.green_dilation_derivative(pos, cfg.omega)
        for name, i in (("G_EE", 0), ("G_cross", 1)):
            num = (Gp[i] - Gm[i]) / (2 * eps)
            lines.append(f"  1. R dG/dR {name}: analytic vs numeric dilation, max rel diff {rel(dG[i], num):.1e}")
        # 2., 3. the system and the field
        r = D.dsens(pos_body, f_body, q, r0, cfg, STEPS_UM, log=lambda s: None)
        a6, aee = D._alpha6(cfg, f_body @ Rm.T)
        E, B, _, _ = gaussian_beam_fields(pos, 0.0, cfg)
        bl = {"alpha_ee": a6[:, :3, :3], "alpha_em": a6[:, :3, 3:], "alpha_me": a6[:, 3:, :3], "alpha_mm": a6[:, 3:, 3:]}
        p_ref, m_ref = solve_cda(pos, E, B, bl, cfg)
        lines.append(f"  2. p re-solved vs cda_solver.solve_cda: max rel diff {rel(r['p'], p_ref):.1e}")
        G_EE, G_x = compute_green_functions(pos, cfg.omega)
        Gf = flatten_g6(_assemble_g6(G_EE, G_x))
        d6 = np.concatenate([p_ref, m_ref], axis=1).reshape(-1)
        E_sca_G = (Gf @ d6).reshape(-1, 6)[:, :3]
        E_sca_a = np.linalg.solve(aee, r["p"][:, :, None])[..., 0] - E
        lines.append(f"  3. E_sca from dipoles vs Green's product: max rel diff {rel(E_sca_a, E_sca_G):.1e}")
        # 4. convergence of the fixed-set finite difference onto the analytic derivative
        lines.append("  4. fixed thruster set, central difference vs analytic d/da (max |diff| / max |analytic|):")
        errs = []
        for h in STEPS_UM:
            errs.append(rel(r[f"fd{h * 1e3:g}nm"], r["dsE"]))
            lines.append(f"       h = {h * 1e3:5.2f} nm: {errs[-1]:.2e}" + (f"   ratio to previous {errs[-2] / errs[-1]:.2f}" if len(errs) > 1 else ""))
        lines.append(f"     max |dE_sca/da . e| / |E_inc . e| = {np.abs(r['dsE']).max() * 1e-6:.2f} /um")
        # 5. the thruster set re-drawn at each lattice constant (fixed sail radius): no convergence
        lines.append("  5. thruster set re-drawn at each lattice constant (fixed sail radius), same difference:")
        e = np.array([np.cos(np.radians(fa)), np.sin(np.radians(fa)), 0.0])
        lat = np.round(pos_body[:, :2] / cfg.particle_spacing).astype(int)
        idx0 = {tuple(v): i for i, v in enumerate(lat)}
        Einc_e = E @ e
        for h in STEPS_UM:
            vals = {}
            for sgn in (+1.0, -1.0):
                c2 = cfg.with_updates(particle_spacing=cfg.particle_spacing + sgn * h * 1e-6)
                pr = init_particles(c2)
                ps = pr["pos_body"] @ Rm.T + r0
                a6s, aees = D._alpha6(c2, pr["f_hat"] @ Rm.T)
                Es, Bs, _, _ = gaussian_beam_fields(ps, 0.0, c2)
                bls = {"alpha_ee": a6s[:, :3, :3], "alpha_em": a6s[:, :3, 3:], "alpha_me": a6s[:, 3:, :3], "alpha_mm": a6s[:, 3:, 3:]}
                pp, _ = solve_cda(ps, Es, Bs, bls, c2)
                Esc = np.linalg.solve(aees, pp[:, :, None])[..., 0] - Es
                l2 = np.round(pr["pos_body"][:, :2] / c2.particle_spacing).astype(int)
                vals[sgn] = ({tuple(v): i for i, v in enumerate(l2)}, Esc @ e, len(ps))
            common = [k for k in idx0 if k in vals[1][0] and k in vals[-1][0]]
            i0 = np.array([idx0[k] for k in common])
            fd = np.array([(vals[1][1][vals[1][0][k]] - vals[-1][1][vals[-1][0][k]]) for k in common]) / (2 * h * 1e-6) / Einc_e[i0]
            lines.append(f"       h = {h * 1e3:5.2f} nm: N = {vals[-1][2]} / {vals[1][2]}, {len(common)} matched; "
                         f"max |diff| / max |analytic| = {rel(fd, r['dsE'][i0]):.2e}")
    text = "\n".join(lines)
    print(text)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
