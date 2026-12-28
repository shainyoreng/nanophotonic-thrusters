"""Fig. 1e: the motion of the two sails, with coupling between the thrusters.

Run:    python manuscript/Fig1/data_generation/run_sail_dynamics.py
        (about 7 min per design on 32 cores; 12 GB of memory: use a server)
Writes: Data/sail_dynamics_coupled_R50_d2.09_tilt30_I1e+10.npz, read by plot_fig1.py. Per design
        (translation, spin):
          <design>_t             times [s], every 1 us
          <design>_s             the state at those times: r(3) [m], v(3) [m/s], q(4, scalar last), omega_body(3) [rad/s]
          <design>_s_dt1us       the same run with a step of 1 us instead of DT (step convergence)
          <design>_s_uncoupled   the same run with independent thrusters
          <design>_F0, _tau0     net force [N] and torque [N m] at launch, with coupling
          <design>_f0            the force on every thruster at launch, with coupling (N, 3) [N]

The sails, the light and the mass come from ../panel_e_sail_dynamics.py; the solver is simulation/integrator.py
(fourth-order Runge-Kutta) with every term of the force model on: coupling, the gradient of the rescattered
field, the thrusters' own torques. The uniform plane wave is the simulator's collimated Gaussian beam with a
waist of 1 m, so the intensity varies over the sail by less than 1e-8. Launch: at rest, flat, no offset.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import panel_e_sail_dynamics as M  # noqa: E402  (also puts simulation/ on the path)
from cda_solver import build_cda_matrix_cache  # noqa: E402
from integrator import compute_diagnostics, pack, rk4_step  # noqa: E402

T_END = 250e-6                # s
DT = 0.5e-6                   # s
SAVE = 1e-6                   # s
WAIST = 1.0                   # m


def particles(pos, regions):
    """The simulator's particle arrays for one design; n_e, n_m (unused by a uniaxial thruster) complete the frame."""
    f_hat = np.zeros((len(pos), 3))
    for mask, axis, _, _ in regions:
        f_hat[mask] = axis
    n_e = np.cross(f_hat, [0.0, 0.0, 1.0])
    n_e /= np.linalg.norm(n_e, axis=1)[:, None]
    return dict(pos_body=pos, f_hat=f_hat, n_e=n_e, n_m=np.cross(f_hat, n_e))


def config(n_part, coupled):
    mass, inertia = M.inertia(n_part)
    return M.CFG.with_updates(
        beam_model="collimated_gaussian", beam_waist=WAIST, beam_power=M.INTENSITY * np.pi * WAIST**2 / 2,
        polarization="unpolarized", enable_particle_coupling=coupled, include_scattered_field_gradient=coupled,
        include_dipole_torque=True, recoil_gamma=1.0, enable_relativistic_boost=False,
        enable_doppler_shifted_polarizability=False, enable_cda_matrix_precomputation=coupled,
        mass=mass, moment_of_inertia=inertia, particle_spacing=M.D_UM * 1e-6, sail_radius=M.R_UM * 1e-6)


def run(cfg, parts, cache, dt):
    s = pack(np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3))
    every = int(round(SAVE / dt))
    t, S = [0.0], [s]
    for i in range(1, int(round(T_END / dt)) + 1):
        s = rk4_step((i - 1) * dt, s, dt, cfg, parts, matrix_cache=cache)
        if i % every == 0:
            t.append(i * dt)
            S.append(s)
    return np.array(t), np.array(S)


def main():
    pos = M.lattice()
    out = {}
    for name, regions in M.designs(pos).items():
        t0 = time.time()
        parts = particles(pos, regions)
        cfg = config(len(pos), True)
        cache = build_cda_matrix_cache(parts, cfg)
        start = pack(np.zeros(3), np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.zeros(3))
        d = compute_diagnostics(0.0, start, cfg, parts, matrix_cache=cache)
        out[f"{name}_F0"], out[f"{name}_tau0"], out[f"{name}_f0"] = d["F_total"], d["tau_total"], d["F_particle"]
        out[f"{name}_t"], out[f"{name}_s"] = run(cfg, parts, cache, DT)
        out[f"{name}_s_dt1us"] = run(cfg, parts, cache, 1e-6)[1]
        out[f"{name}_s_uncoupled"] = run(config(len(pos), False), parts, None, DT)[1]
        for k in ("s", "s_dt1us", "s_uncoupled"):
            s = out[f"{name}_{k}"][-1]
            print(f"{name:<12s} {k:<12s} at {T_END * 1e6:g} us: xyz {np.round(s[:3] * 1e6, 4)} um, rotation "
                  f"{np.round(np.degrees(M.rotvec(s[6:10])), 4)} deg   [{time.time() - t0:.0f} s]", flush=True)
    M.TRACES.parent.mkdir(exist_ok=True)
    np.savez(M.TRACES, **out)
    print("wrote", M.TRACES.name)


if __name__ == "__main__":
    main()
