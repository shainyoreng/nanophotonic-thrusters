"""Fig. 1e: rigid-body dynamics of a sail patterned with nanophotonic thrusters, under uniform unpolarized light.

Library module (imported by plot_fig1.py and panel_e_sail_drawing.py). One UNPOLARIZED plane wave from below
(+z, lambda = 1064 nm, uniform intensity INTENSITY over the whole sail) drives a rigid sail patterned with
the thrusters in two ways:

  translation  every thruster tilted the same way: equal in-plane forces, net sideways push
  spin         four quadrants, each tilted so its in-plane force is tangential (one sense): net force 0,
               torque about z

Model:
  every thruster is an independent uniaxial dipole (alpha from simulation/configs/optimized_disk_config.py),
  no coupling between thrusters.  Per thruster, averaged over the two polarizations of the unpolarized beam:
    force   F = P_ext/c k + F_rec,   P_ext = (omega/2) Im(p.E* + m.B*),  F_rec = -(mu0 omega^4/(12 pi c^3)) Re(p x m*)
    torque  the thruster's own optical torque, simulation/forces.dipole_torque
  The sail is a rigid disk (radius R_UM, areal density of the config's support membrane), the thrusters on a
  square lattice of pitch D_UM offset by half a pitch (so none sits on an axis and every design is exactly
  mirror symmetric).  At every RK4 stage each thruster's force and torque are recomputed from its CURRENT lab
  orientation; torque about the COM = sum r x F + sum of the thrusters' own torques.  With no coupling and a
  uniform wave, every thruster of one region feels the same force, so the sums are exact per region.

Reads:  simulation/{constants,forces,quaternion}.py, simulation/configs/optimized_disk_config.py;
        the cache Data/sail_dynamics_traces_*.npz if present
Writes: that cache, if absent (`traces()` integrates the two designs: 2500 RK4 steps of 0.1 us each, saved
        every 1 us; keys <design>_t [s] and <design>_s = [r(3), v(3), q(4, scalar last), omega_body(3)])
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "simulation"))
sys.path.insert(0, str(HERE))
from constants import C0, EPS0, MU0  # noqa: E402
from forces import dipole_torque  # noqa: E402
from quaternion import quat_to_rotmat, quat_multiply  # noqa: E402
from configs.optimized_disk_config import config as CFG, AREAL_DENSITY  # noqa: E402

INTENSITY = 1.0e10            # W/m^2, uniform over the sail
R_UM = 50.0                   # sail radius
D_UM = 2.09                   # lattice pitch
TILT_DEG = 30.0               # every tilted disk: axis 30 deg from the membrane normal
T_END = 250e-6                # s
DT = 1e-7                     # s, RK4
SAVE_EVERY = 10
OMEGA = 2 * np.pi * C0 / CFG.wavelength
KEYS = ("ee_perp", "ee_parallel", "mm_perp", "mm_parallel")
AL = {k: complex(getattr(CFG, f"uniaxial_alpha_{k}_re"), getattr(CFG, f"uniaxial_alpha_{k}_im")) for k in KEYS}
POLS = ((np.array([1.0, 0, 0]), np.array([0, 1.0, 0])), (np.array([0, 1.0, 0]), np.array([-1.0, 0, 0])))
KHAT = np.array([0.0, 0.0, 1.0])
E0 = np.sqrt(2 * INTENSITY / (EPS0 * C0))


# ==== one disk ===================================================================================
def disk_force_torque(n: np.ndarray):
    """Force [N] and own torque [N m] on one disk with lab axis n, unpolarized plane wave along +z."""
    n = n / np.linalg.norm(n)
    P, I3 = np.outer(n, n), np.eye(3)
    a_e = AL["ee_perp"] * (I3 - P) + AL["ee_parallel"] * P
    a_m = AL["mm_perp"] * (I3 - P) + AL["mm_parallel"] * P
    F, T = np.zeros(3), np.zeros(3)
    for e, b in POLS:
        E, B = E0 * e.astype(complex), E0 / C0 * b.astype(complex)
        p, m = a_e @ E, a_m @ B
        p_ext = 0.5 * OMEGA * np.imag(np.vdot(E, p) + np.vdot(B, m))
        F += p_ext / C0 * KHAT - MU0 * OMEGA**4 / (12 * np.pi * C0**3) * np.real(np.cross(p, np.conj(m)))
        T += dipole_torque(p[None], m[None], E[None], B[None], OMEGA)[0]
    return F / len(POLS), T / len(POLS)


def tilted(direction_deg: float, tilt_deg: float = TILT_DEG) -> np.ndarray:
    """Body-frame axis leaning toward azimuth direction_deg (so its recoil pushes the opposite way)."""
    a, t = np.radians(direction_deg), np.radians(tilt_deg)
    return np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])


# ==== the membrane ===============================================================================
def lattice():
    g = (np.arange(-int(R_UM / D_UM) - 1, int(R_UM / D_UM) + 1) + 0.5) * D_UM
    X, Y = np.meshgrid(g, g)
    keep = X**2 + Y**2 <= R_UM**2
    return np.stack([X[keep], Y[keep], np.zeros(keep.sum())], 1) * 1e-6      # m, body frame


def designs(pos):
    """name -> list of regions (mask, body axis, in-plane force direction it is meant to give, label)."""
    x, y = pos[:, 0], pos[:, 1]
    # the in-plane recoil points AGAINST the lean of the axis: to push along phi, lean toward phi + 180
    push = lambda phi: tilted(phi + 180.0)
    q = {(sx, sy): (np.sign(x) == sx) & (np.sign(y) == sy) for sx in (1, -1) for sy in (1, -1)}
    return {
        "translation": [(np.ones(len(x), bool), push(0.0), 0.0, "all")],
        "spin": [(q[s], push(np.degrees(np.arctan2(s[1], s[0])) + 90.0), np.degrees(np.arctan2(s[1], s[0])) + 90.0,
                  f"q{s}") for s in ((1, 1), (-1, 1), (-1, -1), (1, -1))],
    }


def inertia(n_part):
    r = R_UM * 1e-6
    M = AREAL_DENSITY * np.pi * r**2
    return M, np.diag([0.25, 0.25, 0.5]) * M * r**2


def wrench(q, regions, pos):
    """Net lab force and torque about the COM, plus per-region details, at orientation q."""
    Rm = quat_to_rotmat(q)
    F, T, parts = np.zeros(3), np.zeros(3), []
    for mask, n_b, _, lab in regions:
        f, t = disk_force_torque(Rm @ n_b)
        N = int(mask.sum())
        S = Rm @ pos[mask].sum(0)
        tau_lever, tau_own = np.cross(S, f), N * t
        F += N * f
        T += tau_lever + tau_own
        parts.append(dict(label=lab, N=N, f=f, t=t, F=N * f, tau_lever=tau_lever, tau_own=tau_own,
                          centroid=pos[mask].mean(0)))
    return F, T, parts


def simulate(regions, pos, t_end=T_END, dt=DT):
    M, Ib = inertia(len(pos))
    Ib_inv = np.linalg.inv(Ib)

    def deriv(s):
        q = s[6:10] / np.linalg.norm(s[6:10])
        w = s[10:13]
        F, T, _ = wrench(q, regions, pos)
        Rm = quat_to_rotmat(q)
        tb = Rm.T @ T
        return np.concatenate([s[3:6], F / M, 0.5 * quat_multiply(q, np.append(w, 0.0)),
                               Ib_inv @ (tb - np.cross(w, Ib @ w))])

    s = np.zeros(13)
    s[9] = 1.0
    n = int(round(t_end / dt))
    out_t, out_s = [0.0], [s.copy()]
    for i in range(1, n + 1):
        k1 = deriv(s)
        k2 = deriv(s + 0.5 * dt * k1)
        k3 = deriv(s + 0.5 * dt * k2)
        k4 = deriv(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s[6:10] /= np.linalg.norm(s[6:10])
        if i % SAVE_EVERY == 0:
            out_t.append(i * dt)
            out_s.append(s.copy())
    return np.array(out_t), np.array(out_s)


def rotvec(Q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(Q).as_rotvec()


def report_t0(name, regions, pos):
    F, T, parts = wrench(np.array([0, 0, 0, 1.0]), regions, pos)
    lines = [f"--- {name} at t = 0: F = ({F[0]:+.4e}, {F[1]:+.4e}, {F[2]:+.4e}) N; "
             f"tau = ({T[0]:+.4e}, {T[1]:+.4e}, {T[2]:+.4e}) N m"]
    for p in parts:
        lines.append(f"    {p['label']:<9s} N {p['N']:4d}  F/disk ({p['f'][0]:+.3e}, {p['f'][1]:+.3e}, {p['f'][2]:+.3e})  "
                     f"tau_lever {np.round(p['tau_lever'], 20)}  tau_own {np.round(p['tau_own'], 20)}")
    print("\n".join(lines))
    return F, T, parts, lines


# ==== the cached runs and the plot keys ===========================================================
CACHE = HERE / "Data" / (
    f"sail_dynamics_traces_R{R_UM:g}_d{D_UM:g}_tilt{TILT_DEG:g}_I{INTENSITY:.0e}_T{T_END * 1e6:g}us_dt{DT * 1e9:g}ns.npz")
MAIN = {"translation": "x", "spin": "rz"}
DOF = {"x": ("$x$", "#3b528b"), "y": ("$y$", "#21918c"),
       "rx": (r"$\theta_x$", "#5ec962"), "ry": (r"$\theta_y$", "#d08c00"), "rz": (r"$\theta_z$", "#7b2a8f")}


def traces(D, pos):
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: (z[f"{k}_t"], z[f"{k}_s"]) for k in D}
    res = {k: simulate(regs, pos) for k, regs in D.items()}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **{f"{k}_t": v[0] for k, v in res.items()}, **{f"{k}_s": v[1] for k, v in res.items()})
    return res
