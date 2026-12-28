"""Shared helpers of the Supplementary Note 7 scripts (force model, dynamics, numerical settings).

Not an entry point. Provides
  * the locations of the solver (``simulation/``) and of the Fig. 3 data,
  * ``sail_config``: the configuration of a Fig. 3 sail, built from
    ``simulation/configs/optimized_disk_config.py`` plus the explicit overrides listed below
    (``model_settings.py`` checks that it equals the configuration stored in each Fig. 3 run),
  * the 2 x 2 stiffness blocks of an unpolarized beam, formed in the two ways used in the paper
    (``unpolarized_block``: one linear polarization, averaged as in
    ``diagnostics_runner._bisection_measure``; ``direct_blocks``: straight from a result obtained with
    ``polarization="unpolarized"``), and the stability quantities of a block,
  * the matplotlib style of the Note's figures.

Reads: nothing by itself.  Writes: nothing.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIMULATION = REPO / "simulation"
FIG3_DATA = REPO / "manuscript" / "Fig3" / "Data"
DATA = HERE / "Data"
RESULTS = HERE / "Results"

if str(SIMULATION) not in sys.path:
    sys.path.insert(0, str(SIMULATION))

# ---- the sails of Fig. 3 ------------------------------------------------------------------------
R_UM, W0_UM = 50.0, 300.0                       # sail radius, 1/e^2 intensity radius of the beam
SAILS = {1: (2.12, 22.0), 2: (2.12, 30.0), 3: (2.09, 22.0), 4: (2.09, 30.0)}   # d [um], theta [deg]
DT, DT_SAVE, T_END = 5e-6, 1e-4, 0.05           # RK4 step, storage interval, run length [s]
X0, TILT0_DEG = 5e-6, 0.5                       # launch: lateral offset along x, tilt about y
DTHETA_DEG = 0.05                               # tilt step of the stiffness finite differences
STABILITY_TOL = 1e-6                            # max Re(lambda) / max |lambda| <= tol  <=>  stable
SILICON_DENSITY = 2329.0                        # kg/m^3, crystalline silicon (assumed; see the Note)


def run_file(sail: int, coupled: bool) -> Path:
    """HDF5 file of a Fig. 3 time-domain run (in ../Fig3/Data)."""
    d, th = SAILS[sail]
    tag = f"d{d:.2f}".replace(".", "p")
    return FIG3_DATA / f"sail{sail}_{tag}_theta{th:.0f}_{'coupled' if coupled else 'uncoupled'}.h5"


def load_disk_module():
    """The module simulation/configs/optimized_disk_config.py (thruster, membrane, base config)."""
    spec = importlib.util.spec_from_file_location(
        "optimized_disk_config", SIMULATION / "configs" / "optimized_disk_config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def equilibrium_config(d_um: float, theta_deg: float, coupled: bool, polarization: str = "unpolarized",
                       field_angle_deg: float = 0.0):
    """Sail of radius R on the beam axis, untilted and at rest, with the force model of the paper.

    theta_deg is the tilt of the thruster axes toward the sail centre (the solver's ``theta`` is
    its negative)."""
    mod = load_disk_module()
    r = R_UM * 1e-6
    return mod.config.with_updates(
        sail_radius=r, beam_waist=W0_UM * 1e-6, mass=mod.AREAL_DENSITY * np.pi * r ** 2,
        moment_of_inertia=np.diag([0.25, 0.25, 0.5]) * mod.AREAL_DENSITY * np.pi * r ** 4,
        particle_spacing=d_um * 1e-6, theta=float(np.radians(-theta_deg)),
        enable_particle_coupling=bool(coupled),
        include_scattered_field_gradient=True, include_dipole_torque=True,
        polarization=polarization, field_angle=float(np.radians(field_angle_deg)),
        initial_position=[0.0, 0.0, 0.0], initial_orientation_quat=[0.0, 0.0, 0.0, 1.0],
        initial_velocity=[0.0, 0.0, 0.0], initial_angular_velocity=[0.0, 0.0, 0.0])


def sail_config(sail: int, coupled: bool, dt: float = DT):
    """Configuration of the Fig. 3 time-domain run of `sail` (1-4), with or without coupling."""
    d, th = SAILS[sail]
    half = 0.5 * np.radians(TILT0_DEG)
    return equilibrium_config(d, th, coupled).with_updates(
        dt=dt, dt_save=DT_SAVE, simulation_time=T_END, auto_stop_sail_when_escaping=True,
        initial_position=[X0, 0.0, 0.0],
        initial_orientation_quat=[0.0, float(np.sin(half)), 0.0, float(np.cos(half))])


# ---- stiffness blocks ---------------------------------------------------------------------------
def unpolarized_block(res: dict) -> np.ndarray:
    """K_x of an unpolarized beam from the eight stiffnesses of ONE linear polarization along a
    lattice axis: the mean of that polarization's (x, beta) block and of its (y, alpha) block mapped
    by the 90-degree rotation (y, alpha) -> (x, -beta). Same expression as
    diagnostics_runner._bisection_measure(criterion="unpolarized")."""
    return np.array([[0.5 * (res["k_dd"] + res["k_yy"]), 0.5 * (res["k_db"] - res["k_ya"])],
                     [0.5 * (res["k_bd"] - res["k_ay"]), 0.5 * (res["k_bb"] + res["k_aa"])]])


def direct_blocks(res: dict):
    """(K_x, K_y) as returned by run_stiffness_point: K_x on (x, beta), K_y on (y, alpha)."""
    kx = np.array([[res["k_dd"], res["k_db"]], [res["k_bd"], res["k_bb"]]])
    ky = np.array([[res["k_yy"], res["k_ya"]], [res["k_ay"], res["k_aa"]]])
    return kx, ky


def block_measure(K: np.ndarray) -> float:
    """max Re(lambda) / max |lambda| over the four eigenvalues of d/dt (u, u') = ((0, 1), (K, 0)) (u, u'),
    the quantity the solver compares with STABILITY_TOL (run_stiffness_point._max_real)."""
    jac = np.zeros((4, 4))
    jac[0, 2] = jac[1, 3] = 1.0
    jac[2:, :2] = K
    ev = np.linalg.eigvals(jac)
    return float(np.max(ev.real)) / max(float(np.max(np.abs(ev))), 1e-30)


def block_summary(K: np.ndarray) -> dict:
    """Trace, determinant, discriminant, eigenvalues mu of K and the rates they imply
    (lambda = +-sqrt(mu)): the largest growth rate and the oscillation frequencies."""
    tr, det = float(np.trace(K)), float(np.linalg.det(K))
    mu = np.linalg.eigvals(K).astype(complex)
    lam = np.sqrt(mu)
    lam = np.concatenate([lam, -lam])
    return {"tr": tr, "det": det, "disc": tr * tr - 4.0 * det, "mu": mu,
            "growth": float(np.max(lam.real)), "omega": np.sort(np.abs(np.sqrt(mu).imag))[::-1],
            "measure": block_measure(K), "stable": bool(block_measure(K) <= STABILITY_TOL)}


# ---- figures ------------------------------------------------------------------------------------
BLUE, ORANGE, GREEN, VERMILION, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#666666"


def set_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.0,
        "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42, "savefig.dpi": 300})
    return plt


def panel_letter(ax, letter: str, x: float = -0.16, y: float = 1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")

