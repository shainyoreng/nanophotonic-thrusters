"""Polarizabilities of the nanophotonic thruster (Si cylinder, diameter 331 nm, height 205 nm) at 1064 nm.

Library module: the wavelength, wavenumber and the four SI (B-convention) dipole polarizabilities
alpha_e_perp, alpha_e_parallel, alpha_m_perp, alpha_m_parallel of the thruster, read from
simulation/configs/optimized_disk_config.py. Used by thruster_scattering.py and by
data_generation/compute_thruster_directionality.py.

Reads:  simulation/configs/optimized_disk_config.py, simulation/constants.py
Writes: nothing
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "simulation"))
from configs.optimized_disk_config import config as CFG  # noqa: E402
from constants import C0  # noqa: E402

LAM = CFG.wavelength
OMEGA = 2 * np.pi * C0 / LAM
K = OMEGA / C0
KEYS = ("ee_perp", "ee_parallel", "mm_perp", "mm_parallel")


def thruster_alphas() -> dict:
    return {k: complex(getattr(CFG, f"uniaxial_alpha_{k}_re"), getattr(CFG, f"uniaxial_alpha_{k}_im")) for k in KEYS}
