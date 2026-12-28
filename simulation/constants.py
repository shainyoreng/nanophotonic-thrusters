"""Physical constants, SI units, single source of truth (MODEL.md Section 2)."""
import numpy as np

C0 = 2.99792458e8            # m/s, speed of light
MU0 = 4e-7 * np.pi            # H/m, permeability of free space
EPS0 = 1.0 / (MU0 * C0 ** 2)  # F/m, permittivity of free space
Z0 = np.sqrt(MU0 / EPS0)      # ohm, impedance of free space
HBAR = 1.054571817e-34        # J*s
