"""Finite-element T-matrices of silicon spheres (radius 150 and 200 nm, 1064 nm), for the comparison with Mie theory.

Produces: the sphere T-matrices behind the Mie validation of Supplementary Note 1 (the comparison itself, with an
          independent evaluation of the Mie coefficients, is done by ../analyze_polarizabilities.py).
Reads:    nothing.
Writes:   ../Data/validation/T_sphere_<R>_accurate.npy   (70 x 70 complex, smuthi order, l <= 5)
Run:      python mie_sphere_tmatrices.py      (from any folder; a few seconds)
Needs:    NGSolve/Netgen 6.2.2608, NumPy, smuthi 2.2.4 (Python part, for the silicon index module).
"""
from pathlib import Path
import numpy as np
import bor_tmatrix as B

DATA = Path(__file__).resolve().parent.parent / 'Data' / 'validation'
for R in (150, 200):
    T = B.tmatrix_bor(B.sphere(float(R)), L=5, setting='accurate')      # n = n_Si(1064 nm), volume-integral projection
    np.save(DATA / ('T_sphere_%d_accurate.npy' % R), T)
    print('sphere R = %d nm written' % R)
