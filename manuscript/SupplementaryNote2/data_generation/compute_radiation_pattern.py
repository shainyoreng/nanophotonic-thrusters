"""E-plane (phi=0) and H-plane (phi=90) cuts of dsigma/dOmega (nm^2/sr), normal incidence k=+z, E=x, B=y; full wave vs dipole.

Produces: the radiation patterns of Supplementary Fig. "dipole-model error and radiation pattern" (Supplementary Note 2).
Reads:    ../../SupplementaryNote1/Data/si_data.npz (the reference T-matrix)
Writes:   ../Data/si_pattern.npz
Run:      python compute_radiation_pattern.py      (from any folder; a few seconds)
Needs:    NumPy and smuthi 2.2.4 (Python part); imports tmetrics, alpha6x6 and tmq from
          ../../SupplementaryNote1/data_generation.
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
NOTE1 = HERE.parents[1] / 'SupplementaryNote1'
sys.path.insert(0, str(NOTE1 / 'data_generation'))
import numpy as np, tmetrics as TM, alpha6x6 as A
D = TM.D; k = D.k; L = D.L
T = np.load(NOTE1 / 'Data' / 'si_data.npz')['T_reference']
eb = np.array([1.0, 0, 0]); kb = np.array([0, 0, 1.0])
a = A.project(D.Fi, D.gi[3], (lambda X, Y, Z: eb[:, None] * np.exp(1j * k * Z)[None, :])(*D.gi[:3])); b = T @ a
from tmq import idx
g = lambda t, m: -1j * T[idx(t, 1, m, L), idx(t, 1, m, L)]
at = np.array([g(1, 1), g(1, 0), g(0, 1), g(0, 0)]); a6 = D.C3 * np.array([at[0], at[0], at[1], at[2], at[2], at[3]])
p = a6[:3] * eb; m = a6[3:] * np.cross(kb, eb)
th = np.radians(np.arange(0, 360.01, 1.0)); out = {}
Rff = 1e8
for name, ph in (('E', 0.0), ('H', np.pi / 2)):
    n = np.vstack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    F = A.svwf_table(*(Rff * n), 3, L) * (Rff * np.exp(-1j * k * Rff))
    f = np.einsum('n,nip->ip', b, F); out[name + '_full'] = np.sum(np.abs(f)**2, 0)
    # dipole far field (Gaussian): f = k^2 [ (n x p) x n - n x m ]
    nT = n.T; fd = k**2 * (np.cross(np.cross(nT, p), nT) - np.cross(nT, m))
    out[name + '_dip'] = np.sum(np.abs(fd)**2, 1)
out['th'] = np.degrees(th); np.savez(HERE.parent / 'Data' / 'si_pattern.npz', **out)
print({kk: float(v.max()) for kk, v in out.items() if kk != 'th'})
