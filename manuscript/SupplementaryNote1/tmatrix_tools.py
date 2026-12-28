"""Post-processing tools for a T-matrix in the convention of data_generation/bor_tmatrix.py.

Library module of analyze_polarizabilities.py (Supplementary Note 1) and of
../SupplementaryNote2/analyze_dipole_validity.py (Supplementary Note 2). NumPy/SciPy only: no finite-element
package and no smuthi are needed, because the regular vector spherical wave functions are taken from the
pure-NumPy routine bor_tmatrix.reg_svwf_cyl.

Conventions (identical to the solver): time dependence exp(-i omega t); lengths in nm; multipole index
n = (tau, l, m) with tau = 1 electric, tau = 0 magnetic, in the order of bor_tmatrix._idx; normalization of the
NFM-DS / SMUTHI codes, in which the T-matrix of a sphere is -a_l (tau = 1), -b_l (tau = 0).

Reads:  nothing.      Writes: nothing.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import spherical_jn, spherical_yn

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "data_generation"))
import bor_tmatrix as _B  # noqa: E402   (only its NumPy part is used; NGSolve is imported lazily by the solver)

EPS0 = 8.8541878128e-12          # F/m
MU0 = 4e-7 * np.pi               # H/m
C0 = 299792458.0                 # m/s


def idx(tau, l, m, L=5):
    """Position of the multipole (tau, l, m) in a T-matrix truncated at l <= L."""
    return _B._idx(tau, l, m, L)


def labels(L=5):
    """List of (tau, l, m) in T-matrix order."""
    return [(t, l, m) for t in (0, 1) for l in range(1, L + 1) for m in range(-l, l + 1)]


def regular_waves(X, Y, Z, k, L=5):
    """Regular vector spherical wave functions Psi^(1)_n at the points (X, Y, Z): array (n, 3, npts), Cartesian."""
    X, Y, Z = (np.atleast_1d(np.asarray(v, float)) for v in (X, Y, Z))
    rho = np.hypot(X, Y)
    ph = np.arctan2(Y, X)
    lab = labels(L)
    out = np.zeros((len(lab), 3, X.size), complex)
    for n, (t, l, m) in enumerate(lab):
        er, ep, ez = _B.reg_svwf_cyl(rho, Z, k, t, l, m, np.sqrt)       # cylindrical components at phi = 0
        e = np.exp(1j * m * ph)
        er, ep, ez = er * e, ep * e, ez * e
        out[n] = [er * np.cos(ph) - ep * np.sin(ph), er * np.sin(ph) + ep * np.cos(ph), ez + 0 * e]
    return out


class PlaneWaveExpansion:
    """Coefficients a_n of a plane wave E = e exp(i k khat.r) in regular waves, by orthogonal projection on a
    sphere (Gauss-Legendre in cos(theta), uniform in phi), the procedure of data_generation/alpha6x6.project."""

    def __init__(self, k, L=5, radius=500.0, nth=24, nph=48):
        self.k, self.L = k, L
        x, w = np.polynomial.legendre.leggauss(nth)
        th = np.arccos(x)
        ph = (np.arange(nph) + 0.5) * 2 * np.pi / nph
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        self.w = np.outer(w, np.full(nph, 2 * np.pi / nph)).ravel()
        self.x = (radius * np.sin(TH) * np.cos(PH)).ravel()
        self.y = (radius * np.sin(TH) * np.sin(PH)).ravel()
        self.z = (radius * np.cos(TH)).ravel()
        self.F = regular_waves(self.x, self.y, self.z, k, L)
        self.den = np.einsum("nip,nip,p->n", self.F.conj(), self.F, self.w).real
        # value of the electric l = 1 regular waves at the origin (the only regular waves that do not vanish there)
        eps = 1e-3
        origin = regular_waves([eps], [0.7 * eps], [0.3 * eps], k, L)[:, :, 0]
        self.l1e = [idx(1, 1, m, L) for m in (-1, 0, 1)]
        self.l1m = [idx(0, 1, m, L) for m in (-1, 0, 1)]
        self.N0 = origin[self.l1e]                                       # (3 waves, 3 Cartesian components)

    def coefficients(self, khat, ehat):
        khat = np.asarray(khat, float)
        E = np.asarray(ehat, complex)[:, None] * np.exp(1j * self.k * (khat[0] * self.x + khat[1] * self.y + khat[2] * self.z))[None, :]
        return np.einsum("nip,ip,p->n", self.F.conj(), E, self.w) / self.den

    def extinction(self, a, b):
        """Extinction cross section (nm^2) of scattered coefficients b = T a for a unit-amplitude plane wave a."""
        return -np.pi / self.k**2 * np.real(np.vdot(a, b))

    def scattering(self, b):
        """Scattering cross section (nm^2) for a unit-amplitude plane wave."""
        return np.pi / self.k**2 * np.sum(np.abs(b) ** 2)

    def dipole_moments(self, b):
        """Exact electric and magnetic dipole moments (SI: C m and A m^2, per V/m of incident amplitude) carried
        by the l = 1 outgoing waves of the scattered coefficients b. Follows from p = alpha_e E(0) and
        m = alpha_m B(0) with alpha_e = 6 pi eps0 (-i T)/k^3, alpha_m = 6 pi (-i T)/(mu0 k^3), applied to the
        l = 1 block, for which E(0) = sum_m a_(1,1,m) Psi_(1,1,m)(0) and i c B(0) = sum_m a_(0,1,m) Psi_(1,1,m)(0)."""
        ksi = self.k * 1e9
        p = 6 * np.pi * EPS0 / (1j * ksi**3) * (b[self.l1e] @ self.N0)
        m = -6 * np.pi / (MU0 * C0 * ksi**3) * (b[self.l1m] @ self.N0)
        return p, m


def mie_coefficients(radius, n, lam, L=5):
    """Mie coefficients a_l, b_l (Bohren & Huffman) of a sphere in vacuum, exp(-i omega t). Returns {l: (a_l, b_l)}."""
    x = 2 * np.pi / lam * radius
    mx = n * x
    out = {}
    for l in range(1, L + 1):
        def psi(z): return z * spherical_jn(l, z)
        def dpsi(z): return spherical_jn(l, z) + z * spherical_jn(l, z, derivative=True)
        def xi(z): return z * (spherical_jn(l, z) + 1j * spherical_yn(l, z))
        def dxi(z): return (spherical_jn(l, z) + 1j * spherical_yn(l, z)) + z * (spherical_jn(l, z, True) + 1j * spherical_yn(l, z, True))
        a = (n * psi(mx) * dpsi(x) - psi(x) * dpsi(mx)) / (n * psi(mx) * dxi(x) - xi(x) * dpsi(mx))
        b = (psi(mx) * dpsi(x) - n * psi(x) * dpsi(mx)) / (psi(mx) * dxi(x) - n * xi(x) * dpsi(mx))
        out[l] = (a, b)
    return out


def dipole_polarizabilities(T, L=5):
    """Normalized polarizabilities [e_perp, e_par, m_perp, m_par] = -i T(l = 1 diagonal)."""
    g = lambda t, m: -1j * T[idx(t, 1, m, L), idx(t, 1, m, L)]
    return np.array([g(1, 1), g(1, 0), g(0, 1), g(0, 0)])
