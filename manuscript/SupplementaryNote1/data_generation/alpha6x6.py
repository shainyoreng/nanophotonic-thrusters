"""
6x6 dipole polarizability of a Si nanodisk from a full-wave T-matrix solution, and the vector-spherical-wave
utilities shared by the other modules.

Library module. Used by compute_tmatrix_data.py, tmetrics.py, recoil.py, dipolarity_scan.py, kerker_scan.py and
by SupplementaryNote2/data_generation/compute_radiation_pattern.py: sphere_grid, svwf_table, project and the
wavenumber k_nm (the class Disk and the plane-wave set are not used for the paper).
Reads/writes nothing. Needs NumPy and smuthi.

Pipeline (convention-free: everything passes through actual E-fields):
  1. full-wave T-matrix of the disk (NFM-DS, quad precision)          -> tmq.py
  2. for each incident field E_inc(r): expand in regular VSWFs by projection on a sphere
  3. scattered field  E_sca(r) = sum_n (T a)_n  Psi^(3)_n(r)   (exact outside circumscribing sphere)
  4. project E_sca on a sphere onto the l=1 outgoing waves; convert to (p, m) by projecting
     the analytic Jackson point-dipole fields the same way   -> exact (Alaee-type) dipole moments
  5. collect inputs  X = [E_inc(0); B_inc(0)]  and outputs  Y = [p; m];  alpha = Y X^-1 (or lstsq)

Units: SI internally, e^{-i w t}. Reported alpha in Gaussian form (all blocks in nm^3):
  p = 4 pi eps0 [a_EE E + c a_EB B],   m = (4 pi/mu0) [a_BE E/c + a_BB B]
"""
import numpy as np, warnings, sys, json
warnings.filterwarnings('ignore')
from tmq import tmatrix, idx, LAM, RAD, HGT, N_SI
from smuthi.fields.vector_wave_functions import spherical_vector_wave_function as svwf
import smuthi.fields as flds

c0 = 299792458.0; eps0 = 8.8541878128e-12; mu0 = 1.25663706212e-6; Z0 = mu0 * c0
NM = 1e-9
k_nm = 2 * np.pi / LAM            # 1/nm
k_si = k_nm / NM                  # 1/m
omega = c0 * k_si


def sphere_grid(r, nth=40, nph=80):
    x, w = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(x); ph = np.arange(nph) * 2 * np.pi / nph
    TH, PH = np.meshgrid(th, ph, indexing='ij')
    W = np.outer(w, np.full(nph, 2 * np.pi / nph))
    X = r * np.sin(TH) * np.cos(PH); Y = r * np.sin(TH) * np.sin(PH); Z = r * np.cos(TH)
    return X.ravel(), Y.ravel(), Z.ravel(), W.ravel()


def svwf_table(X, Y, Z, nu, lmax):
    """F[n] = (3, npts) field of SVWF with smuthi single index n."""
    nb = flds.blocksize(lmax, lmax)
    F = np.zeros((nb, 3, X.size), complex)
    for tau in (0, 1):
        for l in range(1, lmax + 1):
            for m in range(-l, l + 1):
                F[idx(tau, l, m, lmax)] = np.array(svwf(X, Y, Z, k_nm, nu, tau, l, m))
    return F


def project(F, W, E):
    """Orthogonal projection of field E (3,npts) on the VSWF set F (orthogonal on a sphere)."""
    num = np.einsum('nip,ip,p->n', F.conj(), E, W)
    den = np.einsum('nip,nip,p->n', F.conj(), F, W).real
    return num / den


def dipole_field(pm, X, Y, Z):
    """Exact E-field (SI, V/m) of point dipoles p (C m) and m (A m^2) at origin; X,Y,Z in nm. Jackson 9.18/9.36."""
    p = np.asarray(pm[:3])[:, None]; mm = np.asarray(pm[3:])[:, None]
    R = np.vstack([X, Y, Z]) * NM; r = np.linalg.norm(R, axis=0); n = R / r
    g = np.exp(1j * k_si * r)
    ndp = np.sum(n * p, axis=0)
    nxp = np.cross(n.T, p.T).T
    Ep = (k_si**2 * np.cross(nxp.T, n.T).T * g / r + (3 * n * ndp - p) * (1 / r**3 - 1j * k_si / r**2) * g) / (4 * np.pi * eps0)
    nxm = np.cross(n.T, mm.T).T
    Em = -(Z0 / (4 * np.pi)) * k_si**2 * nxm * (g / r) * (1 - 1 / (1j * k_si * r))
    return Ep + Em


class Disk:
    def __init__(self, nrank=20, nint=400, lmax=8, n=N_SI, r_inc=500.0, r_sca=600.0, rad=RAD, hgt=HGT, prec='quad', ezr=0.95):
        self.lmax = lmax
        self.T = tmatrix(nrank, nint, lmax, n=n, rad=rad, hgt=hgt, prec=prec, ezr=ezr)
        # incident-field projection sphere
        self.gi = sphere_grid(r_inc)
        self.Fi = svwf_table(*self.gi[:3], 1, lmax)
        # scattered-field sphere (outside circumscribing sphere R_c = 215.3 nm)
        self.gs = sphere_grid(r_sca)
        self.Fs = svwf_table(*self.gs[:3], 3, lmax)
        # map (p,m) -> outgoing l=1 coefficients, built from the analytic dipole fields
        self.l1 = [idx(tau, 1, m, lmax) for tau in (0, 1) for m in (-1, 0, 1)]
        D = np.zeros((6, 6), complex); self.dip_leak = 0.0
        for j in range(6):
            u = np.zeros(6); u[j] = 1.0
            c = project(self.Fs, self.gs[3], dipole_field(u, *self.gs[:3]))
            D[:, j] = c[self.l1]
            mask = np.ones(c.size, bool); mask[self.l1] = False
            self.dip_leak = max(self.dip_leak, np.abs(c[mask]).max() / np.abs(c[self.l1]).max())
        self.D = D

    # ---- incident field handling -------------------------------------------------------
    def coeffs_from_field(self, Efun):
        return project(self.Fi, self.gi[3], Efun(*self.gi[:3]))

    def field_from_coeffs(self, a, X, Y, Z, nu=1):
        X, Y, Z = map(np.atleast_1d, (X, Y, Z))
        E = np.zeros((3, X.size), complex)
        for tau in (0, 1):
            for l in range(1, self.lmax + 1):
                for m in range(-l, l + 1):
                    n = idx(tau, l, m, self.lmax)
                    if a[n] != 0:
                        E += a[n] * np.array(svwf(X, Y, Z, k_nm, nu, tau, l, m))
        return E

    def EB_at_origin(self, a, h=0.25):
        """E(0) and B(0) = curl E / (i w) by central finite differences (h in nm)."""
        E0 = self.field_from_coeffs(a, 0., 0., 0.)[:, 0]
        J = np.zeros((3, 3), complex)          # J[i,j] = dE_i/dx_j  (per nm)
        for j in range(3):
            d = np.zeros(3); d[j] = h
            Ep = self.field_from_coeffs(a, *d)[:, 0]; Em = self.field_from_coeffs(a, *(-d))[:, 0]
            J[:, j] = (Ep - Em) / (2 * h)
        curl = np.array([J[2, 1] - J[1, 2], J[0, 2] - J[2, 0], J[1, 0] - J[0, 1]]) / NM
        return E0, curl / (1j * omega)

    # ---- scattering + multipole extraction -------------------------------------------
    def solve(self, a):
        b = self.T @ a
        Esca = np.einsum('n,nip->ip', b, self.Fs)                  # the scattered field on the sphere
        bl1 = project(self.Fs, self.gs[3], Esca)[self.l1]          # l=1 content of the scattered field
        pm = np.linalg.solve(self.D, bl1)                          # exact p (C m), m (A m^2)
        return pm, b, Esca


def to_gaussian(alpha_si):
    """alpha_si maps [E (V/m); B (T)] -> [p (C m); m (A m^2)]. Return Gaussian volumes (nm^3)."""
    S = np.zeros((6, 6))
    S[:3, :3] = 1 / (4 * np.pi * eps0); S[3:, 3:] = mu0 / (4 * np.pi)
    S[:3, 3:] = Z0 / (4 * np.pi);       S[3:, :3] = Z0 / (4 * np.pi)
    return alpha_si * S / NM**3


def plane_wave(khat, ehat):
    khat = np.asarray(khat, float); khat /= np.linalg.norm(khat)
    ehat = np.asarray(ehat, complex)
    def E(X, Y, Z):
        ph = np.exp(1j * k_nm * (khat[0] * X + khat[1] * Y + khat[2] * Z))
        return ehat[:, None] * ph[None, :]
    return E, ehat, np.cross(khat, ehat) / c0


def pw_set():
    dirs = []
    for v in [(1,0,0),(0,1,0),(0,0,1)]:
        dirs += [np.array(v, float), -np.array(v, float)]
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                dirs.append(np.array([sx, sy, sz], float) / np.sqrt(3))
    for (i, j) in [(0, 1), (0, 2), (1, 2)]:
        for si in (1, -1):
            for sj in (1, -1):
                v = np.zeros(3); v[i] = si; v[j] = sj; dirs.append(v / np.sqrt(2))
    cases = []
    for kh in dirs:
        ref = np.array([0, 0, 1.]) if abs(kh[2]) < 0.9 else np.array([1., 0, 0])
        e1 = np.cross(ref, kh); e1 /= np.linalg.norm(e1); e2 = np.cross(kh, e1)
        cases += [(kh, e1), (kh, e2)]
    return cases
