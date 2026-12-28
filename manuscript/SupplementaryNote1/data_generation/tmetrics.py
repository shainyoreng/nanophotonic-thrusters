"""Particle metrics from any T-matrix (smuthi convention, l <= L=5, index idx(tau,l,m,L)): dipole
polarizabilities alpha~ = -i T (l=1 diagonal), multipole share of the scattered power, extinction and force of
the full wave and of the dipole model for the plane-wave cases of dipolarity_scan.

Library module of compute_tmatrix_data.py (uses metrics_T and the module-level grids of dipolarity_scan, D).
Reads/writes nothing. Needs NumPy and smuthi (through dipolarity_scan, alpha6x6 and tmq).
Usage:  from tmetrics import metrics_T, summary, L
        m = metrics_T(T)          # T: (70,70) complex, smuthi order for lmax=mmax=5
"""
import numpy as np, warnings; warnings.filterwarnings('ignore')
import dipolarity_scan as D          # builds the plane-wave cases once (needs smuthi)
from tmq import idx
L = D.L; k = D.k; nb = D.nb
order, tau, mm = D.order, D.tau, D.mm

def metrics_T(T, tag=None):
    T = np.asarray(T, complex); assert T.shape == (nb, nb), T.shape
    g = lambda t, m: -1j * T[idx(t, 1, m, L), idx(t, 1, m, L)]
    at = np.array([g(1, 1), g(1, 0), g(0, 1), g(0, 0)])                     # e_in, e_ax, m_in, m_ax
    a6 = D.C3 * np.array([at[0], at[0], at[1], at[2], at[2], at[3]])
    Ff, Fd, Ef, Ed, BF, phi = [], [], [], [], None, None
    for c in D.cases:
        b = T @ c['a']; f = np.einsum('n,nip->ip', b, D.Fff); ds = np.sum(np.abs(f)**2, 0)
        sext = 4 * np.pi / k * np.imag(np.conj(c['eb']) @ (b @ c['ffw']))
        Ff.append(c['R'] @ (sext * c['kb'] - (D.rh * ds) @ D.W)); Ef.append(sext)
        E = c['eb']; B = np.cross(c['kb'], E); p = a6[:3] * E; m = a6[3:] * B
        ext = np.imag(p @ np.conj(E) + m @ np.conj(B))
        Fd.append(c['R'] @ (4*np.pi*k*ext*c['kb'] - (8*np.pi*k**4/3)*np.real(np.cross(p, np.conj(m))))); Ed.append(4*np.pi*k*ext)
        if c['th'] == 0 and c['pol'] == 's':
            BF = np.sum(np.abs(b @ c['fbw'])**2) / np.sum(np.abs(b @ c['ffw'])**2)
            phi = np.sum(np.abs(b[order >= 2])**2) / np.sum(np.abs(b)**2)
    Ff, Fd, Ef, Ed = map(np.array, (Ff, Fd, Ef, Ed))
    th = np.array([c['th'] for c in D.cases]); mid = (th >= 20) & (th <= 70)
    e_lat = np.mean(np.abs(Fd[mid, 0] - Ff[mid, 0]) / np.abs(Ff[mid, 0]))
    e_lat_abs = np.max(np.abs(Fd[:, 0] - Ff[:, 0])) / Ff[0, 2]
    e_vec = np.max(np.linalg.norm(Fd - Ff, axis=1) / np.linalg.norm(Ff, axis=1))
    e_fz = np.sqrt(np.mean(((Fd[:, 2] - Ff[:, 2]) / Ff[:, 2])**2))
    e_ext = np.sqrt(np.mean(((Ed - Ef) / Ef)**2))
    c12 = max(abs(T[idx(1, 1, 1, L), idx(0, 2, 1, L)]), abs(T[idx(0, 1, 1, L), idx(1, 2, 1, L)]))
    c13 = max(abs(T[idx(1, 1, 1, L), idx(1, 3, 1, L)]), abs(T[idx(0, 1, 1, L), idx(0, 3, 1, L)]))
    kerk = abs(at[0] - at[2]) / abs(at[0] + at[2]); dphi = np.degrees(np.angle(at[2] / at[0]))
    ax = max(abs(at[1]), abs(at[3])) / min(abs(at[0]), abs(at[2]))           # R3 objective (target <= 0.2)
    # lateral (radial, lab F_x) force error of the dipole model, normalised by the PEAK full-wave |F_x| over tilt
    # (F_x vanishes at 0 and 90 deg, so a pointwise relative error is meaningless); per polarization s (E=y), p (E=x)
    pol = np.array([c['pol'] for c in D.cases]); latpk = {}; latrms = {}; latF = {}; latabs = {}
    for pp in ('s', 'p'):
        kk = pol == pp; dx = Fd[kk, 0] - Ff[kk, 0]; pk = np.abs(Ff[kk, 0]).max()
        latpk[pp] = np.abs(dx).max() / pk; latrms[pp] = np.sqrt(np.mean(dx**2)) / pk
        latF[pp] = pk / Ff[0, 2]; latabs[pp] = np.abs(dx).max() / Ff[0, 2]      # strength and abs. error, units F_z(0)
    passiv = np.imag(1 / at)                                                 # must be <= -1 (+~0.02 tol)
    # D_inf_h structure check: magnitude of anything off the m-diagonal / forbidden parity couplings
    S = np.eye(nb) + 2 * T; unit = np.abs(S.conj().T @ S - np.eye(nb)).max()  # lossless => ~0 (Si loss ~1e-4)
    return dict(tag=tag, at=at, kerker=kerk, dphi=dphi, BF=BF, phi=phi, axial=ax, e_ax_rel=abs(at[1])/abs(at[0]),
                m_ax_rel=abs(at[3])/abs(at[0]), amag=abs(at[0]), e_lat=e_lat, e_fz=e_fz, e_ext=e_ext, c12=c12, c13=c13,
                e_vec=e_vec, e_lat_abs=e_lat_abs, lat_eff=np.max(np.abs(Ff[:, 0])) / Ff[0, 2], Fz0=Ff[0, 2], ext0=Ef[0],
                e_latpk_s=latpk['s'], e_latpk_p=latpk['p'], e_latpk=max(latpk.values()),
                e_latrms_s=latrms['s'], e_latrms_p=latrms['p'], latforce_s=latF['s'], latforce_p=latF['p'],
                e_latabs_s=latabs['s'], e_latabs_p=latabs['p'],
                passivity=passiv, unitarity=unit, Ff=Ff, Fd=Fd, Ef=Ef, Ed=Ed)

def summary(m):
    at = m['at']
    return ('|a_e|=%.3f a_e=%s a_m=%s e_ax=%s m_ax=%s | kerker %.4f dphi %+.2f BF %.1e | axial %.3f (e %.3f m %.3f) | '
            'e_vec %.3f latpk s %.3f p %.3f phi %.4f c12 %.3f c13 %.3f | pass %s unit %.1e') % (
        m['amag'], np.round(at[0], 3), np.round(at[2], 3), np.round(at[1], 3), np.round(at[3], 3), m['kerker'], m['dphi'],
        m['BF'], m['axial'], m['e_ax_rel'], m['m_ax_rel'], m['e_vec'], m['e_latpk_s'], m['e_latpk_p'], m['phi'], m['c12'], m['c13'],
        np.round(m['passivity'], 3), m['unitarity'])

if __name__ == '__main__':
    from tmq import tmatrix
    for r, h in [(185, 175), (149.2, 190)]:
        T = tmatrix(16, 300, L, n=D.nsi, prec='dbl', rad=r, hgt=h, lam=1064.0)
        print(r, h, summary(metrics_T(T)))
