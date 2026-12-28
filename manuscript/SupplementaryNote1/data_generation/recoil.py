"""Direction of the RECOIL (scattering) force = momentum carried by the scattered radiation, relative to the particle axis.
F_rec = -(I0/c) * integral n_hat dsigma_sca/dOmega dOmega (full wave, from T)  vs  dipole model -(8 pi k^4/3) Re(p x m*).
Geometry (lab): beam k = +z; particle axis n = cos(th) z + sin(th) x (tilt th about y); TEM plane wave, linear polarization
E = cos(chi) x + sin(chi) y (chi = 0: p, chi = 90 deg: s), B = k x E. Computed in the body frame (axis = z_b).
psi = acute angle between F_rec and the axis line (deg). Gaussian units, forces in (I0/c) nm^2 like dipolarity_scan.

Library module of compute_tmatrix_data.py (uses radial_metrics). Reads/writes nothing. Needs NumPy and smuthi
(through alpha6x6 and dipolarity_scan)."""
import numpy as np
import alpha6x6 as A, dipolarity_scan as D
k = D.k; L = D.L
def Ry(t):
    c, s = np.cos(t), np.sin(t); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def recoil_scan(T, ths=np.arange(0, 91, 5.0), chis=np.arange(0, 91, 15.0)):
    T = np.asarray(T, complex)
    g = lambda t, m: -1j * T[D.idx(t, 1, m, L), D.idx(t, 1, m, L)]
    at = np.array([g(1, 1), g(1, 0), g(0, 1), g(0, 0)]); a6 = D.C3 * np.array([at[0], at[0], at[1], at[2], at[2], at[3]])
    out = dict(th=ths, chi=chis, psi=np.zeros((len(ths), len(chis))), psi_dip=np.zeros((len(ths), len(chis))),
               Frec=np.zeros((len(ths), len(chis), 3)), Frec_dip=np.zeros((len(ths), len(chis), 3)), Fz0=None)
    for i, th in enumerate(ths):
        R = Ry(np.radians(th)); kb = R.T @ np.array([0, 0, 1.0])
        for j, chi in enumerate(chis):
            el = np.array([np.cos(np.radians(chi)), np.sin(np.radians(chi)), 0.0]); eb = R.T @ el
            Ef = lambda X, Y, Z: eb[:, None] * np.exp(1j * k * (kb @ np.vstack([X, Y, Z])))[None, :]
            a = A.project(D.Fi, D.gi[3], Ef(*D.gi[:3])); b = T @ a
            f = np.einsum('n,nip->ip', b, D.Fff); ds = np.sum(np.abs(f)**2, 0)
            Fr = -(D.rh * ds) @ D.W                                                    # body frame
            E = eb; B = np.cross(kb, E); p = a6[:3] * E; m = a6[3:] * B
            Frd = -(8 * np.pi * k**4 / 3) * np.real(np.cross(p, np.conj(m)))
            out['Frec'][i, j] = Fr; out['Frec_dip'][i, j] = Frd
            out['psi'][i, j] = np.degrees(np.arccos(min(1, abs(Fr[2]) / np.linalg.norm(Fr))))
            out['psi_dip'][i, j] = np.degrees(np.arccos(min(1, abs(Frd[2]) / np.linalg.norm(Frd))))
            if th == 0 and j == 0:
                sext = 4 * np.pi / k * np.imag(np.conj(eb) @ (b @ (A.svwf_table(*(D.Rff * kb[:, None]), 3, L)[:, :, 0] * D.Rff * np.exp(-1j * k * D.Rff))))
                out['Fz0'] = sext + Fr[2]                                                # total axial force at normal incidence
    mag = np.linalg.norm(out['Frec'], axis=2)
    out['psi_max'] = out['psi'][ths > 0].max(); out['psi_rms'] = np.sqrt(np.mean(out['psi'][ths > 0]**2))
    out['psi_dip_max'] = out['psi_dip'][ths > 0].max()
    out['rec_rel'] = mag / abs(out['Fz0'])                                               # recoil magnitude / F_z(0)
    out['at'] = at
    return out


# ---------------------------------------------------------------------------------------------------------------
# Recoil metrics on a 5-degree tilt grid:
#   e_rec    = max over tilt th in [0,90] and linear polarization chi of |F_rec,dip - F_rec,full| / |F_rec,full|
#   e_rec_pk = the same deviation normalised by the largest |F_rec,full| over tilt (per polarization)
#   psi_rms  = RMS over th in [0,85] and chi of the full-wave angle psi between the recoil and the particle axis
#              (90 deg excluded: there psi = 90 deg for any z-mirror-symmetric particle, by symmetry)
TH_GRID = np.arange(0, 91, 5.0); CHI_GRID = np.arange(0, 91, 15.0)

def quadrature(at):
    """Dipole-model off-axis factors (cheap screening, needs only a~ = [e_perp, e_par, m_perp, m_par]):
    psi_s(th) ~ atan(t_s tan th), psi_p(th) ~ atan(t_p tan th). Zero iff Re(a_e_perp a_m_par*) = 0 and Re(a_e_par a_m_perp*) = 0."""
    ep, ea, mp, ma = at; ax = np.real(ep * np.conj(mp))
    return dict(t_s=abs(np.real(ep * np.conj(ma))) / abs(ax), t_p=abs(np.real(ea * np.conj(mp))) / abs(ax), recoil_sign=np.sign(ax))

def recoil_metrics(T):
    r = recoil_scan(T, TH_GRID, CHI_GRID)
    F, Fd = r['Frec'], r['Frec_dip']; mag = np.linalg.norm(F, axis=2)
    err = np.linalg.norm(Fd - F, axis=2)
    use = TH_GRID < 90
    out = dict(psi_rms=float(np.sqrt(np.mean(r['psi'][use]**2))), psi_max60=float(r['psi'][TH_GRID <= 60].max()),
               psi_dip_rms=float(np.sqrt(np.mean(r['psi_dip'][use]**2))),
               e_rec=float((err / mag).max()), e_rec_lt90=float((err / mag)[use].max()),
               e_rec_pk=float((err / mag.max(0)[None, :]).max()),
               rec45=float(np.mean(mag[TH_GRID == 45]) / abs(r['Fz0'])), rec90=float(np.mean(mag[TH_GRID == 90]) / abs(r['Fz0'])),
               axial_recoil_sign=float(np.sign(np.mean(F[TH_GRID == 0][:, :, 2]))))
    out.update(quadrature(r['at'])); out['scan'] = r
    return out

def summary_rec(m):
    return ('psi_rms %.2f deg (dip %.2f) psi_max60 %.1f | e_rec %.3f (<90: %.3f, peak-norm %.3f) | t_s %.3f t_p %.3f | '
            'recoil45/Fz0 %.3f sign %+d') % (m['psi_rms'], m['psi_dip_rms'], m['psi_max60'], m['e_rec'], m['e_rec_lt90'],
            m['e_rec_pk'], m['t_s'], m['t_p'], m['rec45'], m['axial_recoil_sign'])


# ---------------------------------------------------------------------------------------------------------------
# Component of the recoil PERPENDICULAR to the particle axis ("radial", in the particle plane), normalised by one
# fixed scale per particle: the total axial force at normal incidence F_z(0) (so nothing blows up where forces are small).
#   f_rad_rms = RMS over tilt 0..90 deg (5-deg steps) and linear polarization chi 0..90 (15-deg steps) of |F_rec,perp| / F_z(0)
#   f_rad_max = max of the same.
def radial_metrics(T):
    m = recoil_metrics(T); r = m['scan']
    perp = np.linalg.norm(r['Frec'][:, :, :2], axis=2) / abs(r['Fz0'])
    perp_d = np.linalg.norm(r['Frec_dip'][:, :, :2], axis=2) / abs(r['Fz0'])
    m.update(f_rad_rms=float(np.sqrt(np.mean(perp**2))), f_rad_max=float(perp.max()),
             f_rad_dip_rms=float(np.sqrt(np.mean(perp_d**2))), f_rad=perp)
    return m

def summary_rad(m):
    return ('f_rad_rms %.4f max %.4f (dipole %.4f) | e_rec_pk %.3f | psi_rms %.1f | rec45 %.3f') % (
        m['f_rad_rms'], m['f_rad_max'], m['f_rad_dip_rms'], m['e_rec_pk'], m['psi_rms'], m['rec45'])
