"""Refractive index of crystalline silicon (Green & Keevers 1995, 300 K) and wavelength set-up.

Library module. Used for the paper: the table GK, n_si(lam) (linear interpolation of n, log-linear interpolation
of the absorption coefficient) and set_k(lam) (sets the wavenumber of alpha6x6). The function point() and the
command-line scans below (EBCM spectra of a generic disk) are not used for the paper.
alpha~ = (k^3/6 pi eps0) alpha_SI = (2k^3/3) alpha_Gauss = -i T_(l=1).
Reads/writes nothing when imported. Needs NumPy and smuthi (through alpha6x6 and tmq)."""
import numpy as np, sys, time
import alpha6x6 as A
from tmq import tmatrix, idx
# Green & Keevers 1995 (300 K): wavelength nm, alpha 1/cm, n
GK = np.array([[900,3.06e2,3.620],[950,1.57e2,3.592],[1000,6.40e1,3.570],[1010,5.11e1,3.566],[1020,3.99e1,3.563],
 [1030,3.02e1,3.560],[1040,2.26e1,3.557],[1050,1.63e1,3.554],[1060,1.11e1,3.551],[1070,8.0,3.548],[1080,6.2,3.546],
 [1090,4.7,3.544],[1100,3.5,3.541],[1110,2.7,3.539],[1120,2.0,3.537],[1130,1.5,3.534],[1140,1.0,3.532],[1150,0.68,3.530],
 [1160,0.42,3.528],[1170,0.22,3.526],[1180,0.065,3.524],[1190,0.036,3.522],[1200,0.022,3.520],[1250,1e-3,3.511],
 [1300,4.5e-5,3.504],[1350,1.7e-6,3.497],[1400,2e-7,3.491],[1450,3.2e-8,3.486]])
def n_si(lam):
    n = np.interp(lam, GK[:,0], GK[:,2]); a = np.exp(np.interp(lam, GK[:,0], np.log(GK[:,1])))
    return n + 1j*a*lam*1e-7/(4*np.pi)

def set_k(lam):
    A.k_nm = 2*np.pi/lam; A.k_si = A.k_nm/A.NM; A.omega = A.c0*A.k_si

def point(lam, rad=196.0, hgt=178.0, nrank=16, nint=300, lmax=6, full=True):
    set_k(lam)
    T = tmatrix(nrank, nint, lmax, n=n_si(lam), prec='dbl', rad=rad, hgt=hgt, lam=lam)
    at = {nm: -1j*T[idx(t,1,m,lmax), idx(t,1,m,lmax)] for nm,(t,m) in
          dict(e_in=(1,1), m_in=(0,1), e_ax=(1,0), m_ax=(0,0)).items()}
    if not full: return at
    # normal incidence k=+z, E=x : regular coefficients by projection, full-wave scattered field
    d = A.Disk.__new__(A.Disk); d.lmax = lmax; d.T = T
    d.gi = A.sphere_grid(500.0, 24, 48); d.Fi = A.svwf_table(*d.gi[:3], 1, lmax)
    Ef, E0, B0 = A.plane_wave([0,0,1],[1,0,0]); a = d.coeffs_from_field(Ef); b = T @ a
    l1 = np.zeros(b.size, bool); l1[[idx(t,1,m,lmax) for t in (0,1) for m in (-1,0,1)]] = True
    R = 1e7
    out = {}
    for tag, bb in (('full', b), ('dip', np.where(l1, b, 0))):
        Ef_ = d.field_from_coeffs(bb, 0., 0., R, nu=3)[:,0]*R*np.exp(-1j*A.k_nm*R)  # forward amplitude f(0)
        Eb_ = d.field_from_coeffs(bb, 0., 0., -R, nu=3)[:,0]*R*np.exp(-1j*A.k_nm*R) # backward amplitude f(pi)
        out[tag] = (Ef_, Eb_)
    sig_ext = 4*np.pi/A.k_nm*np.imag(out['full'][0][0])          # optical theorem, nm^2
    at.update(dict(fwd=np.abs(out['full'][0])**2, bwd=np.abs(out['full'][1])**2,
                   fwd_dip=np.abs(out['dip'][0])**2, bwd_dip=np.abs(out['dip'][1])**2, sig_ext=sig_ext))
    return at

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'lam':
        lams = np.arange(900, 1451, 5.0); rows = []
        for lam in lams:
            t0 = time.time(); r = point(lam)
            rows.append([lam, r['e_in'], r['m_in'], r['e_ax'], r['m_ax'], r['fwd'].sum(), r['bwd'].sum(),
                         r['fwd_dip'].sum(), r['bwd_dip'].sum(), r['sig_ext']])
            print('%.0f %.1fs e_in %s m_in %s B/F full %.3e dip %.3e' % (lam, time.time()-t0,
                  np.round(r['e_in'],4), np.round(r['m_in'],4), r['bwd'].sum()/r['fwd'].sum(),
                  r['bwd_dip'].sum()/r['fwd_dip'].sum()), flush=True)
            np.save('scan_lam.npy', np.array(rows, dtype=complex))
    elif mode == 'rad':
        rows = []
        for rad in np.arange(150, 261, 5.0):
            r = point(1064.0, rad=rad)
            rows.append([rad, r['e_in'], r['m_in'], r['e_ax'], r['m_ax'], r['fwd'].sum(), r['bwd'].sum(),
                         r['fwd_dip'].sum(), r['bwd_dip'].sum(), r['sig_ext']])
            print('r=%.0f e_in %s m_in %s B/F %.3e' % (rad, np.round(r['e_in'],4), np.round(r['m_in'],4),
                  r['bwd'].sum()/r['fwd'].sum()), flush=True)
            np.save('scan_rad.npy', np.array(rows, dtype=complex))
