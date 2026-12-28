"""Plane-wave cases, far-field quadrature and multipole bookkeeping at 1064 nm (l <= 5), shared by tmetrics.py,
recoil.py and compute_tmatrix_data.py through the module-level objects L, k, nsi, nb, order, gi, Fi, Rff, rh, W,
Fff, cases, C3 (built on import).

Library module. The function metrics() and the command-line scans below (EBCM scans of generic disks) are not
used for the paper. Reads/writes nothing when imported. Needs NumPy and smuthi (through alpha6x6 and tmq)."""
import numpy as np, sys, os, time, warnings; warnings.filterwarnings('ignore')
import alpha6x6 as A
from tmq import tmatrix, idx
from kerker_scan import n_si
L = 5; k = A.k_nm; nsi = n_si(1064.0)
nb = 2 * L * (L + 2)
order = np.zeros(nb, int); tau = np.zeros(nb, int); mm = np.zeros(nb, int)
for t in (0, 1):
    for l in range(1, L + 1):
        for m in range(-l, l + 1): j = idx(t, l, m, L); order[j], tau[j], mm[j] = l, t, m
gi = A.sphere_grid(500.0, 24, 48); Fi = A.svwf_table(*gi[:3], 1, L)
Rff = 1e8; x, w = np.polynomial.legendre.leggauss(16); th = np.arccos(x); ph = np.arange(32) * 2 * np.pi / 32
TH, PH = np.meshgrid(th, ph, indexing='ij'); W = np.outer(w, np.full(32, 2 * np.pi / 32)).ravel()
rh = np.vstack([np.sin(TH).ravel() * np.cos(PH).ravel(), np.sin(TH).ravel() * np.sin(PH).ravel(), np.cos(TH).ravel()])
Fff = A.svwf_table(*(Rff * rh), 3, L) * (Rff * np.exp(-1j * k * Rff))
def Ry(t):
    c, s = np.cos(t), np.sin(t); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
cases = []
for thd in np.arange(0, 91, 10.0):
    R = Ry(np.radians(thd)); kb = R.T @ np.array([0, 0, 1.0])
    for pol, el in (('s', np.array([0, 1.0, 0])), ('p', np.array([1.0, 0, 0]))):
        eb = R.T @ el
        Ef = lambda X, Y, Z: eb[:, None] * np.exp(1j * k * (kb @ np.vstack([X, Y, Z])))[None, :]
        a = A.project(Fi, gi[3], Ef(*gi[:3]))
        ffw = A.svwf_table(*(Rff * kb[:, None]), 3, L)[:, :, 0] * Rff * np.exp(-1j * k * Rff)
        fbw = A.svwf_table(*(-Rff * kb[:, None]), 3, L)[:, :, 0] * Rff * np.exp(-1j * k * Rff)
        cases.append(dict(th=thd, pol=pol, R=R, kb=kb, eb=eb, a=a, ffw=ffw, fbw=fbw))
C3 = 1.5 / k**3

SHAPE = 'dbl'
def metrics(rad, hgt, nrank=16, nint=300):
    T = tmatrix(nrank, nint, L, n=nsi, prec=SHAPE, rad=rad, hgt=hgt, lam=1064.0)
    g = lambda t, m: -1j * T[idx(t, 1, m, L), idx(t, 1, m, L)]
    at = np.array([g(1, 1), g(1, 0), g(0, 1), g(0, 0)])                     # e_in, e_ax, m_in, m_ax
    a6 = C3 * np.array([at[0], at[0], at[1], at[2], at[2], at[3]])
    Ff, Fd, Ef, Ed, BF, phi = [], [], [], [], None, None
    for c in cases:
        b = T @ c['a']; f = np.einsum('n,nip->ip', b, Fff); ds = np.sum(np.abs(f)**2, 0)
        sext = 4 * np.pi / k * np.imag(np.conj(c['eb']) @ (b @ c['ffw']))
        Ff.append(c['R'] @ (sext * c['kb'] - (rh * ds) @ W)); Ef.append(sext)
        E = c['eb']; B = np.cross(c['kb'], E); p = a6[:3] * E; m = a6[3:] * B
        ext = np.imag(p @ np.conj(E) + m @ np.conj(B))
        Fd.append(c['R'] @ (4*np.pi*k*ext*c['kb'] - (8*np.pi*k**4/3)*np.real(np.cross(p, np.conj(m))))); Ed.append(4*np.pi*k*ext)
        if c['th'] == 0 and c['pol'] == 's':
            BF = np.sum(np.abs(b @ c['fbw'])**2) / np.sum(np.abs(b @ c['ffw'])**2)
            phi = np.sum(np.abs(b[order >= 2])**2) / np.sum(np.abs(b)**2)
    Ff, Fd, Ef, Ed = map(np.array, (Ff, Fd, Ef, Ed))
    th = np.array([c['th'] for c in cases]); mid = (th >= 20) & (th <= 70)
    e_lat = np.mean(np.abs(Fd[mid, 0] - Ff[mid, 0]) / np.abs(Ff[mid, 0]))
    e_lat_abs = np.max(np.abs(Fd[:, 0] - Ff[:, 0])) / Ff[0, 2]                 # worst lateral error / axial force at normal incidence
    e_vec = np.max(np.linalg.norm(Fd - Ff, axis=1) / np.linalg.norm(Ff, axis=1))  # worst force-vector error
    e_fz = np.sqrt(np.mean(((Fd[:, 2] - Ff[:, 2]) / Ff[:, 2])**2))
    e_ext = np.sqrt(np.mean(((Ed - Ef) / Ef)**2))
    c12 = max(abs(T[idx(1, 1, 1, L), idx(0, 2, 1, L)]), abs(T[idx(0, 1, 1, L), idx(1, 2, 1, L)]))
    c13 = max(abs(T[idx(1, 1, 1, L), idx(1, 3, 1, L)]), abs(T[idx(0, 1, 1, L), idx(0, 3, 1, L)]))
    kerk = abs(at[0] - at[2]) / abs(at[0] + at[2]); dphi = np.degrees(np.angle(at[2] / at[0]))
    return dict(r=rad, h=hgt, at=at, kerker=kerk, dphi=dphi, BF=BF, phi=phi, e_lat=e_lat, e_fz=e_fz, e_ext=e_ext,
                c12=c12, c13=c13, Fz0=Ff[0, 2], ext0=Ef[0], Fx45=Ff[np.where((th == 40) | (th == 50))[0], 0].mean(),
                e_lat_abs=e_lat_abs, e_vec=e_vec, lat_eff=np.max(np.abs(Ff[:, 0])) / Ff[0, 2], Ff=Ff, Fd=Fd, Ef=Ef, Ed=Ed)

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'test':
        t0 = time.time(); m = metrics(201.2, 173.3); print('%.1fs' % (time.time() - t0), {k_: (np.round(v, 4) if not isinstance(v, float) else round(v, 4)) for k_, v in m.items()})
    elif mode in ('kerker', 'kerker_sph'):
        if mode == 'kerker_sph': SHAPE = 'sph'
        # exact Kerker points (phase of a_m/a_e = 0, in-plane) along r for each h; metrics there
        out = []
        hs = np.arange(100, 261, 5.0) if SHAPE == 'dbl' else np.arange(140, 271, 10.0)
        for h in hs:
            rs = np.arange(90, 311, 5.0) if SHAPE == 'dbl' else np.arange(max(100, h/2), 321, 5.0); ph = []
            for r in rs:
                T = tmatrix(16, 300, L, n=nsi, prec=SHAPE, rad=r, hgt=h, lam=1064.0)
                ph.append(np.degrees(np.angle(T[idx(0, 1, 1, L), idx(0, 1, 1, L)] / T[idx(1, 1, 1, L), idx(1, 1, 1, L)])))
            ph = np.array(ph)
            for i in range(len(rs) - 1):
                if np.sign(ph[i]) != np.sign(ph[i + 1]) and abs(ph[i] - ph[i + 1]) < 90:
                    lo, hi, flo = rs[i], rs[i + 1], ph[i]
                    for _ in range(8):                                    # bisection on the phase difference
                        mid = 0.5 * (lo + hi); T = tmatrix(16, 300, L, n=nsi, prec=SHAPE, rad=mid, hgt=h, lam=1064.0)
                        fm = np.degrees(np.angle(T[idx(0, 1, 1, L), idx(0, 1, 1, L)] / T[idx(1, 1, 1, L), idx(1, 1, 1, L)]))
                        if np.sign(fm) == np.sign(flo): lo, flo = mid, fm
                        else: hi = mid
                    m_ = metrics(round(0.5 * (lo + hi), 2), h); out.append(m_)
                    print('h=%.0f r_K=%.2f |ae|=%.3f mag %.3f e_vec %.3f e_lat_abs %.3f lat_eff %.3f e_ext %.3f BF %.1e' % (h, m_['r'], abs(m_['at'][0]), abs(m_['at'][2] / m_['at'][0]), m_['e_vec'], m_['e_lat_abs'], m_['lat_eff'], m_['e_ext'], m_['BF']), flush=True)
            np.save('kerker_curve.npy' if SHAPE == 'dbl' else 'kerker_curve_sph.npy', out, allow_pickle=True)
    elif mode == 'grid':
        out = []
        for h in np.arange(60, 261, 10.0):
            for r in np.arange(100, 301, 10.0):
                try: out.append(metrics(r, h))
                except Exception as e: print('fail', r, h, e, flush=True); continue
                np.save('dipolarity_grid.npy', out, allow_pickle=True)
            print('h=%.0f done' % h, flush=True)
