"""T-matrix data of the thruster: Si cylinder r = 165.485 nm, h = 204.986 nm, vacuum, lambda0 = 1064 nm.

Produces: the data behind Table 1 of the paper and Supplementary Notes 1 and 2 -- the reference T-matrix and the
          dipole polarizabilities at 1064 nm for the three accuracy settings, the EBCM (NFM-DS) comparison at ranks
          16-28, symmetry / unitarity / passivity checks, the spectrum 900-1300 nm (setting 'fast', l <= 4), and
          the tilt x polarization scans of extinction, force and recoil force (full wave vs dipole model).
Reads:    nothing.
Writes:   ../Data/si_data.npz, ../Data/si_data.json
Run:      python compute_tmatrix_data.py [nproc]      (from any folder; a few CPU-minutes)
Needs:    NGSolve/Netgen 6.2.2608, smuthi 2.2.4 (Python part), NumPy, SciPy; the NFM-DS executables built by
          build_nfmds.sh for the EBCM comparison (if they are missing, that comparison is skipped and recorded
          as an error string in the json).
Conventions: exp(-i w t); Gaussian units; smuthi T-matrix normalisation (sphere: T = -a_l (tau=1), -b_l (tau=0));
a~ = -i T(l=1 diagonal) = (2k^3/3) alpha_Gauss. Lab: beam +z; axis n = cos(th) z + sin(th) x; E = cos(chi) x + sin(chi) y;
B = k x E (TEM). Forces in units of (I0/c) nm^2 (|E0| = 1), cross sections in nm^2.
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[v] = '1'
import sys, json, time, numpy as np, multiprocessing as mp, warnings
from pathlib import Path
warnings.filterwarnings('ignore')
DATA = Path(__file__).resolve().parent.parent / 'Data'
R_CYL, H_CYL = 165.48530273437495, 204.98613281250005
LAMS = np.arange(900.0, 1300.01, 5.0)
TH = np.arange(0.0, 90.001, 1.0); CHI = np.arange(0.0, 90.001, 15.0)
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 8

def Ry(t):
    c, s = np.cos(t), np.sin(t); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

# ------------------------------------------------------------------ spectrum (one wavelength per task)
def spectrum_point(lam):
    import bor_tmatrix as B, alpha6x6 as A, kerker_scan as K
    from tmq import idx
    L = 4
    K.set_k(lam); k = A.k_nm
    n = K.n_si(lam)
    T = B.tmatrix_bor(B.cylinder(R_CYL, H_CYL), L=L, lam=lam, n=n, setting='fast', nthreads=1)
    g = lambda t, m: -1j * T[idx(t, 1, m, L), idx(t, 1, m, L)]
    at = np.array([g(1, 1), g(1, 0), g(0, 1), g(0, 0)])
    gi = A.sphere_grid(500.0, 24, 48); Fi = A.svwf_table(*gi[:3], 1, L)
    Ef = lambda X, Y, Z: np.array([1.0, 0, 0])[:, None] * np.exp(1j * k * Z)[None, :]
    a = A.project(Fi, gi[3], Ef(*gi[:3])); b = T @ a
    Rff = 1e8; x, w = np.polynomial.legendre.leggauss(24); th = np.arccos(x); ph = np.arange(48) * 2 * np.pi / 48
    THm, PHm = np.meshgrid(th, ph, indexing='ij'); W = np.outer(w, np.full(48, 2 * np.pi / 48)).ravel()
    rh = np.vstack([np.sin(THm).ravel() * np.cos(PHm).ravel(), np.sin(THm).ravel() * np.sin(PHm).ravel(), np.cos(THm).ravel()])
    Fff = A.svwf_table(*(Rff * rh), 3, L) * (Rff * np.exp(-1j * k * Rff))
    nb = len(b); tau = np.zeros(nb, int); ll = np.zeros(nb, int)
    for t in (0, 1):
        for l in range(1, L + 1):
            for m in range(-l, l + 1): j = idx(t, l, m, L); tau[j], ll[j] = t, l
    parts = {}
    for t, lab in ((1, 'E'), (0, 'M')):
        for l in range(1, L + 1):
            sel = (tau == t) & (ll == l)
            f = np.einsum('n,nip->ip', np.where(sel, b, 0), Fff)
            parts['%s%d' % (lab, l)] = float(np.sum(np.abs(f)**2, 0) @ W)
    f = np.einsum('n,nip->ip', b, Fff); sca = float(np.sum(np.abs(f)**2, 0) @ W)
    ffw = A.svwf_table(np.zeros(1), np.zeros(1), np.array([Rff]), 3, L)[:, :, 0] * Rff * np.exp(-1j * k * Rff)
    ext = float(4 * np.pi / k * np.imag(np.array([1.0, 0, 0]) @ (b @ ffw)))
    fbw = A.svwf_table(np.zeros(1), np.zeros(1), np.array([-Rff]), 3, L)[:, :, 0] * Rff * np.exp(-1j * k * Rff)
    BF = float(np.sum(np.abs(b @ fbw)**2) / np.sum(np.abs(b @ ffw)**2))
    return dict(lam=lam, n=[n.real, n.imag], at=at, sca=sca, ext=ext, BF=BF, parts=parts)

# ------------------------------------------------------------------ 1064 nm: convergence, tilt scans, multipoles
def main_1064():
    import bor_tmatrix as B, tmetrics as TM, recoil as RC, alpha6x6 as A
    from tmq import tmatrix, idx
    D = TM.D; k = D.k; L = D.L
    out = {}
    Ts = {}
    for s in ('fast', 'accurate', 'reference'):
        t0 = time.time(); Ts[s] = B.tmatrix_bor(B.cylinder(R_CYL, H_CYL), setting=s, nthreads=1); out['time_' + s] = time.time() - t0
    T = Ts['reference']
    g = lambda TT, t, m: -1j * TT[idx(t, 1, m, L), idx(t, 1, m, L)]
    for s, TT in Ts.items():
        out['at_' + s] = np.array([g(TT, 1, 1), g(TT, 1, 0), g(TT, 0, 1), g(TT, 0, 0)])
        out['dT_' + s] = float(np.abs(TT - T).max())
    # NFM-DS (EBCM) comparison
    for nr in (16, 20, 24, 28):
        try:
            Te = tmatrix(nr, 400, L, n=D.nsi, prec='dbl', rad=R_CYL, hgt=H_CYL, lam=1064.0)
            out['at_ebcm%d' % nr] = np.array([g(Te, 1, 1), g(Te, 1, 0), g(Te, 0, 1), g(Te, 0, 0)])
            out['dT_ebcm%d' % nr] = float(np.abs(Te - T).max())
        except Exception as e:
            out['ebcm_err%d' % nr] = str(e)
    at = out['at_reference']
    # structure of the 6x6 dipole block (exact D_inf_h structure check)
    l1 = [idx(t, 1, m, L) for t in (1, 0) for m in (-1, 0, 1)]
    blk = T[np.ix_(l1, l1)]
    out['l1_offdiag_max'] = float(np.abs(blk - np.diag(np.diag(blk))).max()); out['l1_diag_max'] = float(np.abs(np.diag(blk)).max())
    S = np.eye(T.shape[0]) + 2 * T; out['unitarity'] = float(np.abs(S.conj().T @ S - np.eye(T.shape[0])).max())
    Tl = B.tmatrix_bor(B.cylinder(R_CYL, H_CYL), setting='reference', nthreads=1, n=complex(D.nsi.real, 0))
    Sl = np.eye(T.shape[0]) + 2 * Tl; out['unitarity_lossless'] = float(np.abs(Sl.conj().T @ Sl - np.eye(T.shape[0])).max())
    out['passivity'] = np.imag(1 / at)
    m = TM.metrics_T(T); rm = RC.radial_metrics(T)
    for key in ('kerker', 'dphi', 'BF', 'phi', 'c12', 'c13', 'e_vec'):
        out['m_' + key] = float(m[key])
    for key in ('f_rad_rms', 'f_rad_max', 'f_rad_dip_rms', 'e_rec_pk', 'psi_rms', 'rec45', 'rec90', 't_s', 't_p'):
        out['r_' + key] = float(rm[key])
    # all l>=2 couplings to l=1 (largest entries)
    nb = T.shape[0]; lab = {}
    for t in (0, 1):
        for l in range(1, L + 1):
            for mm in range(-l, l + 1): lab[idx(t, l, mm, L)] = (t, l, mm)
    cpl = []
    for i in l1:
        for j in range(nb):
            if lab[j][1] >= 2 and abs(T[i, j]) > 1e-3: cpl.append((lab[i], lab[j], abs(T[i, j])))
    cpl.sort(key=lambda c: -c[2]); out['couplings'] = [[list(a), list(b), c] for a, b, c in cpl[:12]]
    # tilt scans: full wave vs dipole model (extinction, total force, recoil) on TH x CHI
    a6 = D.C3 * np.array([at[0], at[0], at[1], at[2], at[2], at[3]])
    nT, nC = len(TH), len(CHI)
    ext = np.zeros((nT, nC)); extd = np.zeros((nT, nC)); F = np.zeros((nT, nC, 3)); Fd = np.zeros((nT, nC, 3))
    Fr = np.zeros((nT, nC, 3)); Frd = np.zeros((nT, nC, 3)); phi = np.zeros((nT, nC))
    for i, th in enumerate(TH):
        R = Ry(np.radians(th)); kb = R.T @ np.array([0, 0, 1.0])
        ffw = A.svwf_table(*(D.Rff * kb[:, None]), 3, L)[:, :, 0] * D.Rff * np.exp(-1j * k * D.Rff)
        for j, chi in enumerate(CHI):
            el = np.array([np.cos(np.radians(chi)), np.sin(np.radians(chi)), 0.0]); eb = R.T @ el
            Ef = lambda X, Y, Z: eb[:, None] * np.exp(1j * k * (kb @ np.vstack([X, Y, Z])))[None, :]
            a = A.project(D.Fi, D.gi[3], Ef(*D.gi[:3])); b = T @ a
            f = np.einsum('n,nip->ip', b, D.Fff); ds = np.sum(np.abs(f)**2, 0)
            sext = 4 * np.pi / k * np.imag(np.conj(eb) @ (b @ ffw))
            rec = -(D.rh * ds) @ D.W
            Eb = eb; Bb = np.cross(kb, Eb); p = a6[:3] * Eb; mg = a6[3:] * Bb
            se_d = 4 * np.pi * k * np.imag(p @ np.conj(Eb) + mg @ np.conj(Bb))
            rec_d = -(8 * np.pi * k**4 / 3) * np.real(np.cross(p, np.conj(mg)))
            ext[i, j], extd[i, j] = sext, se_d
            F[i, j] = R @ (sext * kb + rec); Fd[i, j] = R @ (se_d * kb + rec_d)       # lab frame
            Fr[i, j] = rec; Frd[i, j] = rec_d                                        # body frame (axis = z)
            phi[i, j] = np.sum(np.abs(b[D.order >= 2])**2) / np.sum(np.abs(b)**2)
    out.update(TH=TH, CHI=CHI, ext=ext, ext_d=extd, F=F, F_d=Fd, Frec_body=Fr, Frec_body_d=Frd, phi_scan=phi)
    # peak-normalised dipole-model errors: err(th) = |X_d - X| / max_th |X| (per chi); worst and rms over th, chi
    def pkerr(X, Xd, vec=False):
        dif = np.linalg.norm(Xd - X, axis=-1) if vec else np.abs(Xd - X)
        mag = np.linalg.norm(X, axis=-1) if vec else np.abs(X)
        e = dif / mag.max(0)[None, :]
        return e, float(e.max()), float(np.sqrt(np.mean(e**2)))
    errs = {}
    for name, X, Xd, vec in (('extinction', ext, extd, False), ('force_along_beam', F[..., 2], Fd[..., 2], False),
                             ('force_across_beam', F[..., 0], Fd[..., 0], False), ('total_force', F, Fd, True),
                             ('recoil_force', Fr, Frd, True)):
        e, wst, rms = pkerr(X, Xd, vec); errs[name] = dict(worst=wst, rms=rms); out['err_' + name] = e
    out['errs'] = errs
    Fz0 = F[0, 0, 2]; out['Fz0'] = Fz0
    out['side'] = np.linalg.norm(Fr[..., :2], axis=-1) / Fz0; out['side_d'] = np.linalg.norm(Frd[..., :2], axis=-1) / Fz0
    out['T_reference'] = T
    return out

if __name__ == '__main__':
    t0 = time.time()
    with mp.get_context('spawn').Pool(NPROC) as pool:
        spec = pool.map(spectrum_point, LAMS)
    res = main_1064()          # in the parent process: its alpha6x6 wavenumber was never changed by set_k
    sp = dict(lam=np.array([s['lam'] for s in spec]), at=np.array([s['at'] for s in spec]),
              sca=np.array([s['sca'] for s in spec]), ext=np.array([s['ext'] for s in spec]), BF=np.array([s['BF'] for s in spec]),
              n=np.array([s['n'] for s in spec]))
    for key in spec[0]['parts']:
        sp['part_' + key] = np.array([s['parts'][key] for s in spec])
    np.savez(DATA / 'si_data.npz', **{('spec_' + k): v for k, v in sp.items()},
             **{k: v for k, v in res.items() if isinstance(v, np.ndarray)})
    js = {k: (v.tolist() if isinstance(v, np.ndarray) and v.dtype != complex else
              [[z.real, z.imag] for z in v] if isinstance(v, np.ndarray) else v)
          for k, v in res.items() if not (isinstance(v, np.ndarray) and v.ndim > 1)}
    json.dump(js, open(DATA / 'si_data.json', 'w', newline='\n'), indent=1, default=str)
    print('done %.0f s' % (time.time() - t0))
