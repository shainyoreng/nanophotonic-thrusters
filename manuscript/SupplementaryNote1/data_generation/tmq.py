"""T-matrix indexing in the smuthi convention and a wrapper of the NFM-DS axisymmetric null-field (EBCM) solver.

Library module. idx(tau, l, m, lmax) is used everywhere; tmatrix(...) (EBCM T-matrix of a cylinder) is used only
for the EBCM cross-check (compute_tmatrix_data.py, ebcm_convergence.py) and needs the NFM-DS executables built
by build_nfmds.sh (folder given by the environment variable NFMDS_BIN, default ./build; scratch folder NFMDS_WORK,
default ./work). The module-level defaults LAM, RAD, HGT, N_SI are placeholders that every call for the paper
overrides. Needs NumPy and smuthi.
"""
import numpy as np, subprocess, os, warnings
warnings.filterwarnings('ignore')
import smuthi.linearsystem.tmatrix.nfmds.indexconverter as nfic
import smuthi.fields as flds
LAM=1064.0; RAD=196.0; HGT=178.0
N_SI=3.550+8.4e-5j
HERE=os.path.dirname(os.path.abspath(__file__))
BDIR=os.environ.get('NFMDS_BIN', os.path.join(HERE,'build'))
WORK=os.environ.get('NFMDS_WORK', os.path.join(HERE,'work'))
BIN={'quad':BDIR+'/taxsym_quad','dbl':BDIR+'/taxsym_dbl','ds':BDIR+'/taxsym_dbl','dsr':BDIR+'/taxsym_dbl','sph':BDIR+'/taxsym_sph'}
def tmatrix(nrank, nint, lmax, n=N_SI, prec='quad', rad=RAD, hgt=HGT, lam=LAM, cache=True, ezr=0.95):
    """T-matrix in smuthi convention (l <= lmax). NFM-DS raw output is converted and cached compactly (l <= 10)."""
    import hashlib
    LST = 10
    key='%s_%d_%d_%.8f_%.4e_%.4f_%.4f_%.4f'%(prec,nrank,nint,n.real,n.imag,rad,hgt,lam)+('_%.3f'%ezr if prec in ('ds','dsr') else '')
    h = hashlib.md5(key.encode()).hexdigest()[:16]
    for dd in ('tcache','run','TMATFILES'): os.makedirs(os.path.join(WORK,dd),exist_ok=True)
    fnp=os.path.join(WORK,'tcache',h+'.npy')
    if not (cache and os.path.exists(fnp)):
        fn=os.path.join('..','tcache',h+'.txt')   # relative: driver accepts <= 80 characters
        inp='%d %d %.10f %.10e %.10f %.10f %.10f\n%s\n'%(nrank,nint,n.real,n.imag,lam,hgt/2,rad,fn)
        if prec in ('dbl','quad','sph'): inp+='0 1 0.95\n'
        if prec=='ds': inp+='1 1 %.4f\n'%ezr
        if prec=='dsr': inp+='1 0 %.4f\n'%ezr
        run=os.path.join(WORK,'run')
        subprocess.run([BIN[prec]],input=inp.encode(),cwd=run,check=True,stdout=subprocess.DEVNULL)
        fn=os.path.join(run,fn); d=np.loadtxt(fn,skiprows=1)
        N=int(round(np.sqrt(len(d)))); assert N*N==len(d), 'truncated NFM-DS output'
        b=(d[:,0]+1j*d[:,1]).reshape(N,N)
        np.save(fnp, nfic.nfmds_to_smuthi_matrix(b, l_max=LST, m_max=LST)); os.remove(fn)
    T10=np.load(fnp)
    if lmax==LST: return T10
    sel=[flds.multi_to_single_index(t,l,m,LST,LST) for t in (0,1) for l in range(1,lmax+1) for m in range(-l,l+1)]
    dst=[flds.multi_to_single_index(t,l,m,lmax,lmax) for t in (0,1) for l in range(1,lmax+1) for m in range(-l,l+1)]
    T=np.zeros((len(sel),len(sel)),complex); T[np.ix_(dst,dst)]=T10[np.ix_(sel,sel)]
    return T
def idx(tau,l,m,lmax): return flds.multi_to_single_index(tau,l,m,lmax,lmax)
