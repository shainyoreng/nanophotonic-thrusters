"""Recoil of the Norder et al. unit cell over the sphere of incidence (Fig. 1c) -- FFT discrete-dipole solver.

Norder et al., Nat. Commun. 16, 2753 (2025).  Cell: Si3N4 membrane, n = 2.0, 200 nm thick, 3.0 x 3.0 um,
holes from norder_cell_mask_100x100.csv (30 nm pixels, 1 = Si3N4, row 0 = the y = 3 um edge), pixel edges
smoothed (bilinear x3 + Gaussian, as in the drawing of the cell in Fig. 1c); lambda = 1550 nm in vacuum;
isolated cell.
Method: discrete dipoles on a cubic grid of spacing d, LDR polarisability, FFT interaction, bicgstab,
Gaussian units, e^{-i w t}; recoil sigma_rec = -int |f|^2 n dOmega from the far field on a Gauss-Legendre
grid sized for k R ~ 9.  Polarisations: the two helicities (an orthogonal pair).  Upper hemisphere only: the
membrane is symmetric through its mid-plane.  The thickness is exactly 200/d layers for d = 25 and 20 nm,
the two grids of the paper.  Uses numpy and scipy only; one process per incidence direction.

Run:    python norder_dda_recoil.py D_NM NWORKERS OUT.txt MASK.csv      (run_dda_jobs.sh)
Reads:  MASK.csv = ../Data/norder_cell_mask_100x100.csv
Writes: OUT.txt, one RESULT line per solve appended (format: ../README.md), then a DONE line
"""
import os
import sys
import time
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import ndimage
from scipy.sparse.linalg import LinearOperator, bicgstab

LAM, N_MEM, T = 1550.0, 2.0, 200.0
ALPHAS = np.arange(0, 91, 5.0)
PHIS = [0, 45, 90, 135, 180, 225, 270, 315]
G = {}


def init(d, mask_path):
    k = 2 * np.pi / LAM
    m = np.loadtxt(mask_path, delimiter=",")[::-1]            # row 0 -> y = 0
    s = ndimage.gaussian_filter(ndimage.zoom(m, 3, order=1), 1.6)   # 10 nm grid, smoothed edges
    n = int(round(3000 / d)); nz = int(round(T / d))
    c = (np.arange(n) + 0.5) * d
    # sample the smoothed field at the dipole centres (10 nm grid: index = coord/10 - 0.5)
    XI, YI = np.meshgrid(c / 10 - 0.5, c / 10 - 0.5, indexing="ij")
    occ2 = ndimage.map_coordinates(s.T, [XI, YI], order=1, mode="nearest") > 0.5   # s.T: [x, y]
    inside = np.repeat(occ2[:, :, None], nz, axis=2)
    cz = -T / 2 + (np.arange(nz) + 0.5) * d
    X, Y, Z = np.meshgrid(c - 1500, c - 1500, cz, indexing="ij")
    pos = np.c_[X[inside], Y[inside], Z[inside]]
    gx = np.fft.fftfreq(2 * n, 1 / (2 * n)) * d; gz = np.fft.fftfreq(2 * nz, 1 / (2 * nz)) * d
    GX, GY, GZ = np.meshgrid(gx, gx, gz, indexing="ij")
    R = np.sqrt(GX ** 2 + GY ** 2 + GZ ** 2); R[0, 0, 0] = 1.0
    nv = [GX / R, GY / R, GZ / R]
    kr = k * R; e = np.exp(1j * kr) / R ** 3
    Gh = {}
    for i in range(3):
        for j in range(i, 3):
            dij = 1.0 if i == j else 0.0
            g = e * (kr ** 2 * (dij - nv[i] * nv[j]) + (1 - 1j * kr) * (3 * nv[i] * nv[j] - dij))
            g[0, 0, 0] = 0.0
            Gh[(i, j)] = np.fft.fftn(g)
    xg, wg = np.polynomial.legendre.leggauss(40)
    ph = np.arange(80) * 2 * np.pi / 80
    CT, PH = np.meshgrid(xg, ph, indexing="ij"); ST = np.sqrt(1 - CT ** 2)
    dirs = np.c_[(ST * np.cos(PH)).ravel(), (ST * np.sin(PH)).ravel(), CT.ravel()]
    w = np.repeat(wg, len(ph)) * 2 * np.pi / len(ph)
    G.update(d=d, k=k, shape=(n, n, nz), inside=inside, pos=pos, N=len(pos), Gh=Gh, dirs=dirs, w=w)


def ldr_alpha(d, m, k, S):
    a_cm = 3 * d ** 3 / (4 * np.pi) * (m ** 2 - 1) / (m ** 2 + 2)
    b1, b2, b3 = -1.8915316, 0.1648469, -1.7700004
    return a_cm / (1 + (a_cm / d ** 3) * ((b1 + m ** 2 * b2 + m ** 2 * b3 * S) * (k * d) ** 2 - 2j / 3 * (k * d) ** 3))


def solve(task):
    a, f, hel = task
    k, d, N = G["k"], G["d"], G["N"]
    nx, ny, nz = G["shape"]; ins = G["inside"]; Gh = G["Gh"]
    ar, fr = np.radians(a), np.radians(f)
    kh = np.array([np.sin(ar) * np.cos(fr), np.sin(ar) * np.sin(fr), np.cos(ar)])
    p_ = np.array([np.cos(ar) * np.cos(fr), np.cos(ar) * np.sin(fr), -np.sin(ar)])
    s_ = np.array([-np.sin(fr), np.cos(fr), 0.0])
    eh = (p_ - 1j * hel * s_) / np.sqrt(2)
    alpha = ldr_alpha(d, N_MEM, k, float(np.sum(kh ** 2 * np.abs(eh) ** 2)))
    big = np.zeros((2 * nx, 2 * ny, 2 * nz), complex)

    def mv(P):
        P = P.reshape(3, N)
        F = []
        for c in range(3):
            big[:] = 0; big[:nx, :ny, :nz][ins] = P[c]; F.append(np.fft.fftn(big))
        out = np.empty((3, N), complex)
        for i in range(3):
            acc = sum(Gh[(min(i, j), max(i, j))] * F[j] for j in range(3))
            out[i] = np.fft.ifftn(acc)[:nx, :ny, :nz][ins]
        return (P / alpha - out).ravel()

    A = LinearOperator((3 * N, 3 * N), matvec=mv, dtype=complex)
    Einc = (eh[:, None] * np.exp(1j * k * G["pos"] @ kh)[None, :]).ravel()
    it = [0]; t0 = time.time()
    P, info = bicgstab(A, Einc, x0=alpha * Einc, rtol=1e-5, maxiter=20000,
                       callback=lambda x: it.__setitem__(0, it[0] + 1))
    res = np.linalg.norm(mv(P) - Einc) / np.linalg.norm(Einc)
    P = P.reshape(3, N)
    n_ = G["dirs"]; S = np.zeros((len(n_), 3), complex)
    for c0 in range(0, N, 8000):                               # far field, in chunks of dipoles
        ph = np.exp(-1j * k * n_ @ G["pos"][c0:c0 + 8000].T)
        S += ph @ P[:, c0:c0 + 8000].T
    f_ = k ** 2 * (S - n_ * np.sum(n_ * S, axis=1)[:, None])
    dsig = np.sum(np.abs(f_) ** 2, axis=1)
    sig_sca = float(G["w"] @ dsig)
    sig_rec = -(G["w"] * dsig) @ n_
    sig_ext = float(4 * np.pi * k * np.imag(np.sum(np.conj(Einc) * P.ravel())))
    return (f"RESULT N/norder/dda1550/d{d:g} 1550 {a:g} {f:g} {hel} nan nan nan {sig_rec[0]:.10g} "
            f"{sig_rec[1]:.10g} {sig_rec[2]:.10g} {sig_sca:.10g} {sig_ext - sig_sca:.10g} "
            f"{time.time() - t0:.1f} it={it[0]} info={info} res={res:.1e} N={N} ext_minus_sca_rel={(sig_ext - sig_sca) / sig_ext:.1e}")


def main():
    d, nw, out, mask = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    tasks = [(a, f, h) for a in ALPHAS for f in PHIS if not (a == 0 and f != 0) for h in (1, -1)]
    if len(sys.argv) > 5:
        tasks = tasks[: int(sys.argv[5])]
    with Pool(nw, initializer=init, initargs=(d, mask)) as pool, open(out, "a", newline="\n") as fh:
        for line in pool.imap_unordered(solve, tasks):
            fh.write(line + "\n"); fh.flush()
    with open(out, "a", newline="\n") as fh:
        fh.write(f"DONE norder d={d:g} tasks={len(tasks)}\n")


if __name__ == "__main__":
    main()
