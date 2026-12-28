"""Recoil of the Decker et al. unit cell over the sphere of incidence (Fig. 1c) -- FFT discrete-dipole solver.

Decker et al., Adv. Opt. Mater. 3, 813 (2015).  Cell: Si disk (n = 3.5), diameter 484 nm, 220 nm tall, in
n = 1.66; lambda = 1330 nm; isolated cell, lossless.
POL = x | y: linear polarization (E along the projection of that axis normal to k; at k along the axis,
the p and s waves separately, labelled +-2); omitted: the two helicities (+-1).  The value of Fig. 1c is for
POL = x.

Method: discrete dipoles on a cubic grid, LDR polarisability, FFT interaction, GMRES(300), Gaussian units,
e^{-i w t}, host index folded into k and the relative index.  Grid of spacing d inside the cell (the 220 nm
thickness is an exact number of layers for d = 11 and 22/3 nm, the two grids of the paper), with the
volume correction (spacing rescaled so N d^3 equals the exact volume).  Recoil
sigma_rec = -int |f|^2 n dOmega from the far field.  Directions: polar 0-90 deg (5 deg) and the azimuths
the cell's mirror symmetries leave independent.  Uses numpy and scipy only; one process per direction.

Run:    python cell_dda_recoil.py decker D_NM NWORKERS OUT.txt [N_TASKS] [POL]     (run_dda_jobs.sh;
        N_TASKS = 0: all directions)
Reads:  nothing
Writes: OUT.txt, one RESULT line per solve appended (format: ../README.md), then a DONE line
"""
import os
import sys
import time
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

T = 220.0


CELLS = {   # in-plane shape (solid), half-extent for the grid, lambda, material index, host index, azimuths
    "decker": dict(shape=lambda x, y: x ** 2 + y ** 2 <= 242.0 ** 2, half=(242, 242),
                   lam=1330.0, n=3.5, host=1.66, phis=[0], phis_lin=[0, 45, 90]),
}
ALPHAS = np.arange(0, 91, 5.0)
G = {}


def exact_area(cell):
    hx, hy = CELLS[cell]["half"]
    x = np.arange(-hx, hx, 0.25) + 0.125; y = np.arange(-hy, hy, 0.25) + 0.125
    X, Y = np.meshgrid(x, y, indexing="ij")
    return CELLS[cell]["shape"](X, Y).sum() * 0.25 ** 2


def init(cell, d, pol=None):
    C = CELLS[cell]
    G["pol"] = None if pol is None else np.eye(3)["xyz".index(pol)]
    G["ptag"] = "cell" if pol is None else "lin" + pol
    k = 2 * np.pi * C["host"] / C["lam"]
    hx, hy = C["half"]
    nx, ny, nz = int(np.ceil(2 * hx / d)), int(np.ceil(2 * hy / d)), int(round(T / d))
    cx = (np.arange(nx) - (nx - 1) / 2) * d; cy = (np.arange(ny) - (ny - 1) / 2) * d
    cz = (np.arange(nz) - (nz - 1) / 2) * d
    X, Y, Z = np.meshgrid(cx, cy, cz, indexing="ij")
    inside = C["shape"](X, Y)
    N = int(inside.sum())
    V = exact_area(cell) * T
    deff = (V / N) ** (1 / 3)                                   # ADDA volume correction
    pos = np.c_[X[inside], Y[inside], Z[inside]] * (deff / d)
    gx = np.fft.fftfreq(2 * nx, 1 / (2 * nx)) * deff; gy = np.fft.fftfreq(2 * ny, 1 / (2 * ny)) * deff
    gz = np.fft.fftfreq(2 * nz, 1 / (2 * nz)) * deff
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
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
    xg, wg = np.polynomial.legendre.leggauss(32)
    ph = np.arange(64) * 2 * np.pi / 64
    CT, PH = np.meshgrid(xg, ph, indexing="ij"); ST = np.sqrt(1 - CT ** 2)
    dirs = np.c_[(ST * np.cos(PH)).ravel(), (ST * np.sin(PH)).ravel(), CT.ravel()]
    w = np.repeat(wg, len(ph)) * 2 * np.pi / len(ph)
    G.update(cell=cell, d=d, deff=deff, k=k, m=C["n"] / C["host"], lam=C["lam"], shape=(nx, ny, nz),
             inside=inside, pos=pos, N=N, Gh=Gh, dirs=dirs, w=w)


def ldr_alpha(d, m, k, S):
    a_cm = 3 * d ** 3 / (4 * np.pi) * (m ** 2 - 1) / (m ** 2 + 2)
    b1, b2, b3 = -1.8915316, 0.1648469, -1.7700004
    return a_cm / (1 + (a_cm / d ** 3) * ((b1 + m ** 2 * b2 + m ** 2 * b3 * S) * (k * d) ** 2 - 2j / 3 * (k * d) ** 3))


def solve(task):
    a, f, hel = task
    k, d, N = G["k"], G["deff"], G["N"]
    nx, ny, nz = G["shape"]; ins = G["inside"]; Gh = G["Gh"]
    ar, fr = np.radians(a), np.radians(f)
    kh = np.array([np.sin(ar) * np.cos(fr), np.sin(ar) * np.sin(fr), np.cos(ar)])
    p_ = np.array([np.cos(ar) * np.cos(fr), np.cos(ar) * np.sin(fr), -np.sin(ar)])
    s_ = np.array([-np.sin(fr), np.cos(fr), 0.0])
    if abs(hel) == 1:
        eh = (p_ - 1j * hel * s_) / np.sqrt(2)
    elif hel == 2:
        eh = p_.astype(complex)
    elif hel == -2:
        eh = s_.astype(complex)
    else:                                                        # linear along G["pol"], projected normal to k
        e0 = G["pol"]
        eh = (e0 @ p_) * p_ + (e0 @ s_) * s_
        eh = (eh / np.linalg.norm(eh)).astype(complex)
    alpha = ldr_alpha(d, G["m"], k, float(np.sum(kh ** 2 * np.abs(eh) ** 2)))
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
    # restarted GMRES (BiCGSTAB stalls on cells that sit near a sharp resonance)
    P, info = gmres(A, Einc, x0=alpha * Einc, rtol=1e-5, restart=300, maxiter=200,
                    callback=lambda r: it.__setitem__(0, it[0] + 1), callback_type="pr_norm")
    res = np.linalg.norm(mv(P) - Einc) / np.linalg.norm(Einc)
    P = P.reshape(3, N)
    n_ = G["dirs"]; S = np.zeros((len(n_), 3), complex)
    for c0 in range(0, N, 8000):
        S += np.exp(-1j * k * n_ @ G["pos"][c0:c0 + 8000].T) @ P[:, c0:c0 + 8000].T
    f_ = k ** 2 * (S - n_ * np.sum(n_ * S, axis=1)[:, None])
    dsig = np.sum(np.abs(f_) ** 2, axis=1)
    sig_sca = float(G["w"] @ dsig)
    sig_rec = -(G["w"] * dsig) @ n_
    sig_ext = float(4 * np.pi * k * np.imag(np.sum(np.conj(Einc) * P.ravel())))
    return (f"RESULT {G['cell']}/{G['ptag']}/dda{G['lam']:g}/d{G['d']:.4g} {G['lam']:g} {a:g} {f:g} {hel} nan nan nan "
            f"{sig_rec[0]:.10g} {sig_rec[1]:.10g} {sig_rec[2]:.10g} {sig_sca:.10g} {sig_ext - sig_sca:.10g} "
            f"{time.time() - t0:.1f} it={it[0]} info={info} res={res:.1e} N={N} "
            f"ext_minus_sca_rel={(sig_ext - sig_sca) / sig_ext:.1e}")


def main():
    cell, d, nw, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    pol = sys.argv[6] if len(sys.argv) > 6 else None
    phis = CELLS[cell]["phis"] if pol is None else CELLS[cell].get("phis_lin", CELLS[cell]["phis"])
    tasks = []
    for a in ALPHAS:
        for f in phis:
            if a == 0 and f != 0:
                continue
            if pol is None:
                hs = (1, -1)
            else:
                k = np.array([np.sin(np.radians(a)) * np.cos(np.radians(f)), np.sin(np.radians(a)) * np.sin(np.radians(f)),
                              np.cos(np.radians(a))])
                hs = (2, -2) if 1 - k["xyz".index(pol)] ** 2 < 1e-8 else (0,)
            tasks += [(a, f, h) for h in hs]
    if len(sys.argv) > 5 and int(sys.argv[5]) > 0:
        tasks = tasks[: int(sys.argv[5])]
    with Pool(min(nw, len(tasks)), initializer=init, initargs=(cell, d, pol)) as pool, open(out, "a", newline="\n") as fh:
        for line in pool.imap_unordered(solve, tasks):
            fh.write(line + "\n"); fh.flush()
    with open(out, "a", newline="\n") as fh:
        fh.write(f"DONE {cell} d={d:g} tasks={len(tasks)}\n")


if __name__ == "__main__":
    main()
