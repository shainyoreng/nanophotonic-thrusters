"""Definition of the recoil directionality (Fig. 1c; Methods, "Recoil directionality").

Library module. For unit-intensity plane waves along k, F(k) is the recoil of the scattered light, and
    P = sup_n  < F . n >_H(n) / < |F| >_H(n),     H(n) = { k : k . n < 0 },
with uniform solid-angle averages over the hemisphere of incidence directions whose source lies on
the +n side.  The maximiser n* is the thrust direction; the plotted directionality is 2P - 1.  Exact
limits, checked by self_test(): isotropic Kerker dipole (F = -k) -> P = 1/2;  in-plane Kerker dipole
(F = -k_z z) -> P = 1, n* = +-z.

`P_of(theta, phi, F)` takes F on a (theta, phi) grid of the sphere (radians; the solver results are first
interpolated onto the 0.5 x 2 deg grid of recoil_sphere.interpolate_fine).  Supremum: every n on a 2 deg
grid of the sphere, then a 0.1 deg refinement around the best.

Reads / writes: nothing
"""
import numpy as np

EDGE = np.sin(np.radians(2.0))     # width of the hemisphere-edge ramp in k.n (one 2 deg azimuth cell)


def unit(th, ph):
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)


def P_of(th_f, ph_f, Ff):
    """Supremum over n of the hemisphere-averaged signed projection; returns P, n*."""
    TT, PP = np.meshgrid(th_f, ph_f, indexing="ij")
    k = unit(TT, PP).reshape(-1, 3)
    w = np.repeat(np.sin(th_f), len(ph_f))
    F = Ff.reshape(-1, 3)
    Fm = np.linalg.norm(F, axis=1)

    def score(ns):
        ns = np.atleast_2d(ns)
        out = np.empty(len(ns))
        for a in range(0, len(ns), 256):
            nb = ns[a:a + 256]
            # fraction of each cell inside the hemisphere: a linear ramp one cell wide across the edge,
            # so the sharp boundary does not bias the supremum (a hard cut picks up +0.004 of noise)
            H = np.clip(0.5 - (k @ nb.T) / EDGE, 0.0, 1.0)        # (n_k, n_n)
            num = (w[:, None] * H * (F @ nb.T)).sum(0)
            den = (w[:, None] * H * Fm[:, None]).sum(0)
            out[a:a + 256] = num / den
        return out

    t, p = np.meshgrid(np.radians(np.arange(0, 180.1, 2.0)), np.radians(np.arange(0, 360, 2.0)), indexing="ij")
    cand = unit(t, p).reshape(-1, 3)
    s = score(cand)
    best = cand[np.argmax(s)]
    # refine on a 0.1 deg patch around the best direction
    th0, ph0 = np.arccos(np.clip(best[2], -1, 1)), np.arctan2(best[1], best[0])
    dt = np.radians(np.arange(-2.5, 2.51, 0.1))
    t2, p2 = np.meshgrid(th0 + dt, ph0 + dt / max(np.sin(th0), 0.05), indexing="ij")
    cand2 = unit(t2, p2).reshape(-1, 3)
    s2 = score(cand2)
    i = np.argmax(s2)
    return float(max(s2[i], s.max())), cand2[i] if s2[i] >= s.max() else best


def self_test():
    th_f, ph_f = np.radians(np.arange(0.25, 180, 0.5)), np.radians(np.arange(1.0, 360, 2.0))
    k = unit(*np.meshgrid(th_f, ph_f, indexing="ij"))
    P1, _ = P_of(th_f, ph_f, -k)
    F2 = np.zeros_like(k); F2[..., 2] = -k[..., 2]
    P2, n2 = P_of(th_f, ph_f, F2)
    assert abs(P1 - 0.5) < 2e-3 and abs(P2 - 1) < 2e-3 and abs(abs(n2[2]) - 1) < 1e-3, (P1, P2, n2)
    return f"self-test: isotropic Kerker P = {P1:.4f} (exact 0.5), in-plane Kerker P = {P2:.4f} (exact 1), n* = {np.round(n2, 3)}"


def describe(n):
    tilt = np.degrees(np.arccos(abs(n[2])))
    az = np.degrees(np.arctan2(n[1], n[0]))
    return f"n* = ({n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f}): {tilt:.1f} deg from the z axis, azimuth {az:+.1f} deg"
