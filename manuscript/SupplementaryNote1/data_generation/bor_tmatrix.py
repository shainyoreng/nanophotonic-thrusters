"""
bor_tmatrix -- T-matrix of an axisymmetric (body-of-revolution, BOR) scatterer by 2D meridian-plane FEM (NGSolve).

Produces: the transition matrix behind Table 1 of the paper and Supplementary Notes 1 and 2 (called by
          compute_tmatrix_data.py, ebcm_convergence.py is its cross-check, mie_sphere_tmatrices.py its Mie test).
Reads:    nothing (the silicon index comes from kerker_scan.n_si unless n is passed).
Writes:   nothing when imported; run as a script it prints the dipole polarizabilities (and saves T with --out).
Needs:    NGSolve/Netgen (used: 6.2.2608), NumPy, SciPy; smuthi only for extract='sphere'.

    import bor_tmatrix as B
    T = B.tmatrix_bor(B.spool(180, 70, 80, 40), L=5, setting='accurate')  # (70,70) complex, smuthi order, n = n_Si(1064)
    a = B.alpha_l1(B.ring(200, 80, 180), setting='fast')  # a~ = [e_perp, e_par, m_perp, m_par], m = 0,+-1 only (~3x cheaper)

Shape constructors (lengths in nm, body centred at the origin, symmetry axis z):
    cylinder(r, h)  ring(r_out, r_in, h)  sphere(R)  spheroid(a, c)  superellipsoid(a, b, e)
    disk_stack(r, t, gap, n_disks)  spool(r_flange, t_flange, gap, r_post)  stepped([(r_in, r_out, z0, z1), ...])
    polygon([(rho, z), ...])  rounded_polygon(points, r_round)  freeform(upper_half_points, smooth=True)
    core_shell_sphere(R1, R2, n_core, n_shell)  disk_spacer_stack(r, t, gap, n_spacer)
    general: Shape([Region(segments, n=None, holes=None), ...]) with segments ('L', p0, p1), ('A', p0, pm, p1),
             ('S', [points], t0, t1); several regions (disjoint or touching, own index each) are allowed.

Settings (accuracy vs reference 'reference' setting, 12 test shapes incl. cylinders, ring, spool, stack, freeform):
    'fast'      p=3: worst |da~| 3.6e-4 (typ. 1e-4), dphi < 0.02 deg; ~0.9 s single thread / 0.5 s on 8 threads (L=5)
    'accurate'  p=5: worst |da~| 1.1e-5;  ~5 s single thread / ~2 s on 8 threads
    'reference' p=6 + strong corner refinement + larger PML: validation only (10-60 s)
For throughput (searches) run many single-threaded processes (nthreads=1); threads scale poorly (8 thr = ~2.5x).

T is in smuthi order (index smuthi.fields.multi_to_single_index(tau,l,m,L,L) = tmq.idx), smuthi/NFM-DS
normalisation (tau=0 magnetic M-waves, tau=1 electric N-waves), e^{-i omega t}, vacuum outside, lengths in nm.

Method
  * fields ~ e^{i m phi}; one 2D problem per m = 0..L on the half-disk {rho >= 0, r < R_out} of the meridian plane;
    T(-m) follows from T(m) by the mirror symmetry phi -> -phi:  T(-m)_{tau' l', tau l} = (-1)^(tau+tau') T(m)_{...}
    (checked numerically against explicit m = -1 solves, 5e-14).
  * unknowns: E_t = (E_rho, E_z) in H(curl) (Nedelec, order p) and u = rho E_phi in H1 (order p+1); for m != 0 the
    scaled transverse field Et~ = i m E_t is used, which makes the form symmetric and depend on m only via m^2:
      a = int (1/rho) (grad u - Et~)^T nu_r (grad v - Ft~) + (rho/m^2) nu_phi curl Et~ curl Ft~
              - k^2 (rho/m^2) Et~^T eps_t Ft~ - k^2 eps_phi u v / rho   d rho dz
    (m = 0: TE (u) and TM (E_t) decouple, same form with Et~ -> E_t, no 1/m^2.)  Axis conditions: u = 0 on the axis
    for all m, tangential E_z = 0 on the axis for m != 0 (natural for m = 0).  This is the standard (E_t, rho E_phi)
    axisymmetric Nedelec formulation (Lacoste, Numer. Math. 84 (2000) 577; Greenwood & Jin, IEEE TAP 47 (1999) 620).
  * scattered-field formulation, source k^2 (eps-1) E_inc inside the particle, E_inc = regular SVWF (tau,l,m).
  * outer boundary: spherical PML implemented by transformation optics as anisotropic eps = mu tensors
    diag((r~/r)^2/s, s, s) in the (r, theta, phi) basis (r~ = complex-stretched radius, s = dr~/dr); in real
    coordinates this contains the stretched rho~ of the phi-metric automatically; PEC outside the PML.
  * scattered-field coefficients from the exact volume integral of the induced polarisation current against the
    regular SVWFs: b_n = (i k / pi) int k^2 (eps-1) E_tot . Psi^(1)_{tau,l,-m} dV  (Green-dyad expansion in smuthi
    normalisation; constant verified numerically to 7e-10).  Optional check: projection of the FEM scattered field
    on a sphere onto outgoing SVWFs (extract='sphere').
"""
import numpy as np, math, time, os

# --------------------------------------------------------------------------------------------- regular SVWFs
# (smuthi / Doicu normalisation, cylindrical components at phi = 0; plain arithmetic -> numpy or NGSolve CF)

def _pw(x, n):
    out = None
    for _ in range(n):
        out = x if out is None else out * x
    return out

def _dfact(n):  # n!! for odd n >= -1
    r = 1
    while n > 1: r *= n; n -= 2
    return r

def _g(l, s, K=24):
    """g_l(s) = j_l(x)/x^l with s = x^2 (entire function; Horner on the power series)."""
    c = [(-0.5)**q / (math.factorial(q) * _dfact(2 * l + 2 * q + 1)) for q in range(K + 1)]
    g = c[K]
    for q in range(K - 1, -1, -1):
        g = c[q] + s * g
    return g

def _legendre(ct, st, l, m):
    """Normalized Legendre functions for one (l, |m|): returns P, pi, tau.

    The recurrences follow smuthi.utility.math.legendre_normalized of SMUTHI (MIT License), so that
    the T-matrix has SMUTHI's normalization."""
    m = abs(m)
    if m == 0:
        P = [math.sqrt(2) / 2, math.sqrt(1.5) * ct]
        dP = [0.0, math.sqrt(3) * math.sqrt(2) / 2]
        for ll in range(1, l):
            P.append(1 / (ll + 1) * math.sqrt((2 * ll + 1) * (2 * ll + 3)) * ct * P[ll]
                     - ll / (ll + 1) * math.sqrt((2 * ll + 3) / (2 * ll - 1)) * P[ll - 1])
            dP.append((ll + 1) * math.sqrt((2 * (ll + 1) + 1) / (2 * (ll + 1) - 1)) * P[ll]
                      + math.sqrt((2 * (ll + 1) + 1) / (2 * (ll + 1) - 1)) * ct * dP[ll])
        return P[l], 0.0, -st * dP[l]
    pref = math.sqrt((2 * m + 1) / (2 * math.factorial(2 * m))) * _dfact(2 * m - 1)
    P = {m - 1: 0.0, m: pref * _pw(st, m)}
    pi = {m - 1: 0.0, m: (pref * _pw(st, m - 1)) if m > 1 else pref}
    ta = {m: m * ct * pi[m]}
    for ll in range(m, l):
        a1 = math.sqrt((2 * ll + 1) * (2 * ll + 3) / ((ll + 1 - m) * (ll + 1 + m)))
        a2 = math.sqrt((2 * ll + 3) * (ll - m) * (ll + m) / ((2 * ll - 1) * (ll + 1 - m) * (ll + 1 + m)))
        P[ll + 1] = a1 * ct * P[ll] - a2 * P[ll - 1]
        pi[ll + 1] = a1 * ct * pi[ll] - a2 * pi[ll - 1]
        ta[ll + 1] = (ll + 1) * ct * pi[ll + 1] - (ll + 1 + m) * math.sqrt(
            (2 * (ll + 1) + 1) * (ll + 1 - m) / (2 * (ll + 1) - 1) / (ll + 1 + m)) * pi[ll]
    return P[l], pi[l], ta[l]

def reg_svwf_cyl(rho, z, k, tau, l, m, sqrt):
    r = sqrt(rho * rho + z * z)
    ct = z / r; st = rho / r
    s = (k * k) * (rho * rho + z * z)
    x = k * r
    P, pi, ta = _legendre(ct, st, l, m)
    gl = _g(l, s)
    xl1 = _pw(x, l - 1) if l > 1 else 1.0
    pf = 1 / math.sqrt(2 * l * (l + 1))
    if tau == 0:
        j = xl1 * x * gl
        Erho = (pf * 1j * m) * j * pi * ct
        Ez = (-pf * 1j * m) * j * pi * st
        Ephi = -pf * j * ta
    else:
        jx = xl1 * gl
        dj = xl1 * (_g(l - 1, s) - l * gl)
        Erho = pf * (l * (l + 1) * jx * P * st + dj * ta * ct)
        Ez = pf * (l * (l + 1) * jx * P * ct - dj * ta * st)
        Ephi = (pf * 1j * m) * dj * pi
    return Erho, Ephi, Ez

# --------------------------------------------------------------------------------------------- materials
def n_si_default(lam=1064.0):
    try:
        from kerker_scan import n_si
        return complex(n_si(lam))
    except Exception:
        if abs(lam - 1064.0) > 1e-9: raise
        return 3.5498 + 8.24e-5j

# --------------------------------------------------------------------------------------------- shapes
class Region:
    """Closed curve in the meridian half-plane (rho >= 0), given as consecutive segments
         ('L', p0, p1)            straight line
         ('A', p0, pm, p1)        circular arc from p0 through pm to p1
         ('S', [p0, ..., pN], t0, tN)  interpolating spline through the points (optional end tangents t0, tN or None)
    Points are (rho, z) in nm.  n = refractive index of this region (None -> the n passed to tmatrix_bor).
    holes: optional list of closed segment lists (vacuum inclusions strictly inside the region, e.g. a toroidal void).
    The curve may be given in either orientation; it must not self-intersect or cross the axis (checked)."""
    def __init__(self, segs, n=None, holes=None):
        self.segs = [tuple(s) for s in segs]; self.n = n
        self.holes = [[tuple(s) for s in h] for h in (holes or [])]
        for loop in [self.segs] + self.holes:
            for a, b in zip(loop, loop[1:] + loop[:1]):
                pe = np.array(_seg_end(a)); ps = np.array(_seg_start(b))
                if np.linalg.norm(pe - ps) > 1e-7: raise ValueError('region not closed / not consecutive: %s -> %s' % (pe, ps))
            for s in loop:
                for p in _seg_points(s):
                    if p[0] < -1e-9: raise ValueError('point with rho < 0: %s' % (p,))
            _check_loop(loop)

    def sample(self):
        return _sample_segs(self.segs)

def _sample_segs(segs, dense=False):
    out = []
    for s in segs:
        if s[0] == 'L':
            t = np.linspace(0, 1, 20)[:, None]; out.append((1 - t) * np.array(s[1], float) + t * np.array(s[2], float))
        elif s[0] == 'A':
            out.append(_arc_sample(s[1], s[2], s[3], 100))
        elif not dense:
            out.append(np.array(s[1], float))
        else:
            out.append(_spline_sample(s))
    return np.vstack(out)

def _spline_sample(s, per=12):
    """approximate sampling of an interpolating spline segment (chord-length C2 cubic; used only for checks)"""
    from scipy.interpolate import CubicSpline
    q = np.array(s[1], float)
    closed = np.linalg.norm(q[0] - q[-1]) < 1e-9
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    if closed: cs = CubicSpline(d, q, bc_type='periodic')
    else:
        t0 = s[2] if len(s) > 2 else None; t1 = s[3] if len(s) > 3 else None
        bc0 = (1, np.array(t0, float) / np.linalg.norm(t0)) if t0 is not None else (2, np.zeros(2))
        bc1 = (1, np.array(t1, float) / np.linalg.norm(t1)) if t1 is not None else (2, np.zeros(2))
        cs = CubicSpline(d, q, bc_type=(bc0, bc1))
    return cs(np.linspace(0, d[-1], per * (len(q) - 1) + 1))

def _check_loop(segs):
    """raise ValueError if the (densely sampled) closed curve crosses the axis or intersects itself"""
    P = _sample_segs(segs, dense=True)
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]; P = P[keep]
    if np.linalg.norm(P[0] - P[-1]) > 1e-9: P = np.vstack([P, P[:1]])
    if P[:, 0].min() < -1e-6:
        raise ValueError('profile crosses the axis (rho < 0 near %s)' % (np.round(P[np.argmin(P[:, 0])], 3),))
    if len(P) > 800: P = np.vstack([P[:-1:len(P) // 800 + 1], P[:1]])
    A, B = P[:-1], P[1:]; n = len(A)
    def orient(p, q, r): return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
    a1, b1 = A[:, None, :], B[:, None, :]; a2, b2 = A[None, :, :], B[None, :, :]
    o1 = orient(a1, b1, a2); o2 = orient(a1, b1, b2); o3 = orient(a2, b2, a1); o4 = orient(a2, b2, b1)
    scale = np.ptp(P, axis=0).max() ** 2 * 1e-12
    hit = (o1 * o2 < -scale) & (o3 * o4 < -scale)
    i, j = np.nonzero(np.triu(hit, 2))
    bad = [(a, b) for a, b in zip(i, j) if not (a == 0 and b == n - 1)]
    if bad:
        raise ValueError('profile self-intersects near %s' % (np.round(A[bad[0][0]], 2),))

def _seg_start(s): return tuple(s[1]) if s[0] in 'LA' else tuple(s[1][0])
def _seg_end(s): return tuple(s[2]) if s[0] == 'L' else (tuple(s[3]) if s[0] == 'A' else tuple(s[1][-1]))
def _seg_points(s): return [s[1], s[2]] if s[0] == 'L' else ([s[1], s[2], s[3]] if s[0] == 'A' else list(s[1]))

def _arc_center(p0, pm, p1):
    (x1, y1), (x2, y2), (x3, y3) = p0, pm, p1
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    ux = ((x1**2 + y1**2) * (y2 - y3) + (x2**2 + y2**2) * (y3 - y1) + (x3**2 + y3**2) * (y1 - y2)) / d
    uy = ((x1**2 + y1**2) * (x3 - x2) + (x2**2 + y2**2) * (x1 - x3) + (x3**2 + y3**2) * (x2 - x1)) / d
    return np.array([ux, uy])

def _arc_sample(p0, pm, p1, n):
    c = _arc_center(p0, pm, p1); R = np.linalg.norm(np.array(p0) - c)
    a0, am, a1 = [math.atan2(p[1] - c[1], p[0] - c[0]) for p in (p0, pm, p1)]
    # choose direction so that am lies between a0 and a1
    d1 = (a1 - a0) % (2 * np.pi); dm = (am - a0) % (2 * np.pi)
    if dm > d1: d1 = d1 - 2 * np.pi
    t = a0 + np.linspace(0, 1, n) * d1
    return np.c_[c[0] + R * np.cos(t), c[1] + R * np.sin(t)]

class Shape:
    """Material region(s) in the meridian half-plane. regions: list of Region. name/params only for bookkeeping."""
    def __init__(self, regions, name='shape', params=None, fuse=False):
        """fuse=True: all regions (same index) are united into one material body before meshing (overlaps allowed)."""
        self.regions = list(regions); self.name = name; self.params = dict(params or {}); self.fuse = fuse
    def rmax(self):
        return max(np.linalg.norm(_sample_segs(r.segs, dense=True), axis=1).max() for r in self.regions)
    def __repr__(self):
        return 'Shape(%s, %s)' % (self.name, self.params)

def _rect(r0, r1, z0, z1):
    if r0 <= 0:
        return [('L', (0, z0), (r1, z0)), ('L', (r1, z0), (r1, z1)), ('L', (r1, z1), (0, z1)), ('L', (0, z1), (0, z0))]
    return [('L', (r0, z0), (r1, z0)), ('L', (r1, z0), (r1, z1)), ('L', (r1, z1), (r0, z1)), ('L', (r0, z1), (r0, z0))]

def cylinder(r, h, n=None):
    return Shape([Region(_rect(0, r, -h / 2, h / 2), n)], 'cylinder', dict(r=r, h=h))

def ring(r_out, r_in, h, n=None):
    """annulus / disk with a central hole: r_in < rho < r_out, |z| < h/2"""
    assert 0 < r_in < r_out
    return Shape([Region(_rect(r_in, r_out, -h / 2, h / 2), n)], 'ring', dict(r_out=r_out, r_in=r_in, h=h))

def sphere(R, n=None):
    return Shape([Region([('A', (0, -R), (R, 0), (0, R)), ('L', (0, R), (0, -R))], n)], 'sphere', dict(R=R))

def core_shell_sphere(R1, R2, n_core=None, n_shell=1.45):
    """concentric sphere: core radius R1 (index n_core, None -> default), shell R1 < r < R2 (index n_shell)"""
    core = Region([('A', (0, -R1), (R1, 0), (0, R1)), ('L', (0, R1), (0, -R1))], n_core)
    shell = Region([('A', (0, -R2), (R2, 0), (0, R2)), ('L', (0, R2), (0, R1)), ('A', (0, R1), (R1, 0), (0, -R1)),
                    ('L', (0, -R1), (0, -R2))], n_shell)
    return Shape([core, shell], 'core_shell_sphere', dict(R1=R1, R2=R2, n_core=n_core, n_shell=n_shell))

def spheroid(a, c, n=None, npts=81):
    """in-plane semi-axis a, axial semi-axis c (NFM-DS 'sph': rad=a, hgt=2c). Exact arc if a == c, else spline."""
    if abs(a - c) < 1e-12: s = sphere(a, n); s.name = 'spheroid'; s.params = dict(a=a, c=c); return s
    t = np.linspace(np.pi / 2, -np.pi / 2, npts)
    pts = [(a * np.cos(tt) if abs(np.cos(tt)) > 1e-15 else 0.0, c * np.sin(tt)) for tt in t]
    pts[0] = (0.0, c); pts[-1] = (0.0, -c)
    return Shape([Region([('S', pts, (1, 0), (-1, 0)), ('L', (0, -c), (0, c))], n)], 'spheroid', dict(a=a, c=c))

def disk_stack(r, t, gap, n_disks=2, n=None):
    """n_disks coaxial disks (radius r, thickness t) separated by vacuum gaps, centred at z = 0 (disconnected)"""
    H = n_disks * t + (n_disks - 1) * gap; z0 = -H / 2; regs = []
    for i in range(n_disks):
        regs.append(Region(_rect(0, r, z0, z0 + t), n)); z0 += t + gap
    return Shape(regs, 'disk_stack', dict(r=r, t=t, gap=gap, n_disks=n_disks))

def disk_spacer_stack(r, t, gap, n_spacer=1.45, r_spacer=None, n=None):
    """Si disk / spacer (index n_spacer, thickness gap, radius r_spacer or r) / Si disk, in contact"""
    rs = r if r_spacer is None else r_spacer; H = 2 * t + gap
    regs = [Region(_rect(0, r, -H / 2, -H / 2 + t), n), Region(_rect(0, rs, -gap / 2, gap / 2), n_spacer),
            Region(_rect(0, r, H / 2 - t, H / 2), n)]
    return Shape(regs, 'disk_spacer_stack', dict(r=r, t=t, gap=gap, n_spacer=n_spacer, r_spacer=rs))

def spool(r_flange, t_flange, gap, r_post, n=None):
    """two disks (radius r_flange, thickness t_flange) joined by a coaxial post (radius r_post, length gap)"""
    R, t, g, p = r_flange, t_flange, gap, r_post; H = 2 * t + g
    pts = [(0, -H / 2), (R, -H / 2), (R, -g / 2), (p, -g / 2), (p, g / 2), (R, g / 2), (R, H / 2), (0, H / 2)]
    return Shape([polygon(pts, n).regions[0]], 'spool', dict(r_flange=R, t_flange=t, gap=g, r_post=p))

def polygon(points, n=None):
    """closed polygon in (rho, z) (last point connects to first); segments on the axis are allowed"""
    P = [tuple(map(float, p)) for p in points]
    segs = [('L', P[i], P[(i + 1) % len(P)]) for i in range(len(P))]
    return Shape([Region(segs, n)], 'polygon', dict(points=P))

def stepped(layers, n=None):
    """union of coaxial cylindrical layers with vertical side walls (layer-by-layer lithography / etching).
    layers: list of (r_in, r_out, z0, z1), r_in = 0 for a full disk.  The layers are fused into one body, so they
    may touch or overlap; e.g. disk/post/disk = spool, disk/ring/disk = body with an internal toroidal void
    (the void is vacuum)."""
    regs = [Region(_rect(ri, ro, z0, z1), n) for (ri, ro, z0, z1) in layers]
    return Shape(regs, 'stepped', dict(layers=[tuple(map(float, L_)) for L_ in layers]), fuse=True)

def superellipsoid(a, b, e, n=None, npts=161):
    """|rho/a|^(2/e) + |z/b|^(2/e) <= 1  (e = 1 spheroid, e -> 0 cylinder r=a, h=2b). Spline through npts points
    distributed in arc length + turning angle (dense near the rounded corners)."""
    t = np.linspace(np.pi / 2, -np.pi / 2, 20001)
    sp = lambda v: np.sign(v) * np.abs(v)**e
    X = a * sp(np.cos(t)); Z = b * sp(np.sin(t)); X[0] = X[-1] = 0.0
    ds = np.hypot(np.diff(X), np.diff(Z)); ang = np.unwrap(np.arctan2(np.diff(Z), np.diff(X)))
    dth = np.abs(np.diff(ang)); dth = np.r_[0, dth]
    meas = np.r_[0, np.cumsum(ds + (ds.sum() / np.pi) * dth)]
    sel = np.searchsorted(meas, np.linspace(0, meas[-1], npts)); sel[0] = 0; sel[-1] = len(X) - 1
    sel = np.unique(sel); pts = [(float(X[i]), float(Z[i])) for i in sel]
    pts[0] = (0.0, b); pts[-1] = (0.0, -b)
    return Shape([Region([('S', pts, (1, 0), (-1, 0)), ('L', (0, -b), (0, b))], n)], 'superellipsoid', dict(a=a, b=b, e=e))

def freeform(upper, smooth=True, n=None):
    """Mirror-symmetric (z -> -z) connected profile from its upper half.
    upper: list of (rho, z >= 0) points ordered from the outer equator point (rho_out, 0) over the top to either
      - the axis (0, z_top)            -> solid body (the axis closes the curve), or
      - an inner equator point (rho_in > 0, 0)  -> body with a central hole (ring-like).
    smooth=True: one interpolating spline through the mirrored point list (C2 everywhere except where the curve
    meets the axis); smooth=False: polygon.  A later optimiser can vary the points directly."""
    U = [tuple(map(float, p)) for p in upper]
    solid = U[-1][0] < 1e-12
    if abs(U[0][1]) > 1e-12 or (not solid and abs(U[-1][1]) > 1e-12):
        raise ValueError('upper profile must start at (rho_out, 0) and end at the axis (0, z) or at (rho_in, 0)')
    lower = [(p[0], -p[1]) for p in U]
    if solid:
        loop = lower[::-1][:-1] + U        # (0,-zt) ... (rho_out,0) ... (0, zt)
        if not smooth: return Shape([polygon(loop, n).regions[0]], 'freeform', dict(upper=U, smooth=smooth))
        segs = [('S', loop, (1, 0), (-1, 0)), ('L', loop[-1], loop[0])]
        return Shape([Region(segs, n)], 'freeform', dict(upper=U, smooth=smooth))
    # hole: closed loop (rho_in,0) -> lower half -> (rho_out,0) -> upper half -> (rho_in,0)
    full = lower[::-1] + U[1:]
    if not smooth: return Shape([polygon(full[:-1], n).regions[0]], 'freeform', dict(upper=U, smooth=smooth))
    return Shape([Region([('S', full, None, None)], n)], 'freeform', dict(upper=U, smooth=smooth))

def rounded_polygon(points, r_round, n=None):
    """polygon whose corners off the axis are replaced by circular fillets of radius r_round (tangent arcs).
    Vertices on the axis (rho = 0) are kept sharp (they are not corners of the 3D body if the edge is perpendicular)."""
    P = [np.array(p, float) for p in points]; N = len(P); segs = []; pts = []
    for i in range(N):
        a, b, c = P[i - 1], P[i], P[(i + 1) % N]
        if b[0] < 1e-12 or r_round <= 0:
            pts.append(('V', tuple(b))); continue
        u = (a - b) / np.linalg.norm(a - b); v = (c - b) / np.linalg.norm(c - b)
        ang = math.acos(np.clip(u @ v, -1, 1))
        if ang > np.pi - 1e-9: pts.append(('V', tuple(b))); continue
        d = r_round / math.tan(ang / 2)
        if d > 0.5 * min(np.linalg.norm(a - b), np.linalg.norm(c - b)) + 1e-12:
            raise ValueError('fillet radius too large at vertex %s' % (b,))
        p0 = b + d * u; p1 = b + d * v
        bis = (u + v) / np.linalg.norm(u + v); cen = b + bis * (r_round / math.sin(ang / 2))
        pm = cen - bis * r_round
        pts.append(('A', tuple(p0), tuple(pm), tuple(p1)))
    for i in range(N):
        cur, nxt = pts[i], pts[(i + 1) % N]
        if cur[0] == 'A': segs.append(cur)
        s0 = cur[1] if cur[0] == 'V' else cur[3]
        s1 = nxt[1]
        if np.linalg.norm(np.array(s0) - np.array(s1)) > 1e-9: segs.append(('L', s0, s1))
    return Shape([Region(segs, n)], 'rounded_polygon', dict(points=[tuple(p) for p in P], r_round=r_round))

# --------------------------------------------------------------------------------------------- settings
SETTINGS = {
    'fast':     dict(p=3, h_mat=50.0, h_air=160.0, h_pml=160.0, gap=100.0, dpml=500.0, sigma=10.0,
                     h_corner=6.0, grading=0.3, bonus=0),
    'accurate': dict(p=5, h_mat=35.0, h_air=110.0, h_pml=110.0, gap=150.0, dpml=600.0, sigma=10.0,
                     h_corner=2.0, grading=0.25, bonus=1),
    'reference': dict(p=6, h_mat=25.0, h_air=90.0, h_pml=90.0, gap=300.0, dpml=900.0, sigma=10.0,
                      h_corner=0.3, grading=0.2, bonus=2),
}

# --------------------------------------------------------------------------------------------- mesh
def _reverse_seg(s):
    if s[0] == 'L': return ('L', s[2], s[1])
    if s[0] == 'A': return ('A', s[3], s[2], s[1])
    t0 = s[2] if len(s) > 2 else None; t1 = s[3] if len(s) > 3 else None
    neg = lambda t: None if t is None else (-t[0], -t[1])
    return ('S', list(s[1])[::-1], neg(t1), neg(t0))

def _ccw(segs):
    """segments ordered counter-clockwise in the (rho, z) plane (positive orientation for the 2D mesher; a clockwise
    face gives inverted curved elements)"""
    P = _sample_segs(segs, dense=True); A = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return segs if A > 0 else [_reverse_seg(s) for s in segs[::-1]]

def _occ_face(region):
    f = _occ_face_loop(_ccw(region.segs))
    for h in region.holes: f = f - _occ_face_loop(_ccw(h))
    bb = f.bounding_box
    if bb[0][0] < -1e-6: raise ValueError('profile crosses the axis (OCC face extends to rho = %.3g)' % bb[0][0])
    return f

def _occ_face_loop(segs):
    import netgen.occ as o
    P = lambda p: o.Pnt(float(p[0]), float(p[1]), 0)
    edges = []
    for s in segs:
        if s[0] == 'L': edges.append(o.Segment(P(s[1]), P(s[2])))
        elif s[0] == 'A': edges.append(o.ArcOfCircle(P(s[1]), P(s[2]), P(s[3])))
        else:
            pts = [o.gp_Pnt2d(float(p[0]), float(p[1])) for p in s[1]]
            tg = {}
            if len(s) > 2 and s[2] is not None: tg[0] = o.gp_Vec2d(*map(float, s[2]))
            if len(s) > 3 and s[3] is not None: tg[len(pts) - 1] = o.gp_Vec2d(*map(float, s[3]))
            closed = np.linalg.norm(np.array(s[1][0]) - np.array(s[1][-1])) < 1e-9
            if closed:
                edges.append(o.SplineInterpolation(pts[:-1], periodic=True).Edge())
            else:
                edges.append(o.SplineInterpolation(pts, tangents=tg).Edge() if tg else o.SplineInterpolation(pts).Edge())
    return o.Face(o.Wire(edges))

def _corners(shape, tol_deg=10.0):
    """geometric corners of the profile (tangent discontinuities), excluding axis points where the profile meets the
    axis perpendicularly (smooth points of the 3D surface)"""
    out = []
    for segs in [s for reg in shape.regions for s in [reg.segs] + reg.holes]:
        N = len(segs)
        for i in range(N):
            a, b = segs[i], segs[(i + 1) % N]
            p = np.array(_seg_end(a))
            ta = _tangent(a, end=True); tb = _tangent(b, end=False)
            ang = math.degrees(math.acos(np.clip(ta @ tb, -1, 1)))
            if ang < tol_deg: continue
            if p[0] < 1e-9:
                # on the axis: one of the two segments lies on the axis; the other one's tangent
                other = tb if _on_axis(a) else ta
                if abs(other[1]) < math.sin(math.radians(tol_deg)): continue
            out.append(tuple(p))
    return out

def _on_axis(s): return s[0] == 'L' and abs(s[1][0]) < 1e-9 and abs(s[2][0]) < 1e-9

def _tangent(s, end):
    if s[0] == 'L':
        d = np.array(s[2], float) - np.array(s[1], float)
    elif s[0] == 'A':
        pts = _arc_sample(s[1], s[2], s[3], 2001); d = pts[-1] - pts[-2] if end else pts[1] - pts[0]
    else:
        q = np.array(s[1], float)
        if end and len(s) > 3 and s[3] is not None: d = np.array(s[3], float)
        elif (not end) and len(s) > 2 and s[2] is not None: d = np.array(s[2], float)
        else: d = (q[-1] - q[-2]) if end else (q[1] - q[0])
    return d / np.linalg.norm(d)

def build_mesh(shape, opts, n_default):
    import netgen.occ as o
    from netgen.meshing import MeshingParameters
    from ngsolve import Mesh
    Rc = shape.rmax(); Rphys = Rc + opts['gap']; Rout = Rphys + opts['dpml']
    box = o.WorkPlane().MoveTo(0, -Rout - 10).Rectangle(Rout + 10, 2 * Rout + 20).Face()
    half_out = o.WorkPlane().Circle(0, 0, Rout).Face() * box
    half_phys = o.WorkPlane().Circle(0, 0, Rphys).Face() * box
    faces = []; nreg = {}
    if getattr(shape, 'fuse', False):
        ns = set(complex(n_default if r.n is None else r.n) for r in shape.regions)
        if len(ns) != 1: raise ValueError('fuse=True requires one common refractive index')
        f = _occ_face(shape.regions[0])
        for reg in shape.regions[1:]: f = f + _occ_face(reg)
        groups = [(f, ns.pop())]
    else:
        groups = [(_occ_face(reg), n_default if reg.n is None else reg.n) for reg in shape.regions]
    for i, (f, nn) in enumerate(groups):
        nm = 'mat%d' % i
        f.faces.name = nm; f.faces.maxh = opts['h_mat'] * min(1.0, abs(n_default) / abs(nn))
        faces.append(f); nreg[nm] = nn
    air = half_phys
    for f in faces: air = air - f
    air.faces.name = 'air'; air.faces.maxh = opts['h_air']
    pml = half_out - half_phys; pml.faces.name = 'pml'; pml.faces.maxh = opts['h_pml']
    g = o.Glue(faces + [air, pml])
    for e in g.edges:
        s, t, c = e.start, e.end, e.center
        if abs(s.x) < 1e-6 and abs(t.x) < 1e-6 and abs(c.x) < 1e-6: e.name = 'axis'
        elif abs(math.hypot(s.x, s.y) - Rout) < 1e-4 and abs(math.hypot(t.x, t.y) - Rout) < 1e-4 and math.hypot(c.x, c.y) > Rphys:
            e.name = 'outer'
    mp = MeshingParameters(maxh=opts['h_pml'], grading=opts['grading'])
    for (xc, zc) in _corners(shape):
        mp.RestrictH(x=xc, y=zc, z=0, h=opts['h_corner'])
    ngm = o.OCCGeometry(g, dim=2).GenerateMesh(mp=mp)
    mesh = Mesh(ngm); mesh.Curve(opts['p'])
    return mesh, dict(Rc=Rc, Rphys=Rphys, Rout=Rout, nreg=nreg)

# --------------------------------------------------------------------------------------------- solver
def _idx(tau, l, m, L):
    # smuthi.fields.multi_to_single_index for lmax = mmax = L
    n = 0
    for t in range(2):
        for ll in range(1, L + 1):
            for mm in range(-ll, ll + 1):
                if (t, ll, mm) == (tau, l, m): return n
                n += 1
    raise ValueError

def _sphere_points(R, nth):
    xg, wg = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(xg)
    return R * np.sin(th), R * np.cos(th), th, wg

def tmatrix_bor(shape, L=5, n=None, lam=1064.0, setting='accurate', ms=None, nthreads=None, extract='volume',
                return_info=False, **opts):
    """Full T-matrix (2L(L+2) x 2L(L+2), smuthi order, smuthi normalisation) of the BOR `shape` in vacuum.
    shape: Shape (see constructors); lengths in nm; the T-matrix refers to the origin of the (rho, z) coordinates.
    n: index of regions whose Region.n is None (default n_Si(lam) from kerker_scan.n_si).
    setting: 'fast' | 'accurate' | 'reference' (SETTINGS); any key can be overridden by keyword
             (p, h_mat, h_air, h_pml, gap, dpml, sigma, h_corner, grading, bonus; lengths in nm).
             The wavelength-related lengths of a setting are scaled by lam/1064.
    ms: list of m to compute (default 0..L); the -m blocks are filled by symmetry; other blocks stay 0.
    extract: 'volume' (default: exact volume-integral projection), 'sphere' (projection of the FEM scattered field
             sampled on a sphere between particle and PML; less accurate for high l), 'both' (info['T_sphere']).
    nthreads: NGSolve threads (default env BOR_THREADS or 8).  return_info: also return dict (mesh, dofs, times)."""
    import ngsolve as ngs
    from ngsolve import (HCurl, H1, BilinearForm, LinearForm, GridFunction, CF, IfPos, OuterProduct, sqrt, x, y,
                         grad, curl, dx, Integrate, TaskManager, SetNumThreads, InnerProduct)
    o = dict(SETTINGS[setting])
    sc = lam / 1064.0                     # settings are tuned at 1064 nm; scale the wavelength-related lengths
    for key in ('h_air', 'h_pml', 'gap', 'dpml'): o[key] *= sc
    o['h_mat'] *= min(1.0, sc)
    o.update(opts)
    if n is None: n = n_si_default(lam)
    nt = int(nthreads or os.environ.get('BOR_THREADS', 8)); SetNumThreads(nt)
    k = 2 * np.pi / lam; k2 = k * k; p = o['p']
    nb = 2 * L * (L + 2); T = np.zeros((nb, nb), complex); Ts = np.zeros((nb, nb), complex) if extract in ('sphere', 'both') else None
    if ms is None: ms = list(range(0, L + 1))
    info = dict(opts=o, times={}, ndof={})
    t_start = time.time()
    with TaskManager():
        mesh, gi = build_mesh(shape, o, n)
        info.update(gi); info['ne'] = mesh.ne; info['t_mesh'] = time.time() - t_start
        Rphys, dpml, sig = gi['Rphys'], o['dpml'], o['sigma']
        rho = x
        r = sqrt(x * x + y * y)
        rh = CF((x / r, y / r)); th = CF((y / r, -x / r))
        xi = IfPos(r - Rphys, (r - Rphys) / dpml, 0.0)
        s = 1 + 1j * sig * xi * xi
        rt = r + 1j * sig * dpml / 3 * xi * xi * xi
        mats = list(gi['nreg'].keys())
        epsd = {mm: complex(gi['nreg'][mm])**2 for mm in mats}; epsd.update(air=1.0, pml=1.0)
        eps = mesh.MaterialCF(epsd)
        chi = mesh.MaterialCF({mm: epsd[mm] - 1 for mm in mats}, default=0)
        ispml = mesh.MaterialCF({'pml': 1.0}, default=0.0)
        A = IfPos(ispml - 0.5, (rt / r)**2 / s, 1.0); B = IfPos(ispml - 0.5, s, 1.0)
        eps_t = eps * (A * OuterProduct(rh, rh) + B * OuterProduct(th, th))
        eps_p = eps * B
        nu_r = (1 / A) * OuterProduct(th, th) + (1 / B) * OuterProduct(rh, rh)
        nu_p = 1 / B
        part = mesh.Materials('|'.join(mats))
        dxp = dx(definedon=part, bonus_intorder=o['bonus'] + 2)
        from ngsolve import IntegrationRule, TRIG, specialcf, Det
        irq = IntegrationRule(TRIG, 2 * p + 6 + o['bonus'])
        qpts = mesh.MapToAllElements(irq, part)
        q_xy = np.asarray(CF((x, y))(qpts)); q_rho, q_z = q_xy[:, 0], q_xy[:, 1]
        q_w = (np.tile(np.array(irq.weights), len(q_rho) // len(irq.weights)) * np.abs(np.asarray(Det(specialcf.JacobianMatrix(2))(qpts)).ravel())
               * q_rho * k2 * np.asarray(chi(qpts)).ravel())
        if Ts is not None:
            Rs = 0.5 * (gi['Rc'] + Rphys); prs, pzs, pth, pw = _sphere_points(Rs, 2 * L + 20)
            mpts = mesh(prs, pzs)
        for m in ms:
            t0 = time.time()
            V = HCurl(mesh, order=p, dirichlet='outer' if m == 0 else 'outer|axis', complex=True)
            U = H1(mesh, order=p + 1, dirichlet='outer|axis', complex=True)
            X = V * U
            (E, u), (F, v) = X.TnT()
            if m == 0:
                form = ((1 / rho) * ((nu_r * grad(u)) * grad(v)) + rho * nu_p * curl(E) * curl(F)
                        - k2 * rho * ((eps_t * E) * F) - k2 * eps_p * u * v / rho)
            else:
                m2 = m * m; w = grad(u) - E; wt = grad(v) - F
                form = ((1 / rho) * ((nu_r * w) * wt) + (rho / m2) * nu_p * curl(E) * curl(F)
                        - k2 * (rho / m2) * ((eps_t * E) * F) - k2 * eps_p * u * v / rho)
            a = BilinearForm(X, symmetric=True)
            a += form * dx(bonus_intorder=o['bonus'])
            a.Assemble()
            inv = a.mat.Inverse(X.FreeDofs(), inverse='sparsecholesky')
            t1 = time.time()
            waves = [(tau, l) for tau in (0, 1) for l in range(max(1, abs(m)), L + 1)]
            nw = len(waves)
            cfw = {}
            for (tau, l) in waves:
                er, ep, ez = reg_svwf_cyl(x, y, k, tau, l, m, sqrt)
                cfw[(tau, l)] = (CF((er, ez)), ep)
            fs = []
            for (tau, l) in waves:
                Et, Ep = cfw[(tau, l)]
                f = LinearForm(X)
                if m == 0: f += k2 * chi * (rho * (Et * F) + Ep * v) * dxp
                else: f += k2 * chi * ((rho / (-1j * m)) * (Et * F) + Ep * v) * dxp
                f.Assemble(); fs.append(f.vec)
            # projection functionals g_n' = (-1)^tau' f_n' for m != 0, = f_n' for m = 0 (Psi_{-m} vs Psi_m symmetry)
            sg = np.array([1.0 if m == 0 else (-1.0)**tp for (tp, lp) in waves])
            # incident-incident part: int k^2 chi Psi_n . Psi_{n'bar} rho  (numpy quadrature on the particle elements)
            Vq = np.array([np.array(reg_svwf_cyl(q_rho, q_z, k, tau, l, m, np.sqrt)) for (tau, l) in waves])  # (nw,3,nq)
            sgn = np.array([[1.0, 1.0, 1.0] if m == 0 else ([-1.0, 1.0, -1.0] if tp == 0 else [1.0, -1.0, 1.0])
                            for (tp, lp) in waves])    # Psi_{tau,l,-m}: tau=0 flips (rho,z) comps, tau=1 flips phi comp
            G = np.einsum('aip,ai,bip,p->ab', Vq, sgn, Vq, q_w)
            gfu = GridFunction(X); S = np.zeros((nw, nw), complex); Bs = np.zeros((nw, nw), complex)
            for j in range(nw):
                gfu.vec.data = inv * fs[j]
                for i in range(nw):
                    S[i, j] = sg[i] * InnerProduct(fs[i], gfu.vec, conjugate=False)
                if Ts is not None:
                    Bs[:, j] = _sphere_project(gfu, mpts, prs, pzs, pth, pw, m, k, waves)
            Tm = 2j * k * (G + S)
            for i, (tp, lp) in enumerate(waves):
                for j, (tau, l) in enumerate(waves):
                    T[_idx(tp, lp, m, L), _idx(tau, l, m, L)] = Tm[i, j]
                    if m != 0: T[_idx(tp, lp, -m, L), _idx(tau, l, -m, L)] = (-1) ** (tau + tp) * Tm[i, j]
                    if Ts is not None:
                        Ts[_idx(tp, lp, m, L), _idx(tau, l, m, L)] = Bs[i, j]
                        if m != 0: Ts[_idx(tp, lp, -m, L), _idx(tau, l, -m, L)] = (-1) ** (tau + tp) * Bs[i, j]
            info['times'][m] = (t1 - t0, time.time() - t0); info['ndof'][m] = X.ndof
    info['t_total'] = time.time() - t_start
    if extract == 'sphere': T, Ts = Ts, T
    if extract == 'both': info['T_sphere'] = Ts
    return (T, info) if return_info else T

def _sphere_project(gfu, mpts, prs, pzs, pth, pw, m, k, waves):
    """b_{tau,l} of the scattered field by projection onto outgoing SVWFs on a sphere (Gauss-Legendre in cos theta)."""
    from smuthi.fields.vector_wave_functions import spherical_vector_wave_function as svwf
    Et = gfu.components[0](mpts); u = gfu.components[1](mpts)
    Et = np.asarray(Et).reshape(len(prs), 2); u = np.asarray(u).reshape(len(prs))
    fac = 1.0 if m == 0 else 1.0 / (1j * m)
    Er, Ez, Ep = Et[:, 0] * fac, Et[:, 1] * fac, u / prs
    out = []
    for (tau, l) in waves:
        Fx, Fy, Fz = svwf(prs, np.zeros_like(prs), pzs, k, 3, tau, l, m)   # at phi = 0: (x,y,z) = (rho,phi,z)
        num = np.sum(pw * (Er * np.conj(Fx) + Ep * np.conj(Fy) + Ez * np.conj(Fz)))
        den = np.sum(pw * (np.abs(Fx)**2 + np.abs(Fy)**2 + np.abs(Fz)**2))
        out.append(num / den)
    return np.array(out)

def alpha_l1(shape, n=None, lam=1064.0, setting='fast', L=3, return_T=False, **kw):
    """Screening helper: only the m = 0 and m = +-1 blocks (2 of the L+1 FEM factorisations), enough for a~, the
    Kerker mismatch/phase, the axial ratio, c12 and c13 (not for e_vec/phi/BF, which need all m).
    Returns a~ = -i T(l=1 diagonal) = [e_perp, e_par, m_perp, m_par] (and the partial (L) T if return_T).
    The l = 1 elements do not depend on the truncation L (each column is an independent FEM solve)."""
    T = tmatrix_bor(shape, L=L, n=n, lam=lam, setting=setting, ms=[0, 1], **kw)
    g = lambda t, m: -1j * T[_idx(t, 1, m, L), _idx(t, 1, m, L)]
    a = np.array([g(1, 1), g(1, 0), g(0, 1), g(0, 0)])
    return (a, T) if return_T else a

def describe(shape):
    """JSON-serialisable description of a shape (constructor name + parameters + raw segments)."""
    regs = [dict(segs=[list(s) for s in r.segs], n=None if r.n is None else [complex(r.n).real, complex(r.n).imag],
                 holes=[[list(s) for s in h] for h in r.holes]) for r in shape.regions]
    return dict(name=shape.name, params=shape.params, fuse=getattr(shape, 'fuse', False), regions=regs)

if __name__ == '__main__':
    import argparse, json, sys
    ap = argparse.ArgumentParser(description='BOR-FEM T-matrix. Example: python bor_tmatrix.py cylinder 185 175 --setting accurate')
    ap.add_argument('shape', help='constructor: cylinder, ring, spool, disk_stack, spheroid, superellipsoid, sphere, ...')
    ap.add_argument('args', nargs='*', type=float)
    ap.add_argument('--setting', default='accurate'); ap.add_argument('--L', type=int, default=5)
    ap.add_argument('--lam', type=float, default=1064.0); ap.add_argument('--threads', type=int, default=None)
    ap.add_argument('--out', default=None, help='save T (.npy)')
    a = ap.parse_args()
    shp = globals()[a.shape](*a.args)
    t0 = time.time()
    T, info = tmatrix_bor(shp, L=a.L, lam=a.lam, setting=a.setting, nthreads=a.threads, return_info=True)
    print('%s %s: %d elements, max ndof %d, %.2f s' % (a.shape, a.args, info['ne'], max(info['ndof'].values()), time.time() - t0))
    g = lambda t, m: -1j * T[_idx(t, 1, m, a.L), _idx(t, 1, m, a.L)]
    print('a~ [e_perp, e_par, m_perp, m_par] =', np.round([g(1, 1), g(1, 0), g(0, 1), g(0, 0)], 5))
    if a.L == 5:
        try:
            from tmetrics import metrics_T, summary
            print(summary(metrics_T(T)))
        except Exception as e:
            print('(tmetrics not available: %s)' % e)
    if a.out: np.save(a.out, T)
