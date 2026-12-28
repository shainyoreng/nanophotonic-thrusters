"""Fig. 1c: recoil directionality 2P - 1 of the nanophotonic thruster, of two ideal Kerker dipoles and of
published nanophotonic unit cells.

Library module (imported by plot_fig1.py, which draws the panel with `draw_bars(W, H, compact=True,
sans=False)`): one bar per structure sorted by P, value labels, a dotted line at 1, and an isometric
drawing of each structure, alternating below/above the axis, with its thrust direction n* drawn as an
arrow from its centre.

VALUES.  The bar heights are the entries P of `PARTICLES` below (the plotted quantity is 2P - 1); they are
the results of the computations in data_generation/ (see data_generation/compute_all_directionality.py,
which recomputes every value from the solver outputs in Data/ and writes Results/directionality_numbers.txt).
Each published cell is illuminated with the polarization its paper uses: linear along the paper's axis
(E projected onto the plane normal to k) for Srivastava (E || x), Andren (x), Gao TE (y), Decker (x); one
circular helicity for Wu type I; unpolarized for Paniagua-Dominguez and Norder.  Error = |finest - next|
mesh or grid where two exist; the linear COMSOL cells have one mesh (power balance <= 1.8 %).  Ideal
dipoles: exact.

Reads:  Data/norder_cell_mask_100x100.csv (the Norder et al. unit-cell pattern, for its drawing)
Writes: nothing
"""
import io
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
from contourpy import contour_generator
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch
from matplotlib.transforms import blended_transform_factory
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d import proj3d
from scipy import ndimage

HERE = Path(__file__).resolve().parent
MASK = HERE / "Data" / "norder_cell_mask_100x100.csv"
# colour = material class, on the bars and on the renders.  Checked for colour-vision deficiency
# (OKLab dE x100 between every pair: >= 16.8 normal vision, >= 14.1 simulated protan/deutan/tritan).
MAT_COLOR = {"Si": "#3f6fb5", "SiN": "#a65e3a", "Au": "#d39b2a", "SiO2": "#4fa3a0", "ideal": "#b8bec6"}
MAT_LABEL = {"Si": "Si", "SiN": r"Si$_3$N$_4$", "Au": "Au", "SiO2": r"SiO$_2$", "ideal": "ideal"}
# (SiO2 added for the Srivastava substrate: min OKLab dE x100 over all pairs 15.7 normal, 11.0 simulated CVD)
GREY = np.array([0.66, 0.68, 0.71])
ARROW = "#111111"
ARROW_LW, ARROW_HEAD, ARROW_HALO = 1.45, 7.0, 1.0   # thrust arrow: line width [pt], head size, white halo width [pt]
ERR_SHOW = 0.01                      # draw an error bar only when the 2P - 1 uncertainty is at least this
MEDIUM = (0.86, 0.89, 0.93)


def mat_rgb(mat, lift=0.18):
    """Render base colour: the class colour, lifted slightly toward white so the shading reads."""
    c = np.array(matplotlib.colors.to_rgb(MAT_COLOR[mat]))
    return c + lift * (1 - c)

# --------------------------------------------------------------------------- geometry (nm, z up)


LIGHT = (0.25, -0.55, 0.80)          # key light (world frame): tops brightest, the -y walls mid, the +x walls dark
AMBIENT, DIFFUSE = 0.40, 0.72
DEPTH_CUE = 0.20                      # nearer surfaces up to this much brighter than the farthest ones
CREASE_COS = np.cos(np.radians(25))   # an edge between faces turning by more than this is outlined
OUTLINE_DARK = 0.42                   # outline colour = material colour x this


def normal(p):
    p = np.asarray(p)
    n = np.zeros(3)
    for i in range(len(p)):                         # Newell normal
        a, b = p[i], p[(i + 1) % len(p)]
        n += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])]
    return n / (np.linalg.norm(n) + 1e-30)


def shade_one(n, base, d, t):
    """Lambert shading of a face with unit normal n (turned toward the viewer d), plus a depth cue
    t in [0, 1] (0 = farthest point of the cell, 1 = nearest)."""
    L = np.array(LIGHT) / np.linalg.norm(LIGHT)
    n = n if n @ d >= 0 else -n
    k = (AMBIENT + DIFFUSE * max(0.0, n @ L)) * (1 - DEPTH_CUE * (1 - t))
    return np.clip(base * k, 0, 1)


def subdivide(p, step):
    """Split a planar face into pieces no larger than ~step, so the depth cue grades across it."""
    p = np.asarray(p)
    if len(p) == 4:
        nu = max(1, int(np.ceil(max(np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[3])) / step)))
        nv = max(1, int(np.ceil(max(np.linalg.norm(p[3] - p[0]), np.linalg.norm(p[2] - p[1])) / step)))
        if nu * nv == 1:
            return [p]
        out = []
        for i in range(nu):
            for j in range(nv):
                q = []
                for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                    u, v = u / nu, v / nv
                    q.append((1 - u) * (1 - v) * p[0] + u * (1 - v) * p[1] + u * v * p[2] + (1 - u) * v * p[3])
                out.append(np.array(q))
        return out
    if len(p) > 4:                                    # a disk face: rings of sectors, so the grading is smooth
        c = p.mean(0)
        nr = max(1, int(np.ceil(np.linalg.norm(p - c, axis=1).max() / step)))
        f = np.linspace(0, 1, nr + 1)
        out = []
        for k in range(nr):
            for i in range(len(p)):
                a, b = p[i] - c, p[(i + 1) % len(p)] - c
                out.append(np.array([c + f[k] * a, c + f[k + 1] * a, c + f[k + 1] * b, c + f[k] * b]))
        return out
    return [p]


class Layers(list):
    """Polygons in groups drawn in a fixed order (each group depth-sorted on its own). Used for
    slabs with through-holes, where matplotlib's per-polygon depth sort fails on long thin faces,
    and for cells of two materials (mats: one material key per group; None = the particle's)."""
    mats = None

    def flat(self):
        return [p for g in self for p in g]


def box(x0, x1, y0, y1, z0, z1):
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    f = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    return [v[i] for i in f]


def cylinder(r, z0, z1, n=72, cx=0.0, cy=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = cx + r * np.cos(t), cy + r * np.sin(t)
    top = np.c_[x, y, np.full(n, z1)]
    bot = np.c_[x, y, np.full(n, z0)]
    side = [np.array([bot[i], bot[(i + 1) % n], top[(i + 1) % n], top[i]]) for i in range(n)]
    return [top, bot] + side


def norder_membrane():
    m = np.loadtxt(MASK, delimiter=",")[::-1]              # row 0 -> y = 0
    s = ndimage.gaussian_filter(ndimage.zoom(m, 3, order=1), 1.6)
    h = 3000 / s.shape[0]
    solid = s > 0.5
    faces = {0.0: [], 200.0: []}
    for z in (0.0, 200.0):                                 # top/bottom: one quad per run of solid pixels
        for r in range(solid.shape[0]):
            row = np.r_[0, solid[r].astype(int), 0]
            d = np.diff(row)
            for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
                faces[z].append(np.array([[a * h, r * h, z], [b * h, r * h, z], [b * h, (r + 1) * h, z], [a * h, (r + 1) * h, z]]))
    xs = (np.arange(s.shape[1]) + 0.5) * h
    ys = (np.arange(s.shape[0]) + 0.5) * h
    walls = []
    for line in contour_generator(xs, ys, s).lines(0.5):    # hole walls
        for i in range(len(line) - 1):
            (x0, y0), (x1, y1) = line[i], line[i + 1]
            walls.append(np.array([[x0, y0, 0], [x1, y1, 0], [x1, y1, 200], [x0, y0, 200]]))
    walls += box(0, 3000, 0, 3000, 0, 200)[2:]              # outer side walls
    c = np.array([1500, 1500, 100])
    return Layers([[p - c for p in faces[0.0]], [p - c for p in walls], [p - c for p in faces[200.0]]])


def wu_rods(kind):
    rods = {"I": [(-77.5, 52.5, 155.0, 60.0), (47.5, -112.5, 60.0, 135.0), (-107.5, -112.5, 60.0, 135.0)]}[kind]
    out = []
    for x0, y0, wx, wy in rods:
        out += box(x0, x0 + wx, y0, y0 + wy, -25, 25)
    return out


# --------------------------------------------------------------------------- particles
def sph(t, p):
    t, p = np.radians(t), np.radians(p)
    return np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])


PARTICLES = [   # label lines, P, error, n* (None = no arrow), geometry key
    dict(label=["Ideal in-plane", "Kerker particle"], P=1.000, err=0.0, n=sph(0, 0), geo="inplane", mat="ideal"),
    dict(label=["Reference disk", "(this work)"], P=0.980, err=0.0, n=sph(0, 0), geo="refdisk", mat="Si"),
    dict(label=["Wu et al., type I", "Nat. Nanotechnol.", "17, 477 (2022)"], P=0.872, err=0.0004,
         n=sph(73.5, 178.3), geo="wuI", mat="Au"),   # one circular helicity, as in the paper (COMSOL 7/10 nm); the other
                                                  # helicity gives the same P with n* mirrored in z
    dict(label=["Norder et al.", "Nat. Commun.", "16, 2753 (2025)"], P=0.6446, err=0.0003, n=sph(90, -56.0),
         geo="norder", mat="SiN", rot=90),   # drawn turned 90 deg about z (with n*) so the arrow reads; norder_dda_recoil.py, grids 20/25 nm
    dict(label=["Andrén et al.", "Nat. Nanotechnol.", "16, 970 (2021)"], P=0.6208, err=0.0, n=sph(4.8, 180), geo="andren",
         mat="Si"),   # E || x, along the blocks; COMSOL m1 in n = 1.45
    dict(label=["Gao et al.", "Nat. Commun.", "15, 4203 (2024)"], P=0.6083, err=0.0, n=sph(0.9, 180), geo="gao",
         mat="SiN"),  # TE cell, E || y along the ridges; COMSOL m1
    dict(label=["Decker et al.", "Adv. Opt. Mater.", "3, 813 (2015)"], P=0.5997, err=0.0003, n=sph(90, 90), geo="decker",
         mat="Si"),   # E || x; cell_dda_recoil.py, grids 7.33/11 nm; n* = +-y (perpendicular to E)
    dict(label=["Srivastava et al.", "Opt. Express", "32, 1756 (2024)"], P=0.6077, err=0.0, n=sph(91.3, 84.6),
         geo="srivastava", mat="Si"),   # E || x across the ridges; COMSOL m1; n* (+0.094, -0.995, +0.023) in the
                                        # cell frame, drawn turned 180 deg about x with the cell (y, z -> -y, -z)
    dict(label=["Paniagua-Domínguez et al.", "Nano Lett.", "18, 2124 (2018)"], P=0.7502, err=0.0013,
         n=sph(30.5, 180), geo="paniagua", mat="Si"),   # COMSOL meshes m2/m1 (make_comsol_cell_recoil_java.py);
                                                        # n* and its z-mirror are equivalent (mirror-symmetric cell)
    dict(label=["Ideal Kerker", "particle"], P=0.500, err=0.0, n=None, geo="sphere", mat="ideal"),
]


def geometry(key):
    """-> (solid polys, translucent medium polys, half-size used for the arrow length)."""
    if key == "refdisk":
        return cylinder(165.5, -102.5, 102.5), [], 200
    if key == "wuI":
        return wu_rods("I"), box(-150, 150, -155, 155, -80, 80), 160
    if key == "norder":
        return norder_membrane(), [], 1500
    if key == "andren":
        solid = box(-360, -90, -100, 100, -230, 230) + box(-40, 360, -100, 100, -230, 230)
        return solid, box(-470, 470, -210, 210, -320, 320), 330
    if key == "gao":
        solid = box(-800, 800, -800, 800, -100, 100) + box(-500, 100, -800, 800, 100, 500) \
            + box(290, 490, -800, 800, 100, 500)
        return solid, [], 800
    if key == "decker":
        return cylinder(242, -110, 110), box(-370, 370, -370, 370, -220, 220), 300
    if key == "paniagua":                              # two Si cylinders, 250 nm tall, axes along z
        return cylinder(75, -125, 125, cx=-95) + cylinder(95, -125, 125, cx=125), [], 230
    if key == "srivastava":                            # Si ridges on a SiO2 slab, drawn ridges up (the cell
        lay = Layers([box(-1120, 1120, -1120, 1120, -500, 0),      # turned 180 deg about x, n* with it)
                      box(-900, -140, -1120, 1120, 0, 800) + box(190, 730, -1120, 1120, 0, 800)])
        lay.mats = ["SiO2", None]
        return lay, [], 1000
    if key == "inplane":
        return cylinder(1.0, -0.06, 0.06), [], 1.0
    raise KeyError(key)


VIEW_ELEV, VIEW_AZIM = 24.0, -58.0
SHOW_MEDIUM = False                   # the embedding medium (HSQ, SiO2, n = 1.66) is not drawn


def view_basis():
    """Orthographic view (matplotlib's elev/azim convention): screen x, screen y, toward the viewer."""
    a, e = np.radians(VIEW_AZIM), np.radians(VIEW_ELEV)
    d = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    ex = np.array([-np.sin(a), np.cos(a), 0.0])
    ey = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])
    return ex, ey, d


def scene(part):
    """The cell as 2D vector polygons, back to front: list of (polys2d, facecolors, edgecolors, lw, alpha),
    plus arrows [(p0, p1, colour, kind)], text, and the 2D bounds.  Painter's algorithm per group (holed
    slabs: bottom, walls, top in that order), the translucent medium last."""
    ex, ey, d = view_basis()
    P2 = lambda q: np.c_[np.asarray(q) @ ex, np.asarray(q) @ ey]
    key, base = part["geo"], mat_rgb(part["mat"])
    layers, arrows, texts = [], [], []
    if key == "sphere":
        th, ph = np.linspace(0, np.pi, 25), np.linspace(0, 2 * np.pi, 49)
        polys = []
        for i in range(24):
            for j in range(48):
                q = [[np.sin(t) * np.cos(f), np.sin(t) * np.sin(f), np.cos(t)]
                     for t, f in ((th[i], ph[j]), (th[i + 1], ph[j]), (th[i + 1], ph[j + 1]), (th[i], ph[j + 1]))]
                polys.append(np.array(q))
        polys = [q for q in polys if q.mean(0) @ d > -0.05]          # the front half
        groups, medium, half = [polys], [], 1.0
        gmats = None
    else:
        solid, medium, half = geometry(key)
        groups = list(solid) if isinstance(solid, Layers) else [solid]
        gmats = solid.mats if isinstance(solid, Layers) and solid.mats else None
    nstar = None if part["n"] is None else np.asarray(part["n"], float)
    if part.get("rot"):                                  # a view rotation about z, applied to the cell and n*
        c, s_ = np.cos(np.radians(part["rot"])), np.sin(np.radians(part["rot"]))
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
        groups = [[np.asarray(q) @ Rz.T for q in g] for g in groups]
        medium = [np.asarray(q) @ Rz.T for q in medium]
        nstar = None if nstar is None else Rz @ nstar
    allpts = []
    groups = [[np.asarray(q, float) for q in g] for g in groups]
    every = np.concatenate([q for g in groups for q in g])
    span3 = np.ptp(every, axis=0).max()
    dep = every @ d
    dmin, dmax = dep.min(), dep.max()
    tcue = lambda q: (q.mean(0) @ d - dmin) / (dmax - dmin + 1e-30)
    # outlines: creases (faces turning by > 25 deg), folds (silhouettes of curved walls), and the free
    # edges of walls; each is drawn in the group of its latest face, right after its nearest face there
    nrm = [[normal(q) for q in g] for g in groups]
    key3 = lambda v: tuple(np.round(v, 3))
    edges = {}
    for gi, g in enumerate(groups):
        for fi, q in enumerate(g):
            for i in range(len(q)):
                a, b = key3(q[i]), key3(q[(i + 1) % len(q)])
                if a != b:
                    edges.setdefault((min(a, b), max(a, b)), []).append((gi, fi))
    lines = [[] for _ in groups]                       # per group: (depth, segment)
    for (a, b), fl in edges.items():
        a3, b3 = np.array(a), np.array(b)
        if len(fl) == 1:
            gi, fi = fl[0]
            draw = abs(nrm[gi][fi][2]) < 0.3 or key == "sphere"
        else:
            n1, n2 = nrm[fl[0][0]][fl[0][1]], nrm[fl[1][0]][fl[1][1]]
            draw = abs(n1 @ n2) < CREASE_COS
            if not draw:                               # a fold: both faces project to the same side
                e2 = P2([b3])[0] - P2([a3])[0]
                s = []
                for g_, f_ in fl[:2]:
                    w2 = P2([groups[g_][f_].mean(0)])[0] - P2([a3])[0]
                    s.append(e2[0] * w2[1] - e2[1] * w2[0])
                draw = s[0] * s[1] > 0
        if draw:
            gi = max(g_ for g_, _ in fl)
            dd = max(groups[g_][f_].mean(0) @ d for g_, f_ in fl if g_ == gi) + 1e-6 * span3
            lines[gi].append((dd, np.array([a3, b3])))
    for gi, g in enumerate(groups):
        gbase = mat_rgb(gmats[gi]) if gmats and gmats[gi] else base
        dark = np.clip(gbase * OUTLINE_DARK, 0, 1)
        items = [(q.mean(0) @ d, 0, fi) for fi, q in enumerate(g)] + [(dd, 1, li) for li, (dd, _) in enumerate(lines[gi])]
        items.sort(key=lambda it: (it[0], it[1]))     # far first; an outline after its face
        polys, fcs, ecs, lws = [], [], [], []
        for _, kind, idx in items:
            if kind == 0:
                for sq in subdivide(g[idx], span3 / 14):
                    c = shade_one(nrm[gi][idx], gbase, d, tcue(sq))
                    polys.append(P2(sq)); fcs.append((*c, 1.0)); ecs.append((*c, 1.0)); lws.append(0.25)
            else:
                polys.append(P2(lines[gi][idx][1])); fcs.append((0, 0, 0, 0)); ecs.append((*dark, 1.0)); lws.append(0.55)
        layers.append((polys, fcs, ecs, np.array(lws), 1.0))
        allpts += g
    if medium and SHOW_MEDIUM:
        mg = sorted(medium, key=lambda q: np.asarray(q).mean(0) @ d)
        layers.append(([P2(q) for q in mg], [(*MEDIUM, 0.18)] * len(mg), [(0.55, 0.65, 0.75, 0.55)] * len(mg), 0.3, None))
        allpts += [np.asarray(q) for q in mg]
    if part["n"] is not None:
        L = 1.25 * half if key not in ("norder", "gao") else 1.05 * half
        if key == "inplane":
            L = 1.6
        tip = L * nstar
        arrows.append((P2([[0, 0, 0]])[0], P2([tip])[0], ARROW, "thrust"))
        allpts.append(tip[None, :])
    pts2 = P2(np.concatenate(allpts))
    lo, hi = pts2.min(0), pts2.max(0)
    if texts:
        lo[1] = min(lo[1], texts[0][0][1] - 0.15)
    return layers, arrows, texts, (lo, hi)


def draw_cell(ax, part, scale=1.0):
    """Draw one cell, vector, into a bare axes sized to it."""
    from matplotlib.collections import PolyCollection
    layers, arrows, texts, (lo, hi) = scene(part)
    for polys, fc, ec, lw, alpha in layers:
        ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors=ec, linewidths=lw * scale))
    span = (hi - lo).max()
    for p0, p1, col, kind in arrows:
        thrust = kind == "thrust"
        lw = (ARROW_LW if thrust else 0.6) * scale
        ar = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=(ARROW_HEAD if thrust else 4.5) * scale,
                             lw=lw, color=col, zorder=10, shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt")
        if thrust:                                       # a white halo so the arrow reads over dark faces
            ar.set_path_effects([patheffects.withStroke(linewidth=lw + ARROW_HALO * scale, foreground="white"),
                                 patheffects.Normal()])
        ax.add_patch(ar)
    for (x, y), t in texts:
        ax.text(x, y, t, ha="center", va="center", fontsize=4.5 * scale, color="0.3")
    pad = 0.03 * span
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    return (hi[1] - lo[1] + 2 * pad) / (hi[0] - lo[0] + 2 * pad)      # height / width


def cell_aspect(part):
    _, _, _, (lo, hi) = scene(part)
    return (hi[1] - lo[1]) / (hi[0] - lo[0])


# --------------------------------------------------------------------------- figure
def draw_bars(W, H, compact=False, sans=True):
    """The bar chart in a W x H inch figure.  compact=True (Fig. 1c's narrow panel): no article labels
    (they are in the caption), smaller type, the material legend inside the axes."""
    if sans:
        matplotlib.rcParams.update({"font.family": "DejaVu Sans"})
    matplotlib.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fs = dict(val=5.6, lab=5.2, axis=6.8, tick=6.0, leg=5.8) if compact else dict(val=7.5, lab=6.0, axis=8, tick=8, leg=7.5)
    parts = sorted(PARTICLES, key=lambda p: -p["P"])
    n = len(parts)
    fig = plt.figure(figsize=(W, H))
    if compact:                       # fixed margins in inches (room for the drawings); extra height goes to the axes
        m_bot, m_top = 0.459, 0.425
        rect = [0.15, m_bot / H, 0.83, 1 - (m_bot + m_top) / H]
    else:
        rect = [0.10, 0.265, 0.88, 0.45]
    ax = fig.add_axes(rect)
    x = np.arange(n)
    P = np.array([2 * p["P"] - 1 for p in parts]); E = np.array([2 * p["err"] for p in parts])   # 2P - 1
    ax.bar(x, P, width=0.86, color=[MAT_COLOR[p["mat"]] for p in parts], zorder=2)
    has = E >= ERR_SHOW              # uncertainties below ERR_SHOW (in 2P - 1) are not drawn
    ax.errorbar(x[has], P[has], yerr=E[has], fmt="none", ecolor="0.25", elinewidth=0.9, capsize=2.5, zorder=3)
    for xi, p, e in zip(x, P, E):
        ax.text(xi, p + (e if e >= ERR_SHOW else 0) + 0.015, f"{p:.2f}", ha="center", va="bottom", fontsize=fs["val"])
    for xi, part in zip(x, parts):                   # mark this work's bar
        if part["geo"] == "refdisk":
            ax.text(xi, P[xi] / 2, "this work", rotation=90, ha="center", va="center", color="white",
                    fontsize=fs["val"] + (0.4 if compact else 1.0), fontweight="bold", zorder=4)
    ax.axhline(1, color="0.55", ls=":", lw=0.8 if compact else 1.0, zorder=1)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, 1.12)
    ax.set_xticks([])
    ax.set_yticks([0, 0.5, 1.0] if compact else np.arange(0, 1.01, 0.2))
    ax.tick_params(labelsize=fs["tick"], length=2 if compact else 3.5, width=0.5 if compact else 0.8, pad=1.5)
    ax.set_ylabel("Directionality", fontsize=fs["axis"], labelpad=2 if compact else 4)   # the quantity is 2P - 1
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    if compact:
        for s_ in ("left", "bottom"):
            ax.spines[s_].set_linewidth(0.5)

    tr = blended_transform_factory(ax.transData, fig.transFigure)
    slot_in = rect[2] * W / (n + 0.2)                      # one bar slot in inches
    ax_bot, ax_top = rect[1], rect[1] + rect[3]
    gap = 0.035 * 5.6 / H                                 # the spacing of the drawings, constant in inches
    h_cap = 0.34 if compact else 9.9                  # compact: the room above and below the axes [in]

    def label_top_fig(i):                                # top of bar i's value label, figure fraction
        y = ax.transData.transform((0, P[i] + (E[i] if E[i] >= ERR_SHOW else 0) + (0.11 if compact else 0.085)))[1]
        return fig.transFigure.inverted().transform((0, y))[1]

    y_row = max(label_top_fig(i) for i in range(1, n, 2)) + 0.45 * gap   # bottom of the upper drawings

    def cell_h_fig(part):                                # a drawing's height, figure fraction (as in the loop)
        w_in = (1.9 if compact else 1.3) * slot_in
        return min(cell_aspect(part) * w_in, (1.0 if compact else 0.9) * w_in, h_cap) / H

    y_low = ax_bot - 0.45 * gap - max(cell_h_fig(parts[i]) for i in range(0, n, 2)) / 2   # centre line, lower row
    for i, part in enumerate(parts):
        w_in = (1.9 if compact else 1.3) * slot_in        # compact: the up/down alternation leaves room
        h_in = min(cell_aspect(part) * w_in, (1.0 if compact else 0.9) * w_in, h_cap)
        w_in = h_in / cell_aspect(part)                   # tall cells: capped by height
        h_fig = h_in / H
        below = i % 2 == 0
        lab_gap = 0.008 * 5.6 / H
        if below:                                         # one row under the axis, centred on a common line
            yc = y_low
            ax.annotate("", xy=(i, ax_bot - 0.06 * gap), xytext=(i, yc + h_fig / 2 + 0.05 * gap), xycoords=tr, textcoords=tr,
                        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5))
            ytxt, va = yc - h_fig / 2 - lab_gap, "top"
        else:                                             # one row, just above the highest upper value label
            y_lab = label_top_fig(i)
            yc = y_row + h_fig / 2
            ax.annotate("", xy=(i, y_lab), xytext=(i, yc - h_fig / 2 - 0.05 * gap), xycoords=tr, textcoords=tr,
                        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.5))
            ytxt, va = yc + h_fig / 2 + lab_gap, "bottom"
        xc = fig.transFigure.inverted().transform(ax.transData.transform((i, 0)))[0]
        cax = fig.add_axes([xc - w_in / W / 2, yc - h_fig / 2, w_in / W, h_fig])
        draw_cell(cax, part, scale=0.8 if compact else 1.25)
        if not compact:                                   # Fig. 1 (compact): the articles are in the caption
            t = fig.text(0, ytxt, "\n".join(part["label"]), ha="center", va=va, fontsize=fs["lab"],
                         linespacing=1.1, transform=tr)
            t.set_x(i)
    from matplotlib.patches import Patch
    hs, ls = [Patch(color=MAT_COLOR[m]) for m in MAT_COLOR], [MAT_LABEL[m] for m in MAT_COLOR]
    if compact:                       # inside the axes, over the short bars on the right
        ax.legend(hs, ls, loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, fontsize=fs["leg"], frameon=True,
                  facecolor="white", edgecolor="none", framealpha=1.0, handlelength=0.9, handleheight=0.7,
                  columnspacing=0.8, handletextpad=0.35, borderpad=0.3, labelspacing=0.25).set_zorder(10)
    else:
        fig.legend(hs, ls, loc="upper center", ncol=5, frameon=False, fontsize=fs["leg"],
                   bbox_to_anchor=(0.56, 0.0), handlelength=1.2, columnspacing=1.8, handletextpad=0.4)
    return fig, parts
