"""Figure 2 of the paper: the self-stabilizing sail design (independent thrusters).

One TikZ picture, single column (~88 mm), 2 x 2:

  a  Layout      top view of the circular sail in the beam footprint; every thruster axis leans toward the
                 sail centre (its top face shifted that way, as in Fig. 1a); inset: theta and d
  b  Centered    a row of thrusters through the centre (x cross-section), beam arrows following the
                 Gaussian profile, the force on every thruster and the net force (along z)
  c  Tilted      the same row turned by beta about y: the forces on the lowered side lie closer to the sail
                 normal, the torque opposes beta
  d  Displaced   the same row shifted by delta along x: the brighter side pushes harder, the net force
                 leans back toward the beam axis, and the sail is tipped (torque)

The figure is a schematic, but every arrow is computed: the force on each thruster is that of an isolated
thruster (uniaxial dipoles p = alpha_e E, m = alpha_m B with the polarizabilities of Table 1,
F/(I/c) = sigma_ext z - sigma_mom), averaged over the two polarizations of the unpolarized beam, times the
local intensity of a Gaussian beam drawn W_D lattice periods wide (the simulations' beam is far wider; drawn
narrow so the profile shows). The parameters of the drawing are exaggerated for legibility and are NOT those
of the simulated sails: thrusters tilted THETA_DEG = 45 deg toward the centre, sail tilt BETA_DEG = 20 deg,
displacement DELTA_D = 0.8 periods; the lateral force components are drawn LATERAL_X times their size
(FNET_LEAN_X times for the net force in d). Every sign comes from the computation (printed, and written to
the numbers file).

Reads:   ../Fig1/thruster_scheme.py   (imported: particle(), _dipoles_for(), POLARIZATIONS; through it
                                       simulation/configs/optimized_disk_config.py)
         ../Fig1/thruster_scheme.tex  (its LaTeX preamble: colours, the thruster macros, arrow styles)
         No data files.
Writes:  Results/fig2.tex, Results/fig2.pdf, Results/fig2.png (400 dpi preview), Results/fig2_numbers.txt
Run:     python plot_fig2.py        (no arguments; a few seconds)
Tools:   numpy; pdflatex with standalone, TikZ (arrows.meta, calc), amsmath, bm, newtxtext/newtxmath
         (falls back to mathptmx); pdftoppm (poppler) for the PNG preview.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FIG1 = HERE.parent / "Fig1"
sys.path.insert(0, str(FIG1))
import thruster_scheme as F1  # noqa: E402

FIG1_TEX = FIG1 / "thruster_scheme.tex"       # its preamble is reused
OUT = HERE / "Results"
STEM = "fig2"

THETA_DEG = 45.0              # disk axis tilt toward the sail centre
XS = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])   # the row, in lattice periods: the lattice's own sites
                                                    # along the cut, the centre one empty (as in (a))
W_D = 4.0                     # drawn beam 1/e^2 radius, in lattice periods
BETA_DEG = 20.0               # (c) the tilt shown
DELTA_D = 0.8                 # (d) the displacement shown, in lattice periods
LATERAL_X = 3.0               # lateral force components drawn this many times their size
FNET_LEAN_X = 5.0         # (d) F_net's lateral component drawn x this (instead of LATERAL_X)

# drawing (cm)
PITCH = 0.5                   # lattice period in the side views
DSCALE = 0.8                  # \SiDisk scale in the side views
F_CM = 2.0                    # cm per unit F/(I/c) [um^2], per disk
FNET_CM = 0.55                # cm per unit, net force
PW, PH = 4.3, 4.05            # panel width, height
COLS, ROW_Y = (0.0, 4.5), (4.25, 0.0)


# ==== physics =====================================================================================
P = F1.particle()
K = 2 * np.pi / P["lam"]


def disk_force(n):
    """F/(I/c) [um^2] of one isolated disk with axis n, averaged over the two polarizations."""
    out = []
    for e, b in F1.POLARIZATIONS:
        p, m = F1._dipoles_for(P, n, e, b)
        s_ext = 4 * np.pi * K * np.imag(np.conj(e) @ p + np.conj(b) @ m)
        s_mom = 8 * np.pi / 3 * K ** 4 * np.real(np.cross(p, np.conj(m)))
        out.append(s_ext * np.array([0.0, 0.0, 1.0]) - s_mom)
    return np.mean(out, axis=0)


def Ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def row(beta=0.0, delta=0.0):
    """Positions (lab, periods, relative to the BEAM axis) and forces of the row's disks; net force and
    torque about the sail centre. beta > 0 lowers +x (rotation about +y)."""
    th = np.radians(THETA_DEG)
    pos, forces = [], []
    for x in XS:
        n0 = np.array([-np.sign(x) * np.sin(th), 0.0, np.cos(th)])   # axis leaning toward the centre
        r = Ry(beta) @ np.array([x, 0.0, 0.0])
        n = Ry(beta) @ n0
        I = np.exp(-2 * (r[0] + delta) ** 2 / W_D ** 2)
        pos.append(r + np.array([delta, 0.0, 0.0]))
        forces.append(I * disk_force(n))
    pos, forces = np.array(pos), np.array(forces)
    c = np.array([delta, 0.0, 0.0])
    return pos, forces, forces.sum(0), np.cross(pos - c, forces).sum(0)


# ==== TikZ ========================================================================================
def fmt(v):
    return f"{v:.4f}"


def side_panel(x0, y0, title, beta=0.0, delta=0.0, mark=None, axes=False):
    """One side view; returns TikZ. The beam axis is at the panel centre shifted left by delta/2 (so a
    displaced sail still fits), the sail at its own centre."""
    pos, forces, Fn, tau = row(np.radians(beta), delta)
    cx = x0 + PW / 2 - 0.5 * delta * PITCH          # beam axis
    sx = cx + delta * PITCH                          # sail centre
    my = y0 + 1.55                                   # membrane height
    half = (XS.max() + 0.55) * PITCH


    def beam_top(x):
        """Top of the beam arrows: one flat front, just under the sail's lowest point (a tilted sail's
        lowered end) -- 0.42 below an untilted membrane, 0.1 below a tilted one's end."""
        if beta == 0:
            return my - 0.42
        return my - half * np.sin(np.radians(beta)) - 0.1

    by = beam_top(cx)
    L = [f"\\node[ptl,text height=1.6ex] at ({fmt(x0)},{fmt(y0 + PH)}) {{{title}}};"]
    if axes:                                         # x-z axes once, for (b)-(d), in (b)'s top-right corner
        ox, oy = x0 + PW - 0.62, y0 + PH - 0.88
        L.append(f"\\draw[ax] ({fmt(ox)},{fmt(oy)}) -- ++(0.4,0) node[right,lab,inner sep=1pt]{{$x$}};")
        L.append(f"\\draw[ax] ({fmt(ox)},{fmt(oy)}) -- ++(0,0.4) node[above,lab,inner sep=1pt]{{$z$}};")
    # the beam: arrows whose length and weight follow the Gaussian profile
    for xb in np.arange(-1.75, 1.7501, 0.25):
        x = cx + xb
        I = np.exp(-2 * (xb / PITCH) ** 2 / W_D ** 2)
        yt = beam_top(x)
        L.append(f"\\draw[beamarr,draw=beamR!{100 * I:.0f}!beamO,line width={0.3 + 0.9 * I:.2f}pt] "
                 f"({fmt(x)},{fmt(yt - 0.12 - 0.85 * I)}) -- ({fmt(x)},{fmt(yt)});")
    b = np.radians(beta)
    e1 =(sx - half * np.cos(b), my + half * np.sin(b))
    e2 = (sx + half * np.cos(b), my - half * np.sin(b))
    if mark == "beta":                               # the untilted reference and beta
        rb = half + 0.3                              # beta at the raised (left) end, beyond the last disk
        L.append(f"\\draw[guide] ({fmt(sx - rb - 0.12)},{fmt(my)}) -- ({fmt(sx + half + 0.1)},{fmt(my)});")
        L.append(f"\\draw[line width=0.4pt] ([shift={{({fmt(sx)},{fmt(my)})}}]{180 - beta:.1f}:{fmt(rb)}) "
                 f"arc[start angle={180 - beta:.1f},end angle=180,radius={fmt(rb)}];")
        L.append(f"\\node[lab] at ([shift={{({fmt(sx)},{fmt(my)})}}]{180 - beta / 2:.1f}:{fmt(rb + 0.2)}) {{$\\beta$}};")
        # the sail line, extended (thin) from its raised end to the arc, so both arms of beta meet it
        L.append(f"\\draw[guide] ({fmt(e1[0])},{fmt(e1[1])}) -- "
                 f"([shift={{({fmt(sx)},{fmt(my)})}}]{180 - beta:.1f}:{fmt(rb + 0.08)});")
    if mark == "delta":                              # the beam axis, the sail axis and delta
        L.append(f"\\draw[guide] ({fmt(cx)},{fmt(by - 1.0)}) -- ({fmt(cx)},{fmt(y0 + PH - 0.45)});")
        L.append(f"\\draw[dotl] ({fmt(sx)},{fmt(my - 0.15)}) -- ({fmt(sx)},{fmt(y0 + PH - 0.45)});")
        yd = y0 + PH - 0.62
        L.append(f"\\draw[dim] ({fmt(cx)},{fmt(yd)}) -- ({fmt(sx)},{fmt(yd)}) node[midway,above=0pt,lab]{{$\\delta$}};")
    else:
        L.append(f"\\draw[guide] ({fmt(cx)},{fmt(by - 1.0)}) -- ({fmt(cx)},{fmt(by + 0.02)});")
    L.append(f"\\draw[barG,line width=2.2pt,line cap=round] ({fmt(e1[0])},{fmt(e1[1])}) -- ({fmt(e2[0])},{fmt(e2[1])});")
    ns = np.array([np.sin(b), np.cos(b)])           # the sail normal, in the drawing
    # F_perp = the DRAWN arrow's projection on the sail normal, so each band ends at the foot of the
    # perpendicular from its own arrow's tip (the arrows' lateral exaggeration carries over to it)
    fn_draw = LATERAL_X * forces[:, 0] * ns[0] + forces[:, 2] * ns[1]
    for k, ((px, _, pz), f, xb) in enumerate(zip(pos, forces, XS)):
        X, Y = cx + px * PITCH, my + pz * PITCH
        rot = np.sign(xb) * THETA_DEG - beta        # CCW from vertical: right-hand disks lean left (inward)
        L.append(f"\\SiDisk[{DSCALE}]{{({fmt(X)},{fmt(Y)})}}{{{rot:.2f}}}")
        L.append(f"\\DiskPoint{{{DSCALE}}}{{({fmt(X)},{fmt(Y)})}}{{{rot:.2f}}}{{1}}{{T}}")
        if mark == "beta":                          # the force's part along the sail normal: the torque's source
            # a thin violet arrow along the normal, its foot set a little along the sail so it does not
            # hide under the force arrow (which lies on its left: its lateral part points less to +x)
            fn = fn_draw[k] * F_CM
            off = (0.085 if xb > 0 else 0.0) * np.array([np.cos(b), -np.sin(b)])   # right side only
            L.append(f"\\draw[farr,draw=perpV] ($(T)+({fmt(off[0])},{fmt(off[1])})$) -- ++({fmt(fn * ns[0])},{fmt(fn * ns[1])});")
            if k == int(np.argmax(fn_draw)):        # labelled once, beside the longest one
                L.append(f"\\node[lab,text=perpV!85!black,anchor=south west,inner sep=1pt] at ($(T)+({fmt(off[0] + fn * ns[0] + 0.01)},{fmt(off[1] + fn * ns[1] + 0.01)})$) {{$F_\\perp$}};")
        L.append(f"\\draw[farr] (T) -- ++({fmt(LATERAL_X * f[0] * F_CM)},{fmt(f[2] * F_CM)});")
    # the net force, from the sail centre
    L.append(f"\\draw[netarr,draw=forceG!70!black] ({fmt(sx)},{fmt(my + 0.05)}) -- "
             f"++({fmt((FNET_LEAN_X if mark == 'delta' else LATERAL_X) * Fn[0] * FNET_CM)},{fmt(Fn[2] * FNET_CM)}) "
             + ("" if mark == "delta" else "node[above,lab,text=forceG!70!black,inner sep=1pt]{$\\bm F_{\\rm net}$}")
             + ";")
    if mark == "delta":                              # (d): right of the dotted sail axis, clear of both axes
        tip_y = my + 0.05 + Fn[2] * FNET_CM
        L.append(f"\\node[lab,text=forceG!70!black,anchor=west,inner sep=1pt] at ({fmt(sx + 0.05)},{fmt(tip_y - 0.12)}) "
                 "{$\\bm F_{\\rm net}$};")
    # the torque about y: a curved arrow ABOVE the sail, clear of the beam (tau_y > 0 lowers +x: clockwise
    # here). Both over the sail's right end, top right ((d) steeper: its sail sits at the figure's edge).
    # The sense comes from tau's sign.
    if mark in ("beta", "delta"):
        r0 = half + (0.28 if mark == "beta" else 0.18)
        span = (-4.0, 24.0) if mark == "beta" else (18.0, 44.0)
        ccw = tau[1] < 0
        a0, a1 = span if ccw else span[::-1]
        L.append(f"\\draw[-{{Stealth[length=2.2mm,width=1.8mm]}},line width=1.2pt,draw=black!80] "
                 f"([shift={{({fmt(sx)},{fmt(my)})}}]{a0:.0f}:{fmt(r0)}) arc[start angle={a0:.0f},end angle={a1:.0f},radius={fmt(r0)}];")
        L.append(f"\\node[lab] at ([shift={{({fmt(sx)},{fmt(my)})}}]{0.5 * (a0 + a1):.0f}:{fmt(r0 + 0.25)}) {{$\\tau$}};")
    return "\n".join(L), dict(pos=pos, forces=forces, F=Fn, tau=tau)


def top_panel(x0, y0):
    """(a): the sail from above in the beam footprint, and the theta / d inset."""
    R, p = 1.55, 0.34
    cx, cy = x0 + 1.75, y0 + 2.0
    L = ["\\def\\ta{0.105}\\def\\tdh{0.085}",
         f"\\shade[inner color=beamR!45,outer color=white] ({fmt(cx)},{fmt(cy)}) circle ({fmt(R * W_D / (XS.max() + 0.5) + 0.45)});",
         # the sail face lets the beam footprint show through
         f"\\fill[sailFace,fill opacity=0.72,draw=sailEdge,line width=0.5pt] ({fmt(cx)},{fmt(cy)}) circle ({fmt(R)});"]
    n = int(R / p) + 1
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = i * p, j * p
            if (i == 0 and j == 0) or np.hypot(x, y) > R - 0.14:   # outermost rows/columns: 3 disks each
                continue
            L.append(f"\\TopDisk{{{fmt(cx + x)}}}{{{fmt(cy + y)}}}{{{np.degrees(np.arctan2(y, x)):.2f}}}")
    # the row of (b)-(d)
    L.append(f"\\draw[guide] ({fmt(cx - R - 0.25)},{fmt(cy)}) -- ({fmt(cx + R + 0.25)},{fmt(cy)});")
    # axes
    ox, oy = x0 + PW - 0.62, y0 + PH - 0.88         # top right, as in (b)-(d)
    L.append(f"\\draw[ax] ({fmt(ox)},{fmt(oy)}) -- ++(0.45,0) node[right,lab,inner sep=1pt]{{$x$}};")
    L.append(f"\\draw[ax] ({fmt(ox)},{fmt(oy)}) -- ++(0,0.45) node[above,lab,inner sep=1pt]{{$y$}};")
    # inset: a cut through two disks right of the centre, theta and d
    ix, iy, iw, ih = x0 + 2.95, y0 - 0.02, 1.35, 1.46
    L.append(f"\\draw[fill=white,draw=black!40,line width=0.4pt,rounded corners=2pt] ({fmt(ix)},{fmt(iy)}) rectangle ++({fmt(iw)},{fmt(ih)});")
    my = iy + 0.57                                  # room below the d label
    L.append(f"\\draw[barG,line width=1.6pt] ({fmt(ix + 0.08)},{fmt(my)}) -- ({fmt(ix + iw - 0.08)},{fmt(my)});")
    for k, xd in enumerate((ix + 0.38, ix + 0.98)):
        L.append(f"\\SiDisk[0.62]{{({fmt(xd)},{fmt(my)})}}{{{THETA_DEG:.0f}}}")
        if k == 1:
            L.append(f"\\DiskPoint{{0.62}}{{({fmt(xd)},{fmt(my)})}}{{{THETA_DEG:.0f}}}{{0.5}}{{C}}")
            L.append("\\draw[dotl] (C) -- ++(0,0.62);")
            L.append(f"\\draw[naxis] (C) -- ++({{-0.5*sin({THETA_DEG:.0f})}},{{0.5*cos({THETA_DEG:.0f})}}) node[left=-1pt,lab,text=axisB]{{$\\hat{{\\bm n}}$}};")
            L.append(f"\\draw[line width=0.35pt] ($(C)+(90:0.38)$) arc[start angle=90,end angle={90 + THETA_DEG:.0f},radius=0.46];")
            L.append(f"\\node[lab] at ($(C)+({90 + THETA_DEG / 2:.0f}:0.66)$) {{$\\theta$}};")
    L.append(f"\\draw[dim] ({fmt(ix + 0.38)},{fmt(my - 0.2)}) -- ({fmt(ix + 0.98)},{fmt(my - 0.2)}) node[midway,below=-0.5pt,lab]{{$d$}};")
    L.append(f"\\node[ptl,text height=1.6ex] at ({fmt(x0)},{fmt(y0 + PH)}) {{a}};")   # last: over the footprint
    return "\n".join(L)


def build():
    src = FIG1_TEX.read_text(encoding="utf-8")
    preamble = src[src.index("\\documentclass"):src.index("\\begin{document}")]
    a = top_panel(COLS[0], ROW_Y[0])
    # bold lowercase letters, no titles (as Figs. 1 and 3)
    b, nb = side_panel(COLS[1], ROW_Y[0], "b", axes=True)
    c, nc = side_panel(COLS[0], ROW_Y[1], "c", beta=BETA_DEG, mark="beta")
    d, nd = side_panel(COLS[1], ROW_Y[1], "d", delta=DELTA_D, mark="delta")
    tex = ("% ============================================================================\n"
           "%  Figure 2: the self-stabilizing sail design (single column).\n"
           "%  GENERATED by plot_fig2.py -- edit there.\n"
           "%  Preamble (colours, disk macros, styles) from ../Fig1/thruster_scheme.tex.\n"
           "% ============================================================================\n"
           + preamble + f"\\def\\thd{{{THETA_DEG:g}}}  % this figure's tilt (\\TopDisk reads it)\n"
           + "\\definecolor{perpV}{RGB}{122,72,168}  % (c) the forces' parts along the sail normal\n"
           + "\\begin{document}\n\\begin{tikzpicture}\n"
           + "\n% (a)\n" + a + "\n% (b)\n" + b + "\n% (c)\n" + c + "\n% (d)\n" + d
           + "\n\\end{tikzpicture}\n\\end{document}\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{STEM}.tex").write_text(tex, encoding="utf-8", newline="\n")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{STEM}.tex"], cwd=OUT, capture_output=True,
                       text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        raise RuntimeError("pdflatex failed")
    subprocess.run(["pdftoppm", "-png", "-r", "400", "-singlefile", f"{STEM}.pdf", STEM], cwd=OUT, check=True)
    for ext in (".aux", ".log"):
        (OUT / f"{STEM}{ext}").unlink(missing_ok=True)
    lines = [f"isolated-dipole forces F/(I/c) [um^2], unpolarized, theta {THETA_DEG:g} deg toward the centre, "
             f"beam 1/e^2 radius {W_D:g} periods; lateral components drawn x{LATERAL_X:g}"]
    for lab, nn in (("centered", nb), (f"tilted beta={BETA_DEG:g} deg", nc), (f"displaced delta={DELTA_D:g} d", nd)):
        lines.append(f"{lab}: F_net ({nn['F'][0]:+.4f}, {nn['F'][2]:+.4f}), tau_y {nn['tau'][1]:+.4f} (um^2 * d)")
        for (px, _, pz), f in zip(nn["pos"], nn["forces"]):
            lines.append(f"   disk at x {px:+.2f} z {pz:+.2f} d: F ({f[0]:+.4f}, {f[2]:+.4f}), "
                         f"{np.degrees(np.arctan2(f[0], f[2])):+.1f} deg from z")
    (OUT / f"{STEM}_numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines[:1] + [l for l in lines if l.startswith(("centered", "tilted", "displaced"))]))
    print("wrote", (OUT / f"{STEM}.pdf").relative_to(REPO).as_posix())


if __name__ == "__main__":
    build()
