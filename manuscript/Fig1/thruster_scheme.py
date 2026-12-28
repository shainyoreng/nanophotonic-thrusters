"""Dipole model of one nanophotonic thruster and the TikZ scheme of Fig. 1a.

Two roles:

1. Library. `particle()` returns the thruster's four polarizability volumes [um^3], the wavelength and the
   cylinder size [um] from simulation/configs/optimized_disk_config.py; `dipoles()` / `_dipoles_for()` give the
   induced dipoles p = alpha_e E, m = alpha_m B of a thruster with axis n (per unit incident field);
   `disk_force()` the isolated-thruster force by photon momentum balance; `axis_at()` the axis of a thruster
   tilted toward the sail centre; `POLARIZATIONS` the two orthogonal incident polarizations whose average is
   the unpolarized beam. Imported by plot_fig1.py (panel b) and by the Fig. 2 script.

2. Generator of `thruster_scheme.tex`: the TikZ drawing of one tilted thruster with F_ext, F_rec and their
   sum, which plot_fig1.py lifts into panel a of Fig. 1 (it turns the recoil arrow and replaces the title by
   the panel letter), and whose preamble (colours, the \\SiDisk / \\TopDisk macros, arrow styles) is reused
   by Figs. 1 and 2.

The force on the isolated thruster in a plane wave, from its four polarizabilities,

    F = (I/c) [ sigma_ext z_hat - (8 pi/3) k^4 Re(p x m*) / |E0|^2 ]       (Gaussian units),

with p = alpha_ee E0, m = alpha_mm B0 (polarizability VOLUMES, B0 = E0). The recoil is drawn
F_REC_EXAGGERATION times its length and along the thruster axis; the outward part of the total force is
drawn SIDE_TILT_EXAGGERATION times its size.

Reads:   simulation/constants.py, simulation/configs/optimized_disk_config.py
Writes:  thruster_scheme.tex (next to this file), only when run as a script
Run:     python thruster_scheme.py
Tools:   none (the .tex is compiled as part of Fig. 1 by plot_fig1.py)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SIMULATION = REPO / "simulation"
sys.path.insert(0, str(SIMULATION))
from constants import EPS0, MU0                     # noqa: E402

# ==== what is drawn ==============================================================================
THETA_DEG = 30.0                      # inward tilt of every disk axis from the beam direction
BASE_CONFIG_PATH = SIMULATION / "configs" / "optimized_disk_config.py"
OUTPUT_TEX = HERE / "thruster_scheme.tex"
F_REC_EXAGGERATION = 2.0              # the recoil arrow, drawn this many times its length
SIDE_TILT_EXAGGERATION = 3.0          # the outward (radial) component of the total force

# ==== layout [cm] ================================================================================
ROW2_TOP = 3.75                       # top of the drawing's row in the coordinates of the scheme
RAD_L = 1.6                           # each field map (Fig. 1b) spans [-RAD_L, RAD_L] wavelengths
RAD_MASK = 0.30                       # field not shown within this radius (wavelengths)
RAD_PATTERN_R = 1.45                  # far-field pattern: radius of the largest lobe (wavelengths)
# the thruster drawing: in its own coordinates (title at (0, 10)), scaled by E_SCALE and placed at E_X
E_X, E_SCALE = 13.38, 0.78
FORCE_SCALE_E = 3.0                   # cm per um^2 of cross section (F / (I/c)), before E_SCALE


# ==== the particle and its force ==================================================================
def particle() -> dict:
    """Polarizability volumes [um^3], wavelength and disk size [um] from the config file."""
    spec = importlib.util.spec_from_file_location("_fig1_cfg", BASE_CONFIG_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    c = mod.config
    e_vol = 1.0 / (4 * np.pi * EPS0) * 1e18      # SI electric polarizability -> um^3
    m_vol = MU0 / (4 * np.pi) * 1e18             # SI magnetic polarizability -> um^3
    return {"aEp": complex(c.uniaxial_alpha_ee_perp_re, c.uniaxial_alpha_ee_perp_im) * e_vol,
            "aEa": complex(c.uniaxial_alpha_ee_parallel_re, c.uniaxial_alpha_ee_parallel_im) * e_vol,
            "aMp": complex(c.uniaxial_alpha_mm_perp_re, c.uniaxial_alpha_mm_perp_im) * m_vol,
            "aMa": complex(c.uniaxial_alpha_mm_parallel_re, c.uniaxial_alpha_mm_parallel_im) * m_vol,
            "lam": c.wavelength * 1e6, "D": 2 * mod.DISK_RADIUS * 1e6, "h": mod.DISK_HEIGHT * 1e6}


E_HAT = np.array([0.0, -1.0, 0.0])    # incident E: along y, out of the page of the xz drawing
B_HAT = np.array([1.0, 0.0, 0.0])     # incident cB = k x E: along +x, to the right
assert np.allclose(np.cross([0.0, 0.0, 1.0], E_HAT), B_HAT)


def dipoles(P: dict, n: np.ndarray):
    """p, m (per unit incident E, um^3) of a disk with axis n."""
    proj = np.outer(n, n)
    a_e = P["aEp"] * (np.eye(3) - proj) + P["aEa"] * proj
    a_m = P["aMp"] * (np.eye(3) - proj) + P["aMa"] * proj
    return a_e @ E_HAT, a_m @ B_HAT


def disk_force(P: dict, n: np.ndarray) -> dict:
    """Cross sections [um^2]: extinction, scattering, and the scattered light's momentum (a
    vector); F / (I/c) = s_ext z - s_mom."""
    k = 2 * np.pi / P["lam"]
    p, m = dipoles(P, n)
    s_ext = 4 * np.pi * k * np.imag(np.conj(E_HAT) @ p + np.conj(B_HAT) @ m)
    s_sca = 8 * np.pi / 3 * k ** 4 * (np.vdot(p, p).real + np.vdot(m, m).real)
    s_mom = 8 * np.pi / 3 * k ** 4 * np.real(np.cross(p, np.conj(m)))
    return {"s_ext": float(s_ext), "s_sca": float(s_sca), "s_mom": s_mom,
            "F": s_ext * np.array([0.0, 0.0, 1.0]) - s_mom, "p": p, "m": m}


def axis_at(phi: float, theta: float) -> np.ndarray:
    """Axis of the disk at azimuth phi, tilted by theta toward the sail centre."""
    r_hat = np.array([np.cos(phi), np.sin(phi), 0.0])
    return -np.sin(theta) * r_hat + np.cos(theta) * np.array([0.0, 0.0, 1.0])


# ==== the unpolarized beam: its two orthogonal polarizations ==================================
POLARIZATIONS = ((np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])),     # E along y, cB along x
                 (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])))      # E along x, cB along y
for _e, _b in POLARIZATIONS:
    assert np.allclose(np.cross([0.0, 0.0, 1.0], _e), _b)


def _dipoles_for(P: dict, n: np.ndarray, e_hat, b_hat):
    proj = np.outer(n, n)
    a_e = P["aEp"] * (np.eye(3) - proj) + P["aEa"] * proj
    a_m = P["aMp"] * (np.eye(3) - proj) + P["aMa"] * proj
    return a_e @ e_hat, a_m @ b_hat


# ==== the TikZ ===================================================================================
TEMPLATE = r"""% ============================================================================
%  One tilted nanophotonic thruster and the optical force on it (TikZ source of Fig. 1a).
%  GENERATED by thruster_scheme.py -- edit there.
%  Its preamble (colours, disk macros, arrow styles) is also the preamble of Figs. 1 and 2.
%  Forces are the isolated-thruster values (see the script).
% ============================================================================
\documentclass[tikz,border=2pt]{standalone}
\usepackage{amsmath}
\IfFileExists{newtxtext.sty}{\usepackage{newtxtext,newtxmath}}{\usepackage{mathptmx}}
\usepackage{bm}
\usepackage{graphicx}
\usetikzlibrary{arrows.meta,calc}

% ---------------------------------------------------------------- colours ---
\definecolor{siBody}{RGB}{78,96,134}
\definecolor{siLight}{RGB}{138,158,198}
\definecolor{siTop}{RGB}{176,191,224}
\definecolor{siEdge}{RGB}{40,50,74}
\definecolor{barG}{RGB}{120,122,128}
\definecolor{forceG}{RGB}{15,110,86}
\definecolor{forceL}{RGB}{96,170,146}
\definecolor{beamR}{RGB}{222,62,58}
\definecolor{beamO}{RGB}{248,176,120}
\definecolor{scatO}{RGB}{242,150,60}
\definecolor{axisB}{RGB}{24,95,165}
\definecolor{sailFace}{RGB}{226,227,231}
\definecolor{sailEdge}{RGB}{110,112,120}

% ------------------------------------------------------------- parameters ---
\def\thd{@@THD@@}  % inward tilt of the disk axes (deg)
\def\da{0.22}\def\db{0.075}\def\dh{0.20}   % unit disk: radius, ellipse minor axis, height
\def\ta{0.135}\def\tdh{0.11}               % top view: disk radius, height

% ----------------------------------------------------------------- styles ---
\tikzset{
  beamarr/.style={-{Stealth[length=1.5mm,width=1.1mm]}},
  farr/.style={-{Stealth[length=1.7mm,width=1.3mm]},draw=forceG,line width=0.9pt},
  comp/.style={-{Stealth[length=1.6mm,width=1.2mm]},draw=forceL,line width=0.8pt,dash pattern=on 2.2pt off 1.3pt},
  part/.style={-{Stealth[length=2mm,width=1.5mm]},draw=forceL,line width=1.1pt},
  netarr/.style={-{Stealth[length=3mm,width=2.2mm]},draw=forceG,line width=1.8pt},
  naxis/.style={-{Stealth[length=1.8mm,width=1.4mm]},draw=axisB,line width=0.9pt},
  guide/.style={dash pattern=on 2.5pt off 1.5pt,draw=black!45,line width=0.4pt},
  dotl/.style={black!45,line width=0.4pt,dash pattern=on 1pt off 1.5pt},
  dim/.style={{Stealth[length=1.3mm,width=1mm]}-{Stealth[length=1.3mm,width=1mm]},line width=0.4pt},
  ptl/.style={font=\bfseries\small,anchor=north west,inner sep=0pt},
  sub/.style={font=\footnotesize,anchor=north,inner sep=0pt},
  lab/.style={font=\footnotesize},
  note/.style={font=\footnotesize,text=black!65},
  ax/.style={-{Stealth[length=1.5mm,width=1.1mm]},line width=0.6pt},
  pol/.style={{Stealth[length=1.4mm,width=1.1mm]}-{Stealth[length=1.4mm,width=1.1mm]},line width=0.6pt},
}

% ----------------------------------------------------------------- macros ---
% Si nanodisk: [scale] base point, CCW rotation of the axis from vertical (deg)
\newcommand{\SiDisk}[3][1]{%
  \begin{scope}[shift={#2},rotate=#3,scale=#1]
    \fill[left color=siBody,right color=siLight]
      (-\da,0) -- (-\da,\dh) arc[start angle=180,end angle=360,x radius=\da,y radius=\db]
      -- (\da,0) arc[start angle=0,end angle=-180,x radius=\da,y radius=\db] -- cycle;
    \draw[siEdge,line width=0.35pt] (-\da,\dh) -- (-\da,0)
      arc[start angle=180,end angle=360,x radius=\da,y radius=\db] -- (\da,\dh);
    \fill[siTop,draw=siEdge,line width=0.35pt] (0,\dh) ellipse[x radius=\da,y radius=\db];
  \end{scope}}
% point at fraction #4 of the disk height along the axis: scale #1, base #2, rotation #3 -> (#5)
\newcommand{\DiskPoint}[5]{\path #2 ++({-#4*#1*\dh*sin(#3)},{#4*#1*\dh*cos(#3)}) coordinate (#5);}
% a disk seen from above, its axis tilted \thd toward the sail centre: #1, #2 its position,
% #3 the direction of r-hat (deg). The top face (radius \ta across, \ta cos(theta) along r-hat)
% sits \tdh sin(theta) toward the centre from the base; the body shows on the outer side.
\newcommand{\TopDisk}[3]{%
  \begin{scope}[shift={(#1,#2)},rotate=#3]
    \pgfmathsetmacro{\tac}{\ta*cos(\thd)}\pgfmathsetmacro{\ths}{\tdh*sin(\thd)}%
    \fill[left color=siLight,right color=siBody,draw=siEdge,line width=0.3pt]
      (0,\ta) arc[start angle=90,end angle=-90,x radius=\tac,y radius=\ta]
      -- (-\ths,-\ta) arc[start angle=-90,end angle=-270,x radius=\tac,y radius=\ta] -- cycle;
    \fill[siTop,draw=siEdge,line width=0.3pt] (-\ths,0) ellipse[x radius=\tac,y radius=\ta];
  \end{scope}}
% k up; E unpolarized: in the plane (double arrow) and out of the page (dot) alike, at #1
\newcommand{\FieldAxes}[1]{%
  \begin{scope}[shift={#1},line width=0.6pt]
    \draw[ax] (0,0) -- (0,0.5) node[above,lab]{$\bm k$};
    \draw[pol] (-0.36,0) -- (0.36,0);
    \draw[fill=white] (0,0) circle (0.09); \fill (0,0) circle (0.028);
    \node[lab,anchor=north] at (0,-0.12) {$\bm E$ (unpolarized)};
  \end{scope}}

% ============================================================================
\begin{document}
\begin{tikzpicture}

% ===================================================== one thruster =========
% drawn in its own coordinates (title at (0,10)) and scaled; text keeps its size
\begin{scope}[shift={(@@E_X@@,@@E_DY@@)},scale=@@E_SC@@]
\node[ptl] at (0,10.0) {Force on one thruster};
  % incident beam
  \foreach \x in {1.25,1.6,...,4.6}{\draw[beamarr,draw=beamR,line width=0.9pt] (\x,5.15) -- (\x,5.8);}
  \node[note,anchor=west] at (0.0,5.48) {beam};
  % the disk, leaning toward the sail centre
  \SiDisk[3.6]{(3.0,6.62)}{\thd}
  \DiskPoint{3.6}{(3.0,6.62)}{\thd}{0.5}{C}
  \coordinate (n) at ({-sin(\thd)},{cos(\thd)});
  \coordinate (s) at ({-sin(@@SCAT@@)},{cos(@@SCAT@@)});
  % the axis n-hat and theta, from the beam direction
  \draw[dotl] ($(C)-0.95*(n)$) -- ($(C)+1.9*(n)$);
  \draw[naxis] (C) -- ($(C)+1.3*(n)$) node[left=0pt,lab,text=axisB]{$\hat{\bm n}$};
  \draw[line width=0.4pt] ($(C)+(90:0.92)$) arc[start angle=90,end angle={90+\thd},radius=0.92];
  \node[lab] at ($(C)+({90+0.5*\thd}:1.15)$) {$\theta$};
  % the scattered light: its momentum direction
  \draw[scatO!70,line width=6pt,-{Triangle[length=3.2mm,width=5mm]}] ($(C)+1.85*(s)$) -- ($(C)+2.8*(s)$);
  \node[lab,text=scatO!90!black,anchor=east,align=right] at ($(C)+2.45*(s)+(-0.3,0.1)$) {scattered\\[-1pt]light};
  % the force: extinction push along k and the recoil, both from the centre; their sum
  \draw[comp] (C) -- ++(0,@@FEXT@@);
  \draw[part] (C) -- ++(@@FRECX@@,@@FRECZ@@) coordinate (Tr);
  \draw[netarr] (C) -- ++(@@FNETX@@,@@FNETZ@@) coordinate (Tf);
  \node[lab,text=forceL!70!black,anchor=south] at ($(C)+(0,@@FEXT@@)+(0,0.04)$) {$\bm F_{\rm ext}$};
  \node[lab,text=forceL!70!black,anchor=west] at ($(Tr)+(0.06,0)$) {$\bm F_{\rm rec}$};
  \node[lab,text=forceG,anchor=west] at ($(C)!0.6!(Tf)+(0.13,0)$) {$\bm F$};
\end{scope}

\end{tikzpicture}
\end{document}
"""


def numbers(P: dict) -> dict:
    th = np.radians(THETA_DEG)
    r = disk_force(P, axis_at(0.0, th))
    s_mom, F = r["s_mom"], r["F"]
    return {"s_ext": r["s_ext"], "s_sca": r["s_sca"],
            "scat_deg": float(np.degrees(np.arctan2(-s_mom[0], s_mom[2]))),
            "rec_over_ext": float(np.linalg.norm(s_mom) / r["s_ext"]),
            "F_out_deg": float(np.degrees(np.arctan2(F[0], F[2]))), "F": F, "s_mom": s_mom}


def main():
    P = particle()
    N = numbers(P)
    print(f"thruster at theta = {THETA_DEG:g} deg: sigma_ext = {N['s_ext']:.4f} um^2; "
          f"scattered light {N['scat_deg']:.2f} deg from z toward the centre; |F_rec|/|F_ext| = "
          f"{N['rec_over_ext']:.3f}; F tilted {N['F_out_deg']:.2f} deg outward")
    fe = FORCE_SCALE_E
    # The recoil, drawn along the disk axis (-n-hat) with its own length: schematically, the disk
    # is pushed back along its axis. (Its true direction, opposite the scattered light's momentum,
    # is a few degrees further out.)
    n_axis = axis_at(0.0, np.radians(THETA_DEG))
    rec = -n_axis * np.linalg.norm(N["s_mom"]) * fe * F_REC_EXAGGERATION
    subs = {
        "THD": f"{THETA_DEG:g}", "SCAT": f"{N['scat_deg']:.3f}",
        "FEXT": f"{fe * N['s_ext']:.4f}", "FRECX": f"{rec[0]:.4f}", "FRECZ": f"{rec[2]:.4f}",
        # the net force, its outward (radial) part drawn exaggerated
        "FNETX": f"{fe * N['F'][0] * SIDE_TILT_EXAGGERATION:.4f}", "FNETZ": f"{fe * N['F'][2]:.4f}",
        "E_X": f"{E_X:g}", "E_DY": f"{ROW2_TOP - E_SCALE * 10.0:.4f}", "E_SC": f"{E_SCALE:g}",
    }
    tex = TEMPLATE
    for key, val in subs.items():
        tex = tex.replace(f"@@{key}@@", val)
    assert "@@" not in tex, [ln for ln in tex.splitlines() if "@@" in ln]
    OUTPUT_TEX.write_text(tex, encoding="utf-8", newline="\n")
    print("Wrote", OUTPUT_TEX.name)


if __name__ == "__main__":
    main()
