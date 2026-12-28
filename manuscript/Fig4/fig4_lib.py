"""Library of Fig. 4 ("Tilt-induced response disparity"): the sail's parameters, the data loader and the
analysis of the Rayleigh anomalies shared by plot_fig4.py and by the scripts of Supplementary Notes 3-5.

It fixes the case of the paper -- R = 50 um sail, thrusters tilted THETA_DEG = 30 deg toward the centre,
beam radius w0 = 300 um, lambda0 = 1064 nm, unpolarized beam (mean of E along x and E along y) -- and
provides:

  cfg_at, _same_config        the simulation config of the scans, and the check that a cache was made
                              with it (every config field stored in the cache's `meta` is compared)
  load                        the four caches of panels a, b, c, e as one dict, restricted to the lattice
                              constants shown (d >= D_MIN_UM = 1.80 um: 361 of the caches' 401 values)
  stiffness                   d tau_y / d beta at beta = 0, central difference over beta = +-0.05 deg
  anomaly_d, anomaly_curves,  Rayleigh anomalies of the tilted lattice,
  label_spots, order_label,   (m lambda0/d - sin beta)^2 + (n lambda0/d)^2 = 1,
  _ra_groups_at_zero          and their labels
  line_strengths, line_factor strength of an anomaly line on a map (peak-to-peak range within
                              +-LINE_WINDOW_UM of the line after removing a linear trend in d) and the
                              ratio of the (m, 0) line at +beta to the (-m, 0) line at -beta: the
                              "about ten times" of the main text and Methods (Supplementary Note 3)
  set_style, new_fig,         figure style (serif, STIX mathtext, 7-8 pt), figure of a size in cm, colour
  _torque_scale               scale of the torque map
  compile_tex, pdf_size_cm    pdflatex on a generated standalone TikZ file; a PDF's page size

Reads   Data/*.npz (load) and ../../simulation (the config classes and the thruster's parameters)
Writes  nothing by itself
Run     not a script: `import fig4_lib as F` after putting this folder on sys.path
Needs   numpy, matplotlib; pdflatex for compile_tex
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]                  # the repository (output paths are printed relative to it)
sys.path.insert(0, str(PROJECT_ROOT / "simulation"))
from configs.optimized_disk_config import config as BASE, AREAL_DENSITY  # noqa: E402

DATA_DIR = HERE / "Data"

# ==== the sail of Fig. 4 (the caches' own parameters: do not change) ===============================
R_UM, W0_UM, THETA_DEG = 50.0, 300.0, 30.0      # sail radius, beam radius [um]; thrusters' inward tilt [deg]
SAILS_UM = (2.09, 2.12)               # panel e's two lattice constants: restoring, anti-restoring
D0_UM = 2.09                          # the lattice constant at which the caches' config is checked
BETA_A_DEG = 0.5                      # the sail tilts recorded in the push-change cache (its meta):
BETA_C_DEG = 0.5                      # ... panel e's maps are at BETA_C_DEG
D_MIN_UM = 1.8                        # lowest lattice constant shown (the caches start at 1.70 um)
PATCH = "l50r10"                      # panel c's region (PATCH_CACHE keys): "l50r10" centre x = -R/2
PATCH_CENTRE_R, PATCH_RADIUS_UM = -0.5, 10.0  # (left), "c50r10" x = +R/2 (right); y = 0, radius 10 um
PATCH_SIDE = "left" if PATCH_CENTRE_R < 0 else "right"
M_CENTRE = -2 if PATCH_CENTRE_R < 0 else 2    # the (m, 0) order carrying light from the sail centre
                                              # into the patch: toward -x for a left patch
C_LIMIT_FRACTION_OF_R = 1.04          # panel e: half-width of the maps over R
# Anomaly labels: at these tilts [deg] on their curves; (0, 2) where it is clearest in its range.
LABEL_AT_BETA_DEG = {(2, 0): 7.0, (-2, 0): -7.0, (1, 2): 6.0, (-1, 2): -6.0, (2, 1): 11.0,
                     (-2, 1): -11.0}
LABEL_02_RANGE_DEG = (2.0, 13.0)
MAX_ORDER = 6
CLIP_PERCENTILE = 98.0                # torque and push-change maps' colour scales
PATCH_QUANTITY = "E"                  # panel c: "E", |E.e / E_inc.e| along the incident polarization e;
                                      # "EM", the whole field's amplitude sqrt(u / u_inc), u the EM
                                      # energy density (all components of E and B)
PATCH_CLIP_PERCENTILE = 98.0          # panel c's colour scale: linear, centred on 1, out to this
                                      # percentile of |value - 1|
LINE_WINDOW_UM = 0.01                 # a line's strength: a map's range within +-this in d of it, after
                                      # removing the local linear trend. The (2,0) line is a sharp
                                      # resonance ~0.02 um wide just below the line; wider windows
                                      # measure the map's broad background instead
LINE_WINDOWS_CHECK_UM = (0.0075, 0.015, 0.02, 0.03)   # ... re-checked at these (Supplementary Note 3)
# panel c: the two compared windows -- the line carrying light from the sail centre into the patch
# (green), and its mirror image (purple)
LINE_BAND_COLOURS, LINE_BAND_ALPHA = ("#1A9641", "#7B3294"), 0.65
# colour-bar label and title of the patch map; the field ratio is taken along the incident polarization
# and averaged over the two polarizations of the unpolarized beam
PATCH_LABELS = {"EM": (r"$\langle\sqrt{u/u_{\mathrm{inc}}}\rangle_{\mathrm{patch}}$",
                       f"EM field on the patch ({PATCH_SIDE} half)"),
                "E": (r"$\langle|E/E^{\mathrm{inc}}|\rangle_{\mathrm{patch}}$",
                      f"Field on the patch ({PATCH_SIDE} half)")}
UNC_COLOUR = "#D55E00"                # panel a: the stiffness without coupling (scaled), against blue
RESTORING_SHADE = "#E6F2E6"           # panel a: the restoring half of its x axis
# ================================================================================================

TAG = f"R{R_UM:g}um_w{W0_UM:g}um_theta{THETA_DEG:g}"
COUPLED_CACHE = DATA_DIR / f"halftorque_unpolcorr_disk_{TAG}_a1.7-2.7_n401_b-15-15_n601.npz"
UNCOUPLED_CACHE = DATA_DIR / f"halftorque_unpolcorr_unc_disk_{TAG}_a1.7-2.7_n401_b-15-15_n601.npz"
PATCH_CACHE = DATA_DIR / f"fig4r50_patch_response_unpolcorr_{TAG}_a1.7-2.7_n401.npz"
SAILS_CACHE = DATA_DIR / f"fig4r50_sails_unpolcorr_{TAG}.npz"
Q_FLAT = np.array([0.0, 0.0, 0.0, 1.0])
CM = 1 / 2.54


# ---- configuration (exactly the scans' own, data_generation/run_tilt_scan.py) ---------------------

def cfg_at(d_um: float, coupled: bool = True):
    """The scans' config at lattice constant d_um: the sail of Fig. 4 with the full force model (the
    gradient of the rescattered field and the dipole torque included). The polarization is the scans'
    own business: each is solved for E along x and E along y, and the two are averaged."""
    r = R_UM * 1e-6
    return BASE.with_updates(
        particle_spacing=float(d_um) * 1e-6, sail_radius=r, beam_waist=W0_UM * 1e-6,
        mass=AREAL_DENSITY * np.pi * r**2,
        moment_of_inertia=np.diag([0.25, 0.25, 0.5]) * AREAL_DENSITY * np.pi * r**4,
        theta=float(np.radians(-THETA_DEG)), enable_particle_coupling=coupled,
        initial_position=[0.0, 0.0, 0.0], initial_velocity=[0.0, 0.0, 0.0],
        initial_orientation_quat=[0.0, 0.0, 0.0, 1.0], initial_angular_velocity=[0.0, 0.0, 0.0],
        include_scattered_field_gradient=True, include_dipole_torque=True)


def _same_config(cache: Path, coupled: bool) -> None:
    """The cache's recorded config must be cfg_at's (lattice constant aside)."""
    with np.load(cache, allow_pickle=False) as z:
        rec = json.loads(str(z["meta"]))["config"]
    mine = json.loads(json.dumps(cfg_at(D0_UM, coupled).to_json_dict()))
    skip = {"particle_spacing", "num_particles", "omega"}
    bad = [k for k in mine if k not in skip and k in rec and rec[k] != mine[k]]
    if bad:
        raise RuntimeError(f"{cache.name} was made with another config: {bad}")


# ---- data ----------------------------------------------------------------------------------------

def load() -> dict:
    for p in (COUPLED_CACHE, UNCOUPLED_CACHE, PATCH_CACHE, SAILS_CACHE):
        if not p.exists():
            raise FileNotFoundError(f"missing cache {p.name}: see README.md")
    _same_config(COUPLED_CACHE, True)
    _same_config(UNCOUPLED_CACHE, False)
    with np.load(COUPLED_CACHE) as c, np.load(UNCOUPLED_CACHE) as u, np.load(PATCH_CACHE) as p:
        d, b = c["spacings_um"], c["tilts_deg"]
        if not (np.allclose(d, u["spacings_um"]) and np.allclose(d, p["spacings_um"])
                and np.allclose(b, u["tilts_deg"]) and np.allclose(b, p["tilts_deg"])):
            raise ValueError("the caches are on different grids")
        keep = d >= D_MIN_UM - 1e-9
        out = {"d": d[keep], "b": b, "tau_c": c["tau_total"][keep, :, 1],
               "tau_u": u["tau_total"][keep, :, 1], "n_particles": c["n_particles"][keep],
               "patch": p[f"{PATCH}_abs{PATCH_QUANTITY}"][keep], "patch_EM": p[f"{PATCH}_absEM"][keep],
               "patch_E": p[f"{PATCH}_absE"][keep], "patch_B": p[f"{PATCH}_absB"][keep],
               "patch_n": p[f"{PATCH}_n"][keep], "half_E": p["half_absE"][keep],
               "patches": json.loads(str(p["patches"]))}
    spec = out["patches"][PATCH]
    if abs(spec[0] - PATCH_CENTRE_R) > 1e-12 or abs(spec[2] - PATCH_RADIUS_UM) > 1e-12:
        raise ValueError(f"PATCH_CENTRE_R / PATCH_RADIUS_UM do not describe {PATCH}: {spec}")
    with np.load(SAILS_CACHE) as s:
        meta = json.loads(str(s["meta"]))
        if abs(meta["beta_a"] - BETA_A_DEG) > 1e-9 or abs(meta["beta_c"] - BETA_C_DEG) > 1e-9:
            raise ValueError(f"{SAILS_CACHE.name} is at other tilts: {meta}")
        out["sails"] = {f: {k[len(f"d{f:.4f}_"):]: s[k] for k in s.files if k.startswith(f"d{f:.4f}_")}
                        for f in sorted(set(SAILS_UM) | {D0_UM})}
    for f, v in out["sails"].items():
        if not v:
            raise ValueError(f"{SAILS_CACHE.name} has no sail at d = {f}")
    return out


def stiffness(tau: np.ndarray, b: np.ndarray) -> np.ndarray:
    """d tau_y / d beta at beta = 0 [N m / rad]: central difference over the two tilts nearest 0."""
    j = int(np.argmin(np.abs(b)))
    return (tau[:, j + 1] - tau[:, j - 1]) / np.radians(b[j + 1] - b[j - 1])


# ---- style ----------------------------------------------------------------------------------------

def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "out",
        "ytick.direction": "out", "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black", "pdf.fonttype": 42, "axes.titlepad": 4,
    })


def new_fig(w_cm: float, h_cm: float):
    return plt.figure(figsize=(w_cm * CM, h_cm * CM))


# ---- Rayleigh anomalies of the tilted lattice ---------------------------------------------------------

def anomaly_d(mn, beta_deg) -> np.ndarray:
    """Spacing [um] at which order (m, n) grazes at tilt beta: (m g - s)^2 + (n g)^2 = 1, g = lambda/d."""
    m, n = mn
    s = np.clip(np.sin(np.radians(np.asarray(beta_deg, dtype=float))), -1 + 1e-12, 1 - 1e-12)
    q = m * m + n * n
    g = (m * s + np.sqrt(m * m * s * s + q * (1 - s * s))) / q
    return BASE.wavelength * 1e6 / g


def anomaly_curves(d, b):
    beta = np.linspace(b[0], b[-1], 4001)
    out = []
    for mn in [(m, n) for m in range(-MAX_ORDER, MAX_ORDER + 1) for n in range(0, MAX_ORDER + 1)
               if (m, n) != (0, 0)]:
        dc = anomaly_d(mn, beta)
        dc = np.where((dc >= d[0]) & (dc <= d[-1]), dc, np.nan)
        if np.isfinite(dc).any():
            out.append((mn, dc, beta))
    return out


def label_spots(curves, d, b) -> list:
    """[(order, d, beta)]: the orders of LABEL_AT_BETA_DEG at those tilts, and (0, 2) at the tilt
    in LABEL_02_RANGE_DEG where its curve lies farthest from every other curve (panel units)."""
    def clearest(mn, lo, hi):
        own = next(c for c in curves if c[0] == mn)
        others = np.concatenate([np.c_[bc, dc] for m_, dc, bc in curves if m_ != mn])
        others = others[np.isfinite(others[:, 1])]
        sx, sy = 1 / (b[-1] - b[0]), 1 / (d[-1] - d[0])
        best, gap = None, -1.0
        for bj, dj in zip(own[2], own[1]):
            if lo <= bj <= hi and np.isfinite(dj):
                g = np.min(np.hypot((others[:, 0] - bj) * sx, (others[:, 1] - dj) * sy))
                if g > gap:
                    best, gap = bj, g
        return best
    at = dict(LABEL_AT_BETA_DEG)
    if any(c[0] == (0, 2) for c in curves):
        at[(0, 2)] = clearest((0, 2), *LABEL_02_RANGE_DEG)
    spots = []
    for mn, dc, bc in curves:
        if mn in at:
            j = int(np.argmin(np.abs(bc - at[mn])))
            if np.isfinite(dc[j]):
                spots.append((mn, float(dc[j]), float(bc[j])))
    return spots


def line_strengths(v, d, b, window_um: float) -> dict:
    """How strongly each anomaly line marks the map v (n_d, n_beta): at every grid tilt, the
    peak-to-peak range over d within +-window_um of the line of v minus its linear fit there,
    where that window lies inside the d range and no other line comes within 2 window_um
    (crossings excluded). {order: per tilt}."""
    orders = [(m, n) for m in range(-MAX_ORDER, MAX_ORDER + 1) for n in range(0, MAX_ORDER + 1)
              if (m, n) != (0, 0)]
    lines = {mn: anomaly_d(mn, b) for mn in orders}
    out = {}
    for mn, dl in lines.items():
        amp = np.full(len(b), np.nan)
        for j, dj in enumerate(dl):
            if not (d[0] + window_um <= dj <= d[-1] - window_um):
                continue
            if any(abs(other[j] - dj) < 2 * window_um for k, other in lines.items() if k != mn):
                continue
            sel = np.abs(d - dj) <= window_um
            y = v[sel, j] - np.polyval(np.polyfit(d[sel], v[sel, j], 1), d[sel])
            amp[j] = float(y.max() - y.min())
        out[mn] = amp
    return out


def line_factor(v, d, b, m: int = 2, window_um: float = LINE_WINDOW_UM) -> dict:
    """The (m, 0) line's strength at tilt beta over the (-m, 0) line's at -beta -- the same line
    geometry mirrored, so the ratio is what the patch's side of the sail does to it. Needs a tilt
    grid symmetric about 0. Median and quartiles of the per-tilt ratio, the ratio of the median
    strengths, and the tilts used."""
    if not np.allclose(b, -b[::-1]):
        raise ValueError("line_factor needs a tilt grid symmetric about 0")
    amp = line_strengths(v, d, b, window_um)
    a_p, a_m = amp[(m, 0)], amp[(-m, 0)][::-1]
    ok = np.isfinite(a_p) & np.isfinite(a_m) & (a_m > 0)
    r = a_p[ok] / a_m[ok]
    return {"median": float(np.median(r)), "q25": float(np.percentile(r, 25)),
            "q75": float(np.percentile(r, 75)), "of_medians": float(np.median(a_p[ok]) / np.median(a_m[ok])),
            "amp_p": float(np.median(a_p[ok])), "amp_m": float(np.median(a_m[ok])), "n": int(ok.sum()),
            "ok": ok,                                          # tilts of the (m, 0) line used
            "window_um": window_um,
            "beta_range": (float(b[ok].min()), float(b[ok].max())) if ok.any() else (np.nan, np.nan)}


def order_label(mn) -> str:
    m, n = mn
    return f"({m}, ±{n})" if n else f"({m}, 0)"


def _torque_scale(v):
    vmax = float(np.percentile(np.abs(v), CLIP_PERCENTILE))
    exp = int(math.floor(math.log10(vmax)))
    extend = "both" if np.abs(v).max() > vmax else "neither"
    fmt = mticker.FuncFormatter(lambda x, _, e=exp: f"{x / 10**e:g}")
    return Normalize(-vmax, vmax), extend, exp, fmt


def _ra_groups_at_zero(d_lo: float, d_hi: float) -> list:
    """The spacings [um] in [d_lo, d_hi] at which Rayleigh anomalies graze at beta = 0, each with a
    label of the orders grazing there: [(d, "(+-2, 0), (0, +-2)"), ...]."""
    groups = {}
    for m in range(-MAX_ORDER, MAX_ORDER + 1):
        for n in range(0, MAX_ORDER + 1):
            if (m, n) == (0, 0):
                continue
            dz = float(anomaly_d((m, n), 0.0))
            if d_lo <= dz <= d_hi:
                groups.setdefault(round(dz, 6), set()).add((abs(m), n))
    out = []
    for dz, mns in sorted(groups.items()):
        lab = [f"(±{m}, 0)" if n == 0 else f"(0, ±{n})" if m == 0 else f"(±{m}, ±{n})"
               for m, n in sorted(mns, key=lambda mn: (-mn[0], mn[1]))]
        out.append((dz, ", ".join(lab)))
    return out


# ---- LaTeX ----------------------------------------------------------------------------------------

def compile_tex(out_dir: Path, stem: str = "fig4") -> bool:
    try:
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
                           cwd=out_dir, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"pdflatex could not run: {exc}")
        return False
    ok = r.returncode == 0 and (out_dir / f"{stem}.pdf").exists()
    if not ok:
        print("pdflatex failed; the end of its log:\n" + r.stdout[-2500:])
    else:                                                  # leave no LaTeX by-products beside the figure
        for ext in (".aux", ".log"):
            (out_dir / f"{stem}{ext}").unlink(missing_ok=True)
    return ok


def pdf_size_cm(path: Path) -> tuple:
    m = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)", path.read_bytes())
    x0, y0, x1, y1 = map(float, m.groups())
    return (x1 - x0) / 72 * 2.54, (y1 - y0) / 72 * 2.54
