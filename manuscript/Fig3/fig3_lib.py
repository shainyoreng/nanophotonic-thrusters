"""Library for Fig. 3: layout constants, reduction of the time-domain runs and drawing helpers.

Imported by plot_fig3.py (as F3); it is not a script and produces nothing on its own.

What it provides
  * the figure's canvas, drawn in "sketch units" u (1 u = 7.46 mm) on one axes that spans the whole
    183 mm wide figure, with the fonts, colours and line weights;
  * load_run(): one stored trajectory reduced to what panel d draws -- the time series of the lateral
    displacement and tilt, the verdict (stable / unstable), the time at which an unstable run is cut,
    and N_SNAPSHOTS snapshots with the normalized dipole strength of every thruster;
  * _stack() and its helpers (_snapshot, _snapshot_map, _view_matrix, _mirror_for, _view_axes,
    _Shifted): one column of sail snapshots of panel d;
  * _coupling_schematic(): the two rows of thrusters of panel a;
  * _focused_turbo(), _map_axes(): colour map and axes of the force maps of panel b;
  * _draw_hatch(), map_verdicts(): the hatching of the stability map of panel c and the verdict of
    the linear analysis at each sail;
  * _await_job(): waits for a job of the job server (used only when the cache of panel b is rebuilt).

The module-level names in capitals are parameters. plot_fig3.configure() sets the ones that belong to
the figure rather than to the drawing (the four sails, the window of the stability map, the rule that
ends an unstable run) and supplies the function run_path(name, coupled) that locates each trajectory;
the values written here are the same ones, so the module reads consistently on its own.

Internal names: the four sails 1-4 of the paper are keyed "A"-"D" (CASE_LABELS gives the number);
"nc" / "wc" stand for without / with coupling.

Reads:  nothing by itself; load_run() reads the HDF5 trajectory returned by run_path() through
        simulation/storage.py.
Writes: nothing.
Tools:  numpy, scipy, matplotlib; the modules config, storage and fields of simulation/.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Ellipse, Polygon, FancyArrowPatch
from matplotlib.transforms import Affine2D
from scipy.interpolate import griddata

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "simulation"))
from config import SimulationConfig  # noqa: E402
from storage import load_simulation  # noqa: E402

# ==== the four sails ============================================================================
# name -> (lattice constant d [um], inward thruster tilt theta [deg]); the simulation's config.theta
# is -theta (negative = the thruster axis leans toward the sail centre). One sail in each quadrant
# of the stability map: 1 neither description stable, 2 stable without coupling only, 3 stable with
# coupling only, 4 stable in both.
CASES = {"A": (2.12, 22.0), "B": (2.12, 30.0),
         "C": (2.09, 22.0), "D": (2.09, 30.0)}
CASE_LABELS = {"A": "1", "B": "2", "C": "3", "D": "4"}   # what each sail is called in the figure
# (stable without coupling, stable with coupling) expected from the linear stability analysis
EXPECTED = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}

# ==== when a run is called unstable, and where its stack of snapshots ends ======================
#   "distance"    -- first time |delta_xy| > T_END_DISTANCE_R * R, or the sail tipped past
#                    T_END_TILT_DEG
#   "spec"        -- first time |delta_xy| > R or a tilt angle > 45 deg
#   "beam_escape" -- |delta_xy| / w(z) > the config's escape threshold
# The stored runs continue past any of these (to the simulator's automatic stop at 10 w0 + R, or to
# the end of the 50 ms), so the criterion can be changed without a new simulation.
T_END_CRITERION = "distance"
T_END_DISTANCE_R = 3.0
T_END_TILT_DEG = 1e9                  # no tilt criterion
# An unstable run may be shown up to this long past its verdict, until it is also
# T_END_DISTANCE_R * R off axis across the page (0 = never).
SHOW_EXTRA_MAX_S = 0.0
N_SNAPSHOTS = 6                       # snapshots per stack (the first at the start, the last at the end)
# The snapshots of a STABLE run are taken near their nominal times, not exactly on them: each within
# +-SNAPSHOT_WINDOW_S of it, on a stored sample. A stable run oscillates for the whole 50 ms, and
# sampling it on an exactly uniform grid beats against that oscillation, so the stack would read as
# a slow harmonic that is not there. The label shows the nominal time. The samples were drawn at
# random within the window when the figure was made and are fixed here, so that the figure of the
# manuscript is reproduced exactly: {(sail letter, with coupling): index of the stored sample of
# each of the N_SNAPSHOTS snapshots} (sample i is at t = (i + 1) * 0.1 ms after launch).
SNAPSHOT_WINDOW_S = 600e-6
SNAPSHOT_SAMPLES = {
    ("B", False): (1, 103, 195, 299, 397, 499),
    ("C", True): (2, 103, 199, 301, 395, 495),
    ("D", False): (2, 96, 195, 305, 402, 499),
    ("D", True): (0, 94, 200, 299, 402, 499),
}
TILT_AMPLIFY = 1.0                    # > 1 would exaggerate the drawn tilt
DISPLACEMENT_AMPLIFY = 1.0            # > 1 would exaggerate the drawn lateral displacement

# ==== stability map (panel c) ===================================================================
MAP_D_RANGE = (2.085, 2.125)          # d axis (vertical) [um]
MAP_THETA_RANGE = (18.0, 34.0)        # theta axis (horizontal) [deg]
MAP_D_TICKS = (2.09, 2.10, 2.11, 2.12)
MAP_THETA_TICKS = (18, 22, 26, 30, 34)

# ==== force maps (panel b) ======================================================================
FORCE_CASE = "D"                      # the sail whose per-thruster forces are shown
FORCE_SPACING_UM, FORCE_THETA_DEG = CASES[FORCE_CASE]
FORCE_MAP_EXTENT_FRACTION = 1.08      # axis half-span of the maps, in sail radii
# One arrow (the direction of the in-plane force of that one thruster, fixed length) on every
# ARROW_STRIDE-th thruster along each lattice row and column; lengths in data units [um].
ARROW_STRIDE = 4
ARROW_LENGTH_UM = 6.0
ARROW_SHAFT_WIDTH_UM = 0.80
ARROWHEAD_LENGTH_UM = 2.6
ARROWHEAD_WIDTH_UM = 2.8
ARROW_COLOR = "black"
# The range of |F| without coupling (which barely varies) gets this fraction of the colour map, the
# colour bar numbers staying linear. None = the plain map.
FORCE_FOCUS_FRACTION = 0.20
FORCE_CMAP_START = 0.0                # the colours start this far up the colour map

# ==== job server (only to rebuild the cache of panel b) =========================================
JOB_POLL_INTERVAL_S = 15.0
JOB_POLL_TIMEOUT_S = 8 * 3600.0

# ---- colours ------------------------------------------------------------------------------------
ORANGE = "#E69F00"                    # without coupling
BLUE = "#0072B2"                      # with coupling
MAGENTA = "#D600D6"                   # beam axis
BEAM_LW_PT, BEAM_ALPHA = 0.5, 0.45    # thin and semi-transparent: a reference line under the snapshots
COOL, HOT = (60 / 255, 130 / 255, 210 / 255), (200 / 255, 40 / 255, 40 / 255)
DIPOLE_CMAP = LinearSegmentedColormap.from_list("cool_hot", [COOL, HOT])
SNAP_EDGE = (40 / 255, 50 / 255, 74 / 255)
CELL_FILL = (0.985, 0.985, 0.985)
BOUNDARY_COLOR = "black"
BOUNDARY_DASH = (0, (3.0, 2.0))
# The two sails whose verdict coupling changes get a heavier frame than the two where both runs agree.
CELL_LW, CELL_LW_FLIP = 0.4, 1.0

# ---- canvas -------------------------------------------------------------------------------------
FIG_W_MM = 183.0
MM_PER_U = 7.46                       # 1 u -> 7.46 mm
X0_U = -0.75                          # canvas extent in sketch units
X1_U = X0_U + FIG_W_MM / MM_PER_U
Y0_U, Y1_U = -0.12, 11.68
RIGHT_COL_X0_U = 13.0
FIG_H_MM = MM_PER_U * (Y1_U - Y0_U)
PT_U = 0.352778 / MM_PER_U            # one typographic point in sketch units
LW_SCALE = MM_PER_U / 10.0            # sketch line widths are given at 1 u = 1 cm

FS_LETTER, FS_HEAD, FS_LABEL, FS_TICK = 8, 6.5, 6, 5

# ---- the cells of panel d, in sketch units relative to a cell's lower-left corner ----------------
# The sail is drawn as an oblique ellipse of half-width SNAP_HW = R; its lateral displacement is
# drawn at that same scale (delta = R -> SNAP_HW).
SNAP_HW, SNAP_HH = 0.40, 0.11
# The camera of a cell: a side view at azimuth az (from +x toward +y), VIEW_EL_DEG above the sail
# plane so the disk keeps its oblique look. -90 is the xz plane seen from -y (x across the page),
# 0 the yz plane seen from +x (y across the page). A stack that would drift into its own time
# labels is drawn mirrored in its across-the-page axis (x -> -x or y -> -y, symmetries of the
# problem).
CASE_VIEW_AZ_DEG = {"A": -90.0, "B": -90.0, "C": -90.0, "D": -90.0}
VIEW_EL_DEG = 20.0
STACK_X = (1.70, 3.90)                # x of the (without, with coupling) stacks, the same in every cell
CELL_W, CELL_H, CELL_MARGIN = 5.6, 5.4, 0.06
LABEL_GAP = 0.10                      # clear space between a stack and its time labels
HEADER_Y = 5.00
# The stack fills the cell vertically: the first snapshot just above the lower edge, the last just
# under the "t (ms)" label below the header.
SNAP_BAND = (0.45, HEADER_Y - 0.95)   # y of the first and last snapshot within a cell
SNAP_Y0 = SNAP_BAND[0]
SNAP_DY = (SNAP_BAND[1] - SNAP_BAND[0]) / max(1, N_SNAPSHOTS - 1)
SNAP_Y_TOP = SNAP_Y0 + (N_SNAPSHOTS - 1) * SNAP_DY
BEAM_Y = (SNAP_Y0 - 0.30, SNAP_Y_TOP + 0.30)

# ---- the map box of panel c [u] -----------------------------------------------------------------
MAP_B_W, MAP_B_H = 5.60, 2.20

# ---- the schematic of panel a -------------------------------------------------------------------
SCHEMATIC_HW, SCHEMATIC_HH = 0.30, 0.095    # one thruster, drawn edge-on like the sails of panel d
SCHEMATIC_PITCH = 0.90                      # centre to centre
SCHEMATIC_ARC_RAD = 0.34                    # curvature of every coupling arc (positive bulges below)
SCHEMATIC_GROUP_X = (0.23, 0.77)            # the two groups' centres, as fractions of the box
# Relative incident field on each of the five thrusters: two of them sit in a brighter part of the
# beam. The same on both sides -- the illumination is the same, only the response differs.
SCHEMATIC_WEIGHTS = (0.30, 1.00, 0.28, 0.34, 1.00)
# How much of each thruster's response comes from its neighbours rather than from the beam.
SCHEMATIC_COUPLED_MIX = 0.55
SCHEMATIC_CMAP = plt.get_cmap("plasma")
SCHEMATIC_CMAP_RANGE = (0.12, 0.95)         # the part of it that is used
SCHEMATIC_ARROW_MIN, SCHEMATIC_ARROW_SPAN = 0.22, 0.42   # beam arrow length [u] at weight 0 and 1
SCHEMATIC_ARC_COLOR = "#333333"


def run_path(name: str, coupled: bool) -> Path:
    """Where the trajectory of sail `name` ("A"-"D") is stored. Supplied by plot_fig3.configure()."""
    raise RuntimeError("fig3_lib.run_path is set by plot_fig3.configure(); call it first")


def _setup_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["TeX Gyre Termes", "Liberation Serif", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_HEAD,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.linewidth": 0.45, "xtick.major.width": 0.45, "ytick.major.width": 0.45,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "text.color": "black", "axes.labelcolor": "black",
        "xtick.color": "black", "ytick.color": "black",
        "lines.scale_dashes": False,
    })


# ==== the linear verdicts at the four sails =======================================================
def map_verdicts(m: dict) -> dict:
    """(stable without coupling, stable with coupling) at each sail, from the boundaries."""
    out = {}
    for name, (d, th) in CASES.items():
        wc = float(np.interp(th, m["theta"], m["d_lo"])) < d < float(np.interp(th, m["theta"], m["d_hi"]))
        nc = th > float(np.interp(d, m["d"], m["theta_c"]))
        out[name] = (bool(nc), bool(wc))
    return out


# ==== job server ==================================================================================
def _await_job(conn, job_id: str, on_event=None) -> str:
    """Block until the job reaches a terminal status, and return it.

    Prefers the progress stream, and falls back to polling the job's own status when that stream
    breaks: a broken stream says nothing about the job, which is usually still running."""
    last = {}

    def _handle(ev):
        last.update(ev)
        if on_event is not None:
            on_event(ev)

    try:
        conn.stream_progress(job_id, _handle)
        if last.get("status"):
            return str(last["status"])
    except Exception as exc:  # noqa: BLE001 -- the stream, not the job
        print(f"    (progress stream for {job_id[:8]} dropped: {type(exc).__name__}; "
              f"re-attaching by polling)", flush=True)
    deadline = time.time() + JOB_POLL_TIMEOUT_S
    while time.time() < deadline:
        try:
            st = str(conn.get_job_status(job_id).get("status", "unknown"))
        except Exception:  # noqa: BLE001 -- a transient failure of the poll itself
            st = "unknown"
        if st in ("done", "failed", "cancelled"):
            return st
        time.sleep(JOB_POLL_INTERVAL_S)
    raise RuntimeError(f"job {job_id} still not finished after "
                       f"{JOB_POLL_TIMEOUT_S:.0f}s of polling")


# ==== the time-domain runs ========================================================================
def _tilt_y_deg(q):
    q = np.asarray(q, dtype=float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.degrees(np.arctan2(2 * (x * z + y * w), 1 - 2 * (x * x + y * y)))


def load_run(name: str, coupled: bool) -> dict:
    """Time series, the run's end time and verdict, and the snapshot data for panel d.

    Times are counted from the first stored sample of the run."""
    from fields import beam_waist_at
    data = load_simulation(run_path(name, coupled))
    cfg_dict = json.loads(data["config_json"])
    cfg_dict.pop("omega", None)
    cfg_dict.pop("num_particles", None)
    cfg = SimulationConfig().with_updates(**cfg_dict)
    t = np.asarray(data["t"], dtype=float) - float(data["t"][0])
    delta_um = data["r_com"][:, 0] * 1e6
    y_um = data["r_com"][:, 1] * 1e6
    beta = _tilt_y_deg(data["q"])
    # The verdict reads the transverse distance |delta_xy|, not x alone: a run can stay bounded in x
    # while its (y, tilt about x) motion runs away.
    r_xy_um = np.hypot(delta_um, y_um)
    q = np.asarray(data["q"], dtype=float)
    alpha = np.degrees(np.arctan2(2 * (q[:, 3] * q[:, 0] - q[:, 1] * q[:, 2]),
                                  1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2)))

    # The sail's total tilt from upright (the angle of its normal from z, either axis): with the
    # "distance" criterion, tipping past T_END_TILT_DEG also ends a run.
    tilt_total = np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2), -1.0, 1.0)))
    if T_END_CRITERION == "distance":
        lost = (r_xy_um > T_END_DISTANCE_R * cfg.sail_radius * 1e6) | (tilt_total > T_END_TILT_DEG)
    elif T_END_CRITERION == "spec":
        lost = (r_xy_um > cfg.sail_radius * 1e6) | (np.abs(beta) > 45.0) | (np.abs(alpha) > 45.0)
    else:
        w = np.array([beam_waist_at(z, cfg) for z in data["r_com"][:, 2]])
        lost = np.hypot(data["r_com"][:, 0], data["r_com"][:, 1]) / w > \
            cfg.escape_beam_threshold_waists
    stable = not lost.any()
    i_end = len(t) - 1 if stable else int(np.argmax(lost))
    t_run = t[i_end]
    # Which way an unstable run leaves: "y" if mostly along y (|y| > 2|x| at t_end), else "x".
    escape_axis = None if stable else (
        "y" if abs(y_um[i_end]) > 2 * abs(delta_um[i_end]) else "x")
    # Where the snapshots end (see SHOW_EXTRA_MAX_S): the verdict, or a little later for a run
    # that is still short of T_END_DISTANCE_R * R across the page there but gets that far soon.
    i_show = i_end
    if not stable:
        right = _view_matrix(CASE_VIEW_AZ_DEG[name])[0]
        across = np.abs(right[0] * delta_um + right[1] * y_um)
        idx = np.arange(len(t))
        later = np.flatnonzero((idx >= i_end) & (t <= t_run + SHOW_EXTRA_MAX_S)
                               & (across > T_END_DISTANCE_R * cfg.sail_radius * 1e6))
        if later.size:
            i_show = int(later[0])
    t_show = t[i_show]

    snaps = []
    # Stable runs: the fixed samples of SNAPSHOT_SAMPLES (each within SNAPSHOT_WINDOW_S of its nominal
    # time). An unstable run is a short, monotone runaway whose snapshots are the escape itself; they
    # are taken exactly on their nominal times.
    fixed = SNAPSHOT_SAMPLES.get((name, coupled)) if stable else None
    for k in range(N_SNAPSHOTS):
        t_nominal = k * t_show / (N_SNAPSHOTS - 1)
        if fixed is not None:
            i = fixed[k]
            if abs(t[i] - t_nominal) > SNAPSHOT_WINDOW_S + 1e-9:
                raise ValueError(f"snapshot sample {i} of sail {name} is not near {t_nominal:.4g} s")
        else:
            i = int(np.argmin(np.abs(t[:i_show + 1] - t_nominal)))
        # How the dipole magnitude is distributed over the thrusters: each |p_i| against the mean
        # over the sail in its own snapshot, so 1 is "an average thruster of this sail right now".
        # The colour then shows how the response is spread across the sail at that instant,
        # independent of how hard the sail as a whole is driven, and the scale does not shift
        # between sails of different N.
        # complex128 first: in single precision |p|^2 ~ 1e-48 would underflow to 0.
        mag = np.linalg.norm(np.asarray(data["p"][i], dtype=np.complex128), axis=1)
        # "t" is the nominal time (the printed label); "t_actual" is the time of the sample drawn.
        snaps.append({"t": t_nominal, "t_actual": t[i], "delta": delta_um[i], "y": y_um[i],
                      "q": q[i], "beta": beta[i], "dipole": mag / mag.mean()})
    return {"t": t, "delta": delta_um, "beta": beta, "stable": stable, "t_run": t_run,
            "t_show": t_show, "escape_axis": escape_axis, "snaps": snaps,
            "pos": data["pos_body"][:, :2] / cfg.sail_radius}


# ==== drawing helpers (canvas in sketch units) ====================================================
def _lw(sketch_pt: float) -> float:
    """A line width given at sketch scale, converted to the final figure."""
    return sketch_pt * LW_SCALE


def _hatch_lines(x0, y0, x1, y1, angle_sign, spacing_u):
    """Segments of +/-45 deg hatch lines covering the box [x0,x1]x[y0,y1]."""
    step = spacing_u * math.sqrt(2.0)
    segs = []
    if angle_sign > 0:                      # y = x + c
        for c in np.arange(y0 - x1, y1 - x0 + step, step):
            segs.append([(x0, x0 + c), (x1, x1 + c)])
    else:                                   # y = -x + c
        for c in np.arange(y0 + x0, y1 + x1 + step, step):
            segs.append([(x0, c - x0), (x1, c - x1)])
    return segs


def _draw_hatch(ax, clip_patch, box, angle_sign, color, z):
    lc = LineCollection(_hatch_lines(*box, angle_sign, 2.3 * PT_U), colors=color, linewidths=0.55,
                        zorder=z)
    ax.add_collection(lc)
    lc.set_clip_path(clip_patch)


class _Shifted:
    """Stand-in for the canvas axes whose DATA coordinates are offset by (x0, y0), so each of the
    four cells of panel d can be drawn in its own local coordinates. Only the methods the cell
    drawing actually uses are forwarded. `transData` is the shifted transform, which is both
    what the forwarded calls default to and what _snapshot composes its own scale/rotate/
    translate onto -- a patch built with no transform of its own would otherwise land at the
    unshifted position while the image on top of it landed correctly."""

    def __init__(self, ax, x0, y0):
        self._ax = ax
        self.transData = Affine2D().translate(x0, y0) + ax.transData

    def plot(self, *args, **kwargs):
        kwargs.setdefault("transform", self.transData)
        return self._ax.plot(*args, **kwargs)

    def text(self, *args, **kwargs):
        kwargs.setdefault("transform", self.transData)
        return self._ax.text(*args, **kwargs)

    def annotate(self, *args, **kwargs):
        kwargs.setdefault("xycoords", self.transData)
        kwargs.setdefault("textcoords", self.transData)
        return self._ax.annotate(*args, **kwargs)

    def imshow(self, *args, **kwargs):
        kwargs.setdefault("transform", self.transData)
        return self._ax.imshow(*args, **kwargs)

    def add_patch(self, patch):
        patch.set_transform(self.transData)
        return self._ax.add_patch(patch)


def _view_matrix(az_deg: float) -> np.ndarray:
    """(2, 3) projection of a lab vector onto the page: rows are the page's right and up
    directions, for a camera at azimuth az_deg (from +x toward +y) and VIEW_EL_DEG above the sail
    plane. -90 sees the xz plane from -y, 0 the yz plane from +x."""
    az, el = np.radians(az_deg), np.radians(VIEW_EL_DEG)
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    return np.stack([right, up])


def _snapshot_map(q, tilt_amp: float, P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """(2, 2) map from the sail's body-frame (x, y), in units of R, to the page, in sketch units:
    the projection P of the sail rotated by q (its tilt scaled by tilt_amp), after the lab
    mirror M (the identity, or the reflection that flips the stack)."""
    from scipy.spatial.transform import Rotation       # scalar-last, as the simulation's q
    rot = Rotation.from_quat(np.asarray(q, dtype=float))
    if tilt_amp != 1.0:
        rot = Rotation.from_rotvec(rot.as_rotvec() * tilt_amp)
    return SNAP_HW * (P @ M @ rot.as_matrix()[:, :2])


def _snapshot(ax, A, cx, cy, pos_norm, vals, norm, z):
    """One sail snapshot: the sail's disk (the body-frame unit circle) mapped to the page by the
    2x2 projection A and centred at (cx, cy), filled with an interpolated dipole-magnitude
    image drawn through the same map."""
    ts = np.linspace(0, 2 * np.pi, 181)
    rim = (A @ np.stack([np.cos(ts), np.sin(ts)])).T + np.array([cx, cy])
    edge = Polygon(rim, closed=True, fc="none", ec=SNAP_EDGE, lw=0.3, zorder=z + 1)
    ax.add_patch(edge)
    gx, gy = np.meshgrid(np.linspace(-1, 1, 81), np.linspace(-1, 1, 81))
    img = griddata(pos_norm, vals, (gx, gy), method="linear")
    near = griddata(pos_norm, vals, (gx, gy), method="nearest")
    img = np.where(np.isnan(img), near, img)
    tr = Affine2D(np.array([[A[0, 0], A[0, 1], cx], [A[1, 0], A[1, 1], cy], [0.0, 0.0, 1.0]]))
    im = ax.imshow(img, extent=(-1, 1, -1, 1), origin="lower", cmap=DIPOLE_CMAP, norm=norm,
                   interpolation="bilinear", transform=tr + ax.transData, zorder=z)
    im.set_clip_path(Polygon(rim, closed=True, transform=ax.transData))
    return edge


def _fmt_t(v: float) -> str:
    if v == 0:
        return "0"
    s = f"{float(f'{v:.2g}'):g}"
    return s


def _label_w(s: str) -> float:
    """Rough width of a time label in sketch units (digits ~0.5 em, '.' ~0.25 em)."""
    return sum(0.5 if ch.isdigit() else 0.25 for ch in s) * FS_TICK * PT_U


def _stack(ax, run, x_stack, x_text, side, r_um, norm, header, x_mid, az_deg):
    """One column of snapshots of one run, its header, the beam axis and the time labels."""
    texts = [ax.text(x_stack, HEADER_Y, header, ha="center", va="center", fontsize=FS_HEAD,
                     fontweight="bold", zorder=7)]
    ax.plot([x_stack, x_stack], list(BEAM_Y), color=MAGENTA, lw=_lw(BEAM_LW_PT), zorder=2,
            alpha=BEAM_ALPHA, solid_capstyle="butt")
    d_max = T_END_DISTANCE_R * r_um
    ha = "left" if side == "right" else "right"
    P = _view_matrix(az_deg)
    M = _mirror_for(run, P, x_stack, x_text)

    # Work out every snapshot's drawn position first, because where the time labels can go
    # depends on it: an oscillating run swings both ways.
    placed = []
    for k, snap in enumerate(run["snaps"]):
        y = SNAP_Y0 + SNAP_DY * k
        # The lateral displacement (x and y), at the sail's own drawing scale (R -> SNAP_HW),
        # projected by the camera. Only its across-the-page part is drawn: the depth part would
        # shift the sail up or down, but the vertical of a stack is time. Capped at d_max across
        # the page.
        d = M @ np.array([snap["delta"], snap["y"], 0.0])
        across = float(np.clip(P[0] @ d, -d_max, d_max))
        cx = x_stack + DISPLACEMENT_AMPLIFY * SNAP_HW * across / r_um
        A = _snapshot_map(snap["q"], TILT_AMPLIFY, P, M)
        half = float(np.hypot(A[0, 0], A[0, 1]))       # horizontal half-extent of the disk
        # Keep the sail inside its own cell whatever T_END_DISTANCE_R and STACK_X are set to; if
        # the clamp ever engages it says so, rather than silently drawing a displacement that is
        # no longer to scale.
        lo, hi = CELL_MARGIN + half, CELL_W - CELL_MARGIN - half
        if not lo - 1e-9 <= cx <= hi + 1e-9:
            print(f"  note: a snapshot reached x = {cx:.2f} u, outside its cell "
                  f"[{lo:.2f}, {hi:.2f}] -- clamped; lower T_END_DISTANCE_R or move STACK_X")
            cx = min(max(cx, lo), hi)
        placed.append((y, cx, A, half, snap))

    # Put the label column clear of the whole stack, not of its nominal centre -- but never past
    # the midline between the two stacks, where it would run into the other column's labels. A
    # row whose sail reaches past the column then takes its label on the sail's outer side.
    w_lab = max(_label_w(_fmt_t(s["t"] * 1e3)) for s in run["snaps"])
    if side == "right":
        x_text = max(x_text, max(cx + half for _, cx, _, half, _ in placed) + LABEL_GAP)
        x_text = min(x_text, x_mid - w_lab - 0.04)
    else:
        x_text = min(x_text, min(cx - half for _, cx, _, half, _ in placed) - LABEL_GAP)
        x_text = max(x_text, x_mid + w_lab + 0.04)

    # Each snapshot is labelled with its own (nominal) time. The "t (ms)" heading is drawn once per
    # cell by the caller, centred between the two columns.
    for k, (y, cx, A, half, snap) in enumerate(placed):
        _snapshot(ax, A, cx, y, run["pos"], snap["dipole"], norm, z=3 + 0.01 * k)
        xt, hk = x_text, ha
        if side == "right" and cx + half + LABEL_GAP > x_text:
            xt, hk = cx - half - LABEL_GAP, "right"
        elif side == "left" and cx - half - LABEL_GAP < x_text:
            xt, hk = cx + half + LABEL_GAP, "left"
        # The label stays on its row's nominal height, so the six times read as one column.
        texts.append(ax.text(xt, SNAP_Y0 + SNAP_DY * k, _fmt_t(snap["t"] * 1e3), fontsize=FS_TICK,
                             va="center", ha=hk, zorder=7))
    return texts


def _mirror_for(run, P, x_stack, x_text) -> np.ndarray:
    """The lab mirror (3x3) that makes the stack drift AWAY from its time labels: the identity,
    or the reflection of the across-the-page axis (x or y). It reads the extreme excursion of the
    run's snapshots across the page."""
    h = np.array([P[0, 0], P[0, 1], 0.0])               # the across-the-page lab axis
    across = np.array([float(h @ np.array([s["delta"], s["y"], 0.0])) for s in run["snaps"]])
    ext = across[int(np.argmax(np.abs(across)))]
    away = -1.0 if x_text > x_stack else 1.0
    if away * (1.0 if ext >= 0 else -1.0) > 0:
        return np.eye(3)
    return np.eye(3) - 2.0 * np.outer(h, h)


def _view_axes(ax, x0, y0, length, az_deg):
    """A cell's two in-plane axes (x or y across the page, z up), drawn in its corner."""
    P = _view_matrix(az_deg)
    across = "x" if abs(P[0, 0]) > abs(P[0, 1]) else "y"
    for vec, name in ((np.array([P[0, 0], P[0, 1], 0.0]), across), (np.array([0, 0, 1.0]), "z")):
        dx, dy = length * (P @ vec)
        ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.5, color="black", mutation_scale=5,
                                    shrinkA=0, shrinkB=0), zorder=8)
        ax.text(x0 + dx + (0.1 if dx > 0.01 else 0.0), y0 + dy + (0.1 if dy > 0.01 else 0.0),
                rf"${name}$", fontsize=FS_TICK, ha="left" if dx > 0.01 else "center",
                va="bottom" if dy > 0.01 else "center", zorder=8)


def _focused_turbo(vmin, vmax, lo, hi):
    """The blue-to-red map of panel d resampled so that the value range [lo, hi] (|F| without
    coupling, which barely varies) gets FORCE_FOCUS_FRACTION of the colours; the rest is split
    below/above in proportion to their width. Used with a plain linear Normalize, so the colour
    bar numbers stay evenly spaced -- only the colours change faster over the focused range.
    FORCE_FOCUS_FRACTION = None gives the plain map."""
    turbo = DIPOLE_CMAP          # the same blue-to-red map as panel d

    def base(y):
        return turbo(FORCE_CMAP_START + (1.0 - FORCE_CMAP_START) * np.asarray(y))

    if FORCE_FOCUS_FRACTION is None or hi <= lo:
        return ListedColormap(base(np.linspace(0.0, 1.0, 1024)), name="force_trimmed")
    below, above = lo - vmin, vmax - hi
    rest = 1.0 - FORCE_FOCUS_FRACTION
    a = rest * below / (below + above) if below + above > 0 else rest / 2
    xs = np.array([vmin, lo, hi, vmax])
    ys = np.array([0.0, a, a + FORCE_FOCUS_FRACTION, 1.0])
    keep = np.concatenate([[True], np.diff(xs) > 0])
    u = np.linspace(0.0, 1.0, 1024)
    return ListedColormap(base(np.interp(vmin + u * (vmax - vmin), xs[keep], ys[keep])),
                          name="force_focused")


def _coupling_schematic(ax, x0, y0, w, h):
    """The two little diagrams of panel a, drawn in sketch units in the box (x0, y0, w, h).

    Each is one line of thrusters (drawn edge-on, the same way panel d draws the whole sail),
    each lit by the beam -- magenta arrows down, in the colour of the beam axis of panel d. The
    only difference between them is what happens BETWEEN the thrusters: nothing on the left, and
    on the right one arc for EVERY pair, not just neighbouring ones, since the coupling is
    all-to-all.

    All ten arcs go below the line, leaving the space above it to the beam, and all share one
    `rad`: an arc3 connection bulges in proportion to its own chord, so a constant rad makes the
    far pairs swing wider than the near ones and the whole set nests instead of overlapping.
    """
    n = 5
    wt = np.asarray(SCHEMATIC_WEIGHTS, dtype=float)
    # Coupled, a thruster also sees what every other one scatters, weighted by 1/separation. That
    # makes the two thrusters BETWEEN the bright pair come out brighter than the one at the end,
    # which has a single bright neighbour and the other one four places away.
    sep = np.abs(np.subtract.outer(np.arange(n), np.arange(n))).astype(float)
    np.fill_diagonal(sep, np.inf)
    incoming = (wt / sep).sum(axis=1)
    incoming *= wt.mean() / incoming.mean()          # same overall level, different shape
    coupled_wt = (1.0 - SCHEMATIC_COUPLED_MIX) * wt + SCHEMATIC_COUPLED_MIX * incoming
    # One colour scale across both sides, so "more even" is a real comparison and not an
    # artefact of each side being stretched over its own range.
    lo = min(wt.min(), coupled_wt.min())
    hi = max(wt.max(), coupled_wt.max())
    c0, c1 = SCHEMATIC_CMAP_RANGE

    def _disk_color(v):
        return SCHEMATIC_CMAP(c0 + (c1 - c0) * float((v - lo) / (hi - lo)))

    # A rule down the middle, so the two halves read as two separate diagrams rather than one
    # row of ten thrusters.
    ax.plot([x0 + 0.5 * w, x0 + 0.5 * w], [y0 + 0.02 * h, y0 + 0.96 * h],
            color=BOUNDARY_COLOR, ls=BOUNDARY_DASH, lw=CELL_LW, zorder=7)
    for frac, coupled in zip(SCHEMATIC_GROUP_X, (False, True)):
        cx = x0 + frac * w
        cy = y0 + 0.56 * h
        xs = cx + (np.arange(n) - 0.5 * (n - 1)) * SCHEMATIC_PITCH
        ax.text(cx, y0 + h, "With coupling" if coupled else "Without coupling",
                ha="center", va="top", fontsize=FS_LABEL, fontweight="bold", zorder=9)
        # The beam is the same on both sides; a brighter thruster just gets a longer, heavier arrow.
        for x, wi in zip(xs, wt):
            # Absolute lengths, not fractions of h.
            top = cy + SCHEMATIC_ARROW_MIN + SCHEMATIC_ARROW_SPAN * wi
            ax.annotate("", xy=(x, cy + 0.07 * h), xytext=(x, top),
                        arrowprops=dict(arrowstyle="-|>", lw=0.35 + 0.45 * wi, color=MAGENTA,
                                        mutation_scale=3 + 2.5 * wi, shrinkA=0, shrinkB=0),
                        alpha=0.9, zorder=8)
        if coupled:
            # Every pair, nearest first so the wide arcs are drawn over the tight ones.
            for sep in range(1, n):
                for i in range(n - sep):
                    ax.add_patch(FancyArrowPatch(
                        (xs[i], cy), (xs[i + sep], cy), arrowstyle="<|-|>", mutation_scale=2.8,
                        lw=0.4, color=SCHEMATIC_ARC_COLOR, alpha=0.8,
                        shrinkA=1.0, shrinkB=1.0,
                        connectionstyle=f"arc3,rad={SCHEMATIC_ARC_RAD}", zorder=8.5))
        # Colour each thruster by its induced dipole. Uncoupled that just follows the beam it sits
        # in; coupled it follows the settled field of the whole line. (Indicative only: these
        # are chosen numbers, not a solve.)
        shown = wt if not coupled else coupled_wt
        for x, v in zip(xs, shown):   # the disks last, so they sit on top of the arcs' ends
            ax.add_patch(Ellipse((x, cy), 2 * SCHEMATIC_HW, 2 * SCHEMATIC_HH, angle=0.0,
                                 fc=_disk_color(v), ec="black", lw=0.4, zorder=9))


def _map_axes(ax, half, step):
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal", adjustable="box")
    # Ticks derived from the limits, so they stay inside the frame whatever the sail radius is.
    n = int(np.floor(half / step))
    ticks = np.arange(-n, n + 1) * step
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
