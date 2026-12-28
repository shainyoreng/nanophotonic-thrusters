"""Figure 3 of the paper: emergent collective stability from inter-thruster coupling.

One matplotlib figure, 183 mm wide, for the sail of radius R = 50 um carrying the thrusters of Table 1
in an unpolarized collimated Gaussian beam (w0 = 300 um, 628 W, lambda0 = 1064 nm):

  a  schematic of what "without / with coupling" means (drawn, no data)
  b  in-plane force on every thruster of sail 4 at the equilibrium (sail centred and level),
     without and with coupling
  c  stability map in the plane (thruster tilt theta, lattice constant d): boundaries of the linear
     stability analysis without and with coupling, and the four sails
  d  simulated motion of the four sails, each without and with coupling: six snapshots per run,
     coloured by the normalized induced electric-dipole strength of every thruster

The four sails (keyed "A"-"D" in the code, numbered 1-4 in the figure):

    1  d = 2.12 um, theta = 22 deg   unstable in both descriptions
    2  d = 2.12 um, theta = 30 deg   stable without coupling only
    3  d = 2.09 um, theta = 22 deg   stable with coupling only
    4  d = 2.09 um, theta = 30 deg   stable in both

Reads (all in Data/):
    sail<k>_d..._theta.._{uncoupled,coupled}.h5   the eight time-domain runs (panel d)
    stability_boundaries.npz                      the bisected stability boundaries (panel c)
    inplane_force_sail4.npz                       the per-thruster forces of sail 4 (panel b)
    run_configs_sails2_3.json                     the runs' configuration (sail radius for the drawing)
Writes: Results/fig3.pdf (vector, rasters at 600 dpi) and Results/fig3.png (300 dpi).
Run:    python plot_fig3.py        (no arguments; about 20 s)
Tools:  numpy, scipy, matplotlib, h5py; fig3_lib.py (next to this file) and simulation/.

Everything is drawn from the files in Data/; no job server is needed. Only if
Data/inplane_force_sail4.npz is deleted does panel_b_forces() recompute it, with two
"disk_response_point" jobs on a job server (see data_generation/ and the README).

The snapshots of every stack are stored states at equal intervals (the four stable runs: 10, 20, 30,
40 and 50 ms after launch, above the first stored state), so the output is the same on every run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "simulation"))
sys.path.insert(0, str(HERE))
import fig3_lib as F3  # noqa: E402
from config import SimulationConfig  # noqa: E402

DATA = HERE / "Data"
RUN_FILES = {"A": DATA / "sail1_d2p12_theta22",
             "B": DATA / "sail2_d2p12_theta30",
             "C": DATA / "sail3_d2p09_theta22",
             "D": DATA / "sail4_d2p09_theta30"}       # + "_uncoupled.h5" / "_coupled.h5"
BASE_RUN_CONFIG = (DATA / "run_configs_sails2_3.json", "sail3_d2p09_theta22_coupled")
BOUNDARIES = DATA / "stability_boundaries.npz"
PANEL_B_CACHE = DATA / "inplane_force_sail4.npz"
OUTPUT_DIR = HERE / "Results"
OUTPUT_STEM = "fig3"
# True: every stack of (d) seen in the xz plane (the kick's), even the runs that leave along y
VIEW_ALL_XZ = False
LETTER_X = -0.55                 # the left edge shared by the letters a, b, c [u]
MAP_CENTRE_THETA = 26.0          # this theta of the map (c) sits on the left column's centre line [deg]


def _run_cfg_dict(name=None) -> dict:
    path, key = BASE_RUN_CONFIG
    d = dict(json.loads(path.read_text())[key if name is None else name])
    d.pop("omega", None)
    d.pop("num_particles", None)
    return d


def base_config() -> SimulationConfig:
    """The runs' own configuration (unpolarized beam, R = 50 um, w0 = 300 um)."""
    return SimulationConfig().with_updates(**_run_cfg_dict())


def stability_map() -> dict:
    b = dict(np.load(BOUNDARIES))
    return {"theta": b["theta_rows"], "d_lo": b["d_lo"], "d_hi": b["d_hi"], "d": b["d_cols"],
            "theta_c": b["theta_c"], "d_c": b["d_lo"],
            "d_range": tuple(float(v) for v in F3.MAP_D_RANGE)}


def run_path(name: str, coupled: bool) -> Path:
    return Path(f"{RUN_FILES[name]}_{'coupled' if coupled else 'uncoupled'}.h5")


def panel_b_forces() -> dict:
    """Sail 4, centred and level: the force on every thruster (mean of the two polarizations of the
    unpolarized beam), without (F_nc) and with (F_wc) coupling, and the thruster positions."""
    if PANEL_B_CACHE.exists():
        return dict(np.load(PANEL_B_CACHE))
    try:
        import server_config
    except ImportError as exc:
        raise SystemExit(
            f"{PANEL_B_CACHE.relative_to(REPO).as_posix()} is missing. It is part of the repository "
            "(Git LFS: `git lfs pull`). Recomputing it needs a running job server: copy "
            "simulation/server_config.example.py to simulation/server_config.py, fill in your "
            "server, and run again (see the README of this folder).") from exc
    from connection import ServerConnection
    from concurrent.futures import ThreadPoolExecutor
    from diagnostics_runner import from_jsonable
    srv = server_config.CPU_SERVER
    conn = ServerConnection(srv.host, srv.user, port=srv.local_port, remote_port=srv.remote_port,
                            key_path=srv.ssh_key)
    if not conn.connect(timeout=30):
        raise RuntimeError(f"cannot reach {srv.host}; panel b is computed there")
    d_um, th = F3.CASES["D"]
    cfg = base_config().with_updates(
        particle_spacing=d_um * 1e-6, theta=float(np.radians(-th)),
        initial_position=[0.0, 0.0, 0.0], initial_orientation_quat=[0.0, 0.0, 0.0, 1.0])
    env = {k: "64" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}

    def one(coupled):
        job = conn.submit_diagnostic("disk_response_point",
                                     cfg.with_updates(enable_particle_coupling=coupled).to_json_dict(),
                                     params={"x_offset_um": 0.0, "with_stiffness": False}, env=env)
        status = F3._await_job(conn, job)
        if status != "done":
            raise RuntimeError(f"panel b job {job} ended {status!r}")
        r = from_jsonable(conn.get_diagnostic_result(job))
        conn.delete_job(job, force=True)
        return r

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            res = dict(zip(("nc", "wc"), pool.map(one, (False, True))))
    finally:
        conn.close()
    out = {f"F_{t}": np.asarray(r["F_particle"], dtype=float) for t, r in res.items()}
    out["pos_um"] = np.asarray(res["wc"]["pos_body"], dtype=float)[:, :2] * 1e6
    np.savez(PANEL_B_CACHE, **out)
    return out


def configure():
    """Set the figure's parameters in the library and plug in this script's inputs."""
    F3.CASES = {"A": (2.12, 22.0), "B": (2.12, 30.0), "C": (2.09, 22.0), "D": (2.09, 30.0)}
    F3.FORCE_CASE = "D"
    F3.FORCE_SPACING_UM, F3.FORCE_THETA_DEG = F3.CASES["D"]
    F3.CASE_VIEW_AZ_DEG = {n: -90.0 for n in F3.CASES}     # every kick is along x
    F3.MAP_D_RANGE = (2.085, 2.125)
    F3.MAP_THETA_RANGE = (18.0, 34.0)
    F3.MAP_D_TICKS = (2.09, 2.10, 2.11, 2.12)
    F3.MAP_THETA_TICKS = (18, 22, 26, 30, 34)
    F3.base_config = base_config
    F3.stability_map = stability_map
    F3.run_path = run_path
    F3.panel_b_forces = panel_b_forces
    F3.T_END_CRITERION = "distance"
    F3.T_END_DISTANCE_R = END_DISTANCE_R
    F3.T_END_TILT_DEG = 1e9                                  # no tilt criterion
    F3.SHOW_EXTRA_MAX_S = 0.0
    # displacements drawn to scale (no exaggeration): a 3R escape is then 3 * SNAP_HW = 1.2 u from its
    # stack and fits inside the cell
    F3.DISPLACEMENT_AMPLIFY = 1.0
    _orig_load_run, _orig_stack = F3.load_run, F3._stack
    F3.load_run = lambda name, coupled: _load_run(_orig_load_run, name, coupled)
    F3._stack = lambda ax, run, x_stack, x_text, *a: _stack_with_trace(_orig_stack, ax, run, x_stack, x_text, *a)


# ---- panel a: the schematic ------------------------------------------------------------------------
# F3._coupling_schematic with the coupled evening-out 30 % weaker, plain arcs, a vertical colour bar
# in place of the divider and a legend below, at a pitch that fills the left column. Boxes in sketch
# units on the shared canvas.
GEN_SCHEM_BOX = (-0.45, 0.5 * (9.00 + 10.44) - 0.56 * 2.05, 10.7, 2.05)   # x0, y0, w, h [u]: the disk rows (F3 draws them at y0 + 0.56 h) level with the colour bar's centre
GEN_SCHEM_DIVIDER_Y0 = 9.22                           # the divider stops here, above the key [u]
GEN_SCHEM_VCBAR = (0.17, 9.00, 10.44)               # width, bottom, top of the vertical colour bar [u]
GEN_SCHEM_TITLE_Y = 10.70                            # top of the headings and of the colour bar label [u]
GEN_SCHEM_LEGEND_Y = 8.56                            # centre height of the one-row legend [u]


def generated_schematic(fig, ax, split_u=None, centres_u=None):
    """split_u: x [u] of the gap between b's two panels, where the vertical colour bar stands;
    centres_u: x [u] of the two groups (b's two panel centres). The legend sits in one row below."""
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable
    bx0, by0, bw, bh = GEN_SCHEM_BOX
    split_u = bx0 + 0.5 * bw if split_u is None else split_u
    F3.SCHEMATIC_PITCH, F3.SCHEMATIC_HW, F3.SCHEMATIC_HH = 0.68, 0.26, 0.082
    F3.SCHEMATIC_ARROW_MIN, F3.SCHEMATIC_ARROW_SPAN = 0.20, 0.40
    F3.SCHEMATIC_COUPLED_MIX = 0.55 * 0.7
    if centres_u is not None:
        F3.SCHEMATIC_GROUP_X = tuple((c - bx0) / bw for c in centres_u)
    n_before, n_lines, n_texts = len(ax.patches), len(ax.lines), len(ax.texts)
    F3._coupling_schematic(ax, *GEN_SCHEM_BOX)
    for p in ax.patches[n_before:]:                    # the coupling arcs: plain curves
        if isinstance(p, FancyArrowPatch):
            p.set_arrowstyle("-")
    for t in ax.texts[n_texts:]:
        if t.get_text() == "Without coupling":
            t.set_text("No coupling")
        if t.get_text() in ("No coupling", "With coupling"):
            t.set_y(GEN_SCHEM_TITLE_Y)                 # headings stay high; only the disks moved down
    for ln in ax.lines[n_lines:]:                      # the divider: at b's split, above the key
        xd = np.asarray(ln.get_xdata(), dtype=float)
        if xd.size == 2 and np.allclose(xd, bx0 + 0.5 * bw):
            ln.set_xdata([split_u, split_u])
            ln.set_ydata([GEN_SCHEM_DIVIDER_Y0, by0 + 0.96 * bh])
    c0, c1 = F3.SCHEMATIC_CMAP_RANGE
    cmap = LinearSegmentedColormap.from_list("schem", F3.SCHEMATIC_CMAP(np.linspace(c0, c1, 256)))
    # the colour bar stands where the divider was: vertical, centred on b's split
    for ln in ax.lines[n_lines:]:
        xd = np.asarray(ln.get_xdata(), dtype=float)
        if xd.size == 2 and np.allclose(xd, split_u):
            ln.remove()
    w, y0, y1 = GEN_SCHEM_VCBAR
    x0 = split_u - 0.5 * w
    fx = lambda u: (u - F3.X0_U) / (F3.X1_U - F3.X0_U)       # noqa: E731
    fy = lambda u: (u - F3.Y0_U) / (F3.Y1_U - F3.Y0_U)       # noqa: E731
    cax = fig.add_axes([fx(x0), fy(y0), fx(x0 + w) - fx(x0), fy(y1) - fy(y0)])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax, orientation="vertical")
    cb.set_ticks([])
    cb.outline.set_linewidth(0.35)
    ax.text(split_u, y1 + 0.05, "high", fontsize=F3.FS_TICK, ha="center", va="bottom", zorder=9)
    ax.text(split_u, y0 - 0.05, "low", fontsize=F3.FS_TICK, ha="center", va="top", zorder=9)
    ax.text(split_u, GEN_SCHEM_TITLE_Y, "induced dipole\nstrength", fontsize=F3.FS_TICK, ha="center", va="top",
            linespacing=1.0, zorder=9)
    # the legend in one row, centred under the whole panel
    handles = [Line2D([], [], color=F3.MAGENTA, lw=0.8),
               Line2D([], [], color=F3.SCHEMATIC_ARC_COLOR, lw=0.6, alpha=0.8)]
    ax.legend(handles, ["incident light", "rescattered light"], frameon=False, fontsize=F3.FS_TICK,
              loc="center", ncol=2, handlelength=1.4, handletextpad=0.5, columnspacing=1.6, borderpad=0,
              bbox_to_anchor=(split_u, GEN_SCHEM_LEGEND_Y), bbox_transform=ax.transData)


# ---- panel b: each thruster as a square tile ---------------------------------------------------------
def panel_forces_tiles(fig, gs, cd):
    """Every thruster drawn as a square of side d (its lattice cell): the tiles meet edge to edge, so
    the colour field has no overlapping markers and no gaps. Colour, |F_parallel|; arrows, its
    direction on every F3.ARROW_STRIDE-th thruster."""
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle
    pos = cd["pos_um"]
    raw = {t: np.linalg.norm(cd[f"F_{t}"][:, :2], axis=1) for t in ("nc", "wc")}
    exp10 = int(np.floor(np.log10(max(np.max(np.abs(v)) for v in raw.values()))))
    mags = {t: v / 10.0 ** exp10 for t, v in raw.items()}
    norm = Normalize(min(v.min() for v in mags.values()), max(v.max() for v in mags.values()))
    cmap = F3._focused_turbo(norm.vmin, norm.vmax, mags["nc"].min(), mags["nc"].max())
    R = base_config().sail_radius * 1e6
    a = F3.FORCE_SPACING_UM
    sq = 0.5 * a * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    verts = pos[:, None, :] + sq[None]
    ij = np.rint(pos / a).astype(int)
    on_grid = np.all((ij - F3.ARROW_STRIDE // 2) % F3.ARROW_STRIDE == 0, axis=1)
    for col, (tag, title) in enumerate((("nc", "No coupling"), ("wc", "With coupling"))):
        ax = fig.add_subplot(gs[0, col])
        F = cd[f"F_{tag}"]
        f_xy = np.linalg.norm(F[:, :2], axis=1)
        pc = PolyCollection(verts, array=mags[tag], cmap=cmap, norm=norm, edgecolors="face",
                            linewidths=0.05, zorder=2)
        ax.add_collection(pc)
        sel = on_grid & (f_xy > 0)
        u = F[sel, :2] / f_xy[sel, None]
        ax.quiver(pos[sel, 0], pos[sel, 1], u[:, 0], u[:, 1], color=F3.ARROW_COLOR,
                  angles="xy", scale_units="xy", scale=1.0 / F3.ARROW_LENGTH_UM,
                  units="xy", width=F3.ARROW_SHAFT_WIDTH_UM,
                  headwidth=F3.ARROWHEAD_WIDTH_UM / F3.ARROW_SHAFT_WIDTH_UM,
                  headlength=F3.ARROWHEAD_LENGTH_UM / F3.ARROW_SHAFT_WIDTH_UM,
                  headaxislength=F3.ARROWHEAD_LENGTH_UM / F3.ARROW_SHAFT_WIDTH_UM,
                  pivot="tail", zorder=3)
        ax.add_patch(Circle((0, 0), R, fc="none", ec=(0.5, 0.5, 0.5), lw=0.45, ls=(0, (3, 2)), zorder=1))
        F3._map_axes(ax, F3.FORCE_MAP_EXTENT_FRACTION * R, 25)
        ax.set_title(title, fontsize=F3.FS_HEAD, fontweight="bold", pad=3)
        ax.set_xlabel(r"$x$ ($\mu$m)", labelpad=1.0)
        if col == 0:
            ax.set_ylabel(r"$y$ ($\mu$m)", labelpad=0.5)
        else:
            ax.tick_params(labelleft=False)
    cb = fig.colorbar(pc, cax=fig.add_subplot(gs[0, 2]))
    cb.set_label(rf"$|\mathbf{{F}}_\parallel|$ ($10^{{{exp10}}}$ N)")
    cb.outline.set_linewidth(0.45)
    return fig.axes[-3], fig.axes[-2]                  # the "No" and "With coupling" panels


# ---- when an unstable run's stack ends ------------------------------------------------------------
# Every unstable run is drawn until the sail is END_DISTANCE_R sail radii from the beam axis
# (|delta_xy|), whatever its tilt. Set in configure().
END_DISTANCE_R = 3.0
# The faint centre-of-mass trace drawn through every stack (see _stack_with_trace).
TRACE_COLOR, TRACE_ALPHA, TRACE_LW_PT = (0.35, 0.35, 0.40), 0.45, 0.6


def _load_run(orig, name, coupled):
    from storage import load_simulation
    run = orig(name, coupled)
    data = load_simulation(run_path(name, coupled))
    run["y_um"] = np.asarray(data["r_com"][:, 1], dtype=float) * 1e6      # load_run keeps x only
    return run


def _stack_with_trace(orig, ax, run, x_stack, x_text, side, r_um, norm, header, x_mid, az_deg):
    """The library's stack, plus a faint line through the sail's centre of mass over the whole
    shown run: the across-the-page displacement drawn exactly as the snapshots draw it (same
    projection, mirror, scale and clip), against a vertical position interpolated through the
    snapshots' own (time, row) pairs -- so the line passes through every drawn sail's centre."""
    texts = orig(ax, run, x_stack, x_text, side, r_um, norm, header, x_mid, az_deg)
    P = F3._view_matrix(az_deg)
    M = F3._mirror_for(run, P, x_stack, x_text)
    t = run["t"]
    keep = t <= run["t_show"] + 1e-12
    lat = (M @ np.stack([run["delta"][keep], run["y_um"][keep], np.zeros(keep.sum())]))
    d_max = F3.T_END_DISTANCE_R * r_um
    across = np.clip(P[0] @ lat, -d_max, d_max)
    cx = x_stack + F3.DISPLACEMENT_AMPLIFY * F3.SNAP_HW * across / r_um
    cx = np.clip(cx, F3.CELL_MARGIN, F3.CELL_W - F3.CELL_MARGIN)
    t_snap = np.array([s["t_actual"] for s in run["snaps"]])
    y_snap = F3.SNAP_Y0 + F3.SNAP_DY * np.arange(len(t_snap))
    order = np.argsort(t_snap)
    cy = np.interp(t[keep], t_snap[order], y_snap[order])
    ax.plot(cx, cy, color=TRACE_COLOR, alpha=TRACE_ALPHA, lw=F3._lw(TRACE_LW_PT), zorder=2.5,
            solid_capstyle="round")
    return texts


# ---- the figure ------------------------------------------------------------------------------------
# Left column, top to bottom: a (schematic), b (forces), c (stability map); right column, full
# height: d (the four sails with their colour bar). The cells of d are laid out from x = 0 and
# moved right by DX_RIGHT; the left column is placed from the library's RIGHT_COL_X0_U moved by
# DX_LEFT.
FORCES_Y = (3.72, 8.00)              # bottom and top of the forces block [u] (b, left column middle)
MAP_Y0 = 0.85                        # bottom of the map box [u] (c, left column bottom)
DX_LEFT = -0.75 - 13.0               # from RIGHT_COL_X0_U = 13.0 to the left edge of the canvas
DX_RIGHT = 10.9                      # the block of d, to the right


def main():
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle, Polygon
    from matplotlib.ticker import MaxNLocator
    F3._setup_style()
    m = F3.stability_map()
    verdicts = F3.map_verdicts(m)
    for name in F3.CASES:
        if verdicts[name] != F3.EXPECTED[name]:
            raise SystemExit(f"case {name} does not sit in its quadrant of the map")
    runs = {(n, c): F3.load_run(n, c) for n in F3.CASES for c in (False, True)}
    for (n, c), r in runs.items():
        jac = verdicts[n][1 if c else 0]
        print(f"run {n} {'wc' if c else 'nc'}: simulated {'stable' if r['stable'] else 'unstable'}"
              f" (shown to {r['t_show'] * 1e3:.3g} ms); map {'stable' if jac else 'unstable'}"
              f"{'' if jac == r['stable'] else '  <-- MISMATCH'}")
    cd = F3.panel_b_forces()
    all_vals = np.concatenate([s["dipole"] for r in runs.values() for s in r["snaps"]])
    norm = Normalize(vmin=float(np.percentile(all_vals, 0.5)), vmax=float(np.percentile(all_vals, 99.5)))
    r_um = F3.base_config().sail_radius * 1e6
    FS_TICK, FS_LABEL, FS_HEAD, FS_LETTER = F3.FS_TICK, F3.FS_LABEL, F3.FS_HEAD, F3.FS_LETTER

    fig = plt.figure(figsize=(F3.FIG_W_MM / 25.4, F3.FIG_H_MM / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(F3.X0_U, F3.X1_U)
    ax.set_ylim(F3.Y0_U, F3.Y1_U)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- d: the four sails (right column) ----------------------------------------------------------
    origins = {"A": (0.0, 5.55), "B": (5.75, 5.55), "C": (0.0, 0.0), "D": (5.75, 0.0)}
    for name, (x0, y0) in origins.items():
        x0 += DX_RIGHT
        flips = runs[(name, False)]["stable"] != runs[(name, True)]["stable"]
        ax.add_patch(Rectangle((x0, y0), F3.CELL_W, F3.CELL_H, fc=F3.CELL_FILL, ec=F3.BOUNDARY_COLOR,
                               lw=F3.CELL_LW_FLIP if flips else F3.CELL_LW, zorder=1))
        ax.text(x0 + 0.28, y0 + 5.1, F3.CASE_LABELS[name], fontsize=FS_HEAD, fontweight="bold",
                ha="center", va="center", zorder=7)
        xs = F3.STACK_X
        text_x = (xs[0] + F3.SNAP_HW + 0.08, xs[1] - F3.SNAP_HW - 0.08)
        sub = F3._Shifted(ax, x0, y0)
        # Each stack is seen in the plane it leaves in: a run that escapes mainly along y (load_run's
        # escape_axis: |y| > 2|x| at its end) in the yz plane, every other run in the xz plane of the
        # kick. Its own small axes sit in the cell's bottom corner on its side.
        for run, xsk, xt, side, head, corner in (
                (runs[(name, False)], xs[0], text_x[0], "right", "No coupling", 0.22),
                (runs[(name, True)], xs[1], text_x[1], "left", "With coupling", F3.CELL_W - 0.62)):
            az = 0.0 if (run["escape_axis"] == "y" and not VIEW_ALL_XZ) else -90.0
            F3._stack(sub, run, xsk, xt, side, r_um, norm, head, 0.5 * (xs[0] + xs[1]), az)
            F3._view_axes(sub, corner, 0.18, 0.32, az)
        sub.text(0.5 * (xs[0] + xs[1]), F3.SNAP_Y_TOP + 0.34, r"$t$ (ms)", fontsize=FS_TICK,
                 va="bottom", ha="center", zorder=7)
    cbx = 12.05 + DX_RIGHT
    cb_y0 = min(y for _, y in origins.values())                 # the 2x2 grid's frames, bottom to top
    cb_y1 = max(y for _, y in origins.values()) + F3.CELL_H
    cb_h = cb_y1 - cb_y0
    grad = np.linspace(0, 1, 256)[:, None]
    ax.imshow(grad, extent=(cbx, cbx + 0.22, cb_y0, cb_y1), origin="lower", cmap=F3.DIPOLE_CMAP,
              aspect="auto", zorder=2)
    ax.add_patch(Rectangle((cbx, cb_y0), 0.22, cb_h, fc="none", ec=(0.6, 0.6, 0.6), lw=0.3, zorder=3))
    for v in MaxNLocator(nbins=5).tick_values(norm.vmin, norm.vmax):
        if not norm.vmin - 1e-9 <= v <= norm.vmax + 1e-9:
            continue
        yv = cb_y0 + (v - norm.vmin) / (norm.vmax - norm.vmin) * cb_h
        ax.plot([cbx - 0.05, cbx], [yv, yv], color="black", lw=0.45, zorder=3)
        ax.text(cbx - 0.08, yv, f"{v:g}", fontsize=FS_TICK, va="center", ha="right")
    ax.text(cbx + 0.51, 0.5 * (cb_y0 + cb_y1), "Induced strength distribution", rotation=90, fontsize=FS_LABEL,
            ha="center", va="center")
    ax.text(-0.55 + DX_RIGHT, 11.3, "d", fontsize=FS_LETTER, fontweight="bold", ha="left", va="top")


    # ---- b: forces (left column, middle) -----------------------------------------------------------
    def fx(u):
        return (u - F3.X0_U) / (F3.X1_U - F3.X0_U)

    def fy(u):
        return (u - F3.Y0_U) / (F3.Y1_U - F3.Y0_U)

    col_x0 = fx(F3.RIGHT_COL_X0_U + DX_LEFT)
    col_w = fx(F3.X1_U) - fx(F3.RIGHT_COL_X0_U)
    col_top, col_bot = fy(FORCES_Y[1]), fy(FORCES_Y[0])
    col_h = col_top - col_bot
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.055], wspace=0.10,
                          left=col_x0 + 0.10 * col_w, right=col_x0 + 0.87 * col_w,
                          bottom=col_bot + 0.10 * col_h, top=col_top - 0.09 * col_h)
    b_axes = panel_forces_tiles(fig, gs, cd)
    fig.text(fx(LETTER_X), col_top, "b", fontsize=FS_LETTER, fontweight="bold", ha="left", va="top")

    # ---- a: schematic, drawn after b so its two halves sit over b's two panels -----------------
    fig.canvas.draw()                                  # settle b's equal-aspect axes positions
    to_u = lambda f: F3.X0_U + f * (F3.X1_U - F3.X0_U)  # noqa: E731
    pl, pr = (a_.get_position() for a_ in b_axes)
    split_u = to_u(0.5 * (pl.x1 + pr.x0))              # the left column's centre line
    generated_schematic(fig, ax, split_u=split_u,
                        centres_u=(to_u(0.5 * (pl.x0 + pl.x1)), to_u(0.5 * (pr.x0 + pr.x1))))
    t_a = ax.text(LETTER_X, 11.3, "a", fontsize=FS_LETTER, fontweight="bold", ha="left", va="top", zorder=9)
    # a's headings level with its letter, as b's panel titles are with "b"; the colour bar label's top
    # level with the headings' top
    fig.canvas.draw()
    inv = ax.transData.inverted()
    bb = t_a.get_window_extent().transformed(inv)
    heads = [t for t in ax.texts if t.get_text() in ("No coupling", "With coupling") and t.get_fontsize() == FS_LABEL]
    for t in heads:
        t.set_va("center")
        t.set_y(0.5 * (bb.y0 + bb.y1))
    fig.canvas.draw()
    top = max(t.get_window_extent().transformed(inv).y1 for t in heads)
    for t in ax.texts:
        if t.get_text() == "induced dipole\nstrength":
            t.set_y(top)

    # ---- c: stability map (left column, bottom), its MAP_CENTRE_THETA line on the column's centre ----
    my0, mw, mh = MAP_Y0, F3.MAP_B_W, F3.MAP_B_H
    (d0, d1), (t0, t1) = m["d_range"], F3.MAP_THETA_RANGE
    mx0 = split_u - (MAP_CENTRE_THETA - t0) / (t1 - t0) * mw
    box = (mx0, my0, mx0 + mw, my0 + mh)

    def map_x(th):
        return mx0 + (np.asarray(th) - t0) / (t1 - t0) * mw

    def map_y(dd):
        return my0 + (np.asarray(dd) - d0) / (d1 - d0) * mh

    ok = (m["theta"] >= t0) & (m["theta"] <= t1)
    xb = map_x(m["theta"][ok])
    lo_y, hi_y = map_y(np.clip(m["d_lo"][ok], d0, d1)), map_y(np.clip(m["d_hi"][ok], d0, d1))
    wc_lo, wc_hi = np.column_stack([xb, lo_y]), np.column_stack([xb, hi_y])
    wc_poly = np.vstack([wc_lo, wc_hi[::-1]])
    nc_line = np.column_stack([map_x(np.clip(m["theta_c"], t0, t1)), map_y(m["d"])])
    nc_line = nc_line[(m["d"] >= d0) & (m["d"] <= d1)]
    nc_poly = np.vstack([nc_line, [[box[2], box[3]], [box[2], box[1]]]])
    for poly, color, sign in ((nc_poly, F3.ORANGE, +1), (wc_poly, F3.BLUE, -1)):
        clip = Polygon(poly, closed=True, transform=ax.transData, fc="none", ec="none")
        F3._draw_hatch(ax, clip, box, sign, color, z=8.2)
    for line, color in ((nc_line, F3.ORANGE), (wc_hi, F3.BLUE), (wc_lo, F3.BLUE)):
        inside = (line[:, 1] > box[1] + 1e-9) & (line[:, 1] < box[3] - 1e-9)
        if inside.any():
            ax.plot(line[inside, 0], line[inside, 1], color=color, lw=0.7, ls=(0, (2.0, 1.2)), zorder=8.3)
    ax.add_patch(Rectangle(box[:2], mw, mh, fc="none", ec="black", lw=0.5, zorder=8.4))
    for th_tick in F3.MAP_THETA_TICKS:
        x = float(map_x(th_tick))
        ax.plot([x, x], [my0, my0 - 0.06], color="black", lw=0.45, zorder=8.4)
        ax.text(x, my0 - 0.09, f"{th_tick}", fontsize=FS_TICK, ha="center", va="top", zorder=8.4)
    for d_tick in F3.MAP_D_TICKS:
        y = float(map_y(d_tick))
        ax.plot([mx0, mx0 - 0.06], [y, y], color="black", lw=0.45, zorder=8.4)
        ax.text(mx0 - 0.09, y, f"{d_tick:.2f}", fontsize=FS_TICK, ha="right", va="center", zorder=8.4)
    ax.text(mx0 + 0.5 * mw, my0 - 0.50, r"$\theta$ (deg)", fontsize=FS_LABEL, ha="center", va="center", zorder=8.4)
    ax.text(mx0 - 0.62, my0 + 0.5 * mh, r"$d$ ($\mu$m)", fontsize=FS_LABEL, ha="center", va="center",
            rotation=90, zorder=8.4)
    pts = {n: (float(map_x(th)), float(map_y(dd))) for n, (dd, th) in F3.CASES.items()}
    ctr = np.mean(np.array(list(pts.values())), axis=0)
    for name, (x, y) in pts.items():
        ax.plot([x], [y], marker="o", ms=2.6, mfc="black", mec="white", mew=0.45, ls="none", zorder=8.6)
        v = np.array([x, y]) - ctr
        v = v / (np.linalg.norm(v) or 1.0)
        lx = min(max(x + 0.20 * v[0], box[0] + 0.13), box[2] - 0.13)
        ly = min(max(y + 0.14 * v[1], box[1] + 0.10), box[3] - 0.10)
        ax.text(lx, ly, F3.CASE_LABELS[name], fontsize=FS_TICK, fontweight="bold", ha="center",
                va="center", zorder=8.7, bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.6))
    ax.text(LETTER_X, my0 + mh + 0.30, "c", fontsize=FS_LETTER, fontweight="bold", ha="left",
            va="top", zorder=8.7)
    for k, (sign, color, label) in enumerate(((+1, F3.ORANGE, "stable without coupling"),
                                              (-1, F3.BLUE, "stable with coupling"))):
        xk = mx0 + mw + 0.35
        yk = my0 + mh - 0.25 - 0.32 * k
        sw = Rectangle((xk, yk - 0.10), 0.30, 0.20, fc="none", ec="none")
        ax.add_patch(sw)
        F3._draw_hatch(ax, sw, (xk, yk - 0.10, xk + 0.30, yk + 0.10), sign, color, z=8.6)
        ax.text(xk + 0.36, yk, label, fontsize=FS_LABEL, va="center", zorder=8.7)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.pdf", dpi=600)
    fig.savefig(OUTPUT_DIR / f"{OUTPUT_STEM}.png", dpi=300)
    print(f"Saved {(OUTPUT_DIR / OUTPUT_STEM).relative_to(REPO).as_posix()}.pdf/.png")


if __name__ == "__main__":
    configure()
    missing = [run_path(n, c) for n in F3.CASES for c in (False, True) if not run_path(n, c).exists()]
    if missing:
        raise SystemExit("missing runs (the HDF5 files are stored with Git LFS: `git lfs pull`):\n  "
                         + "\n  ".join(p.relative_to(REPO).as_posix() for p in missing))
    main()
