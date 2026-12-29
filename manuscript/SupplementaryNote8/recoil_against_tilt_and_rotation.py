"""Supplementary Note 8: recoil along the designed thrust direction against tilt and in-plane rotation.

Structures: the thruster of this work (dipole model, unpolarized), the type I motor of Wu et al. (COMSOL,
one circular helicity) and the nanorod pair of Tanaka et al. (COMSOL, linear polarization along the rods).

Run:    python recoil_against_tilt_and_rotation.py
Reads:  ../Fig1/Data/wu_motor_recoil.txt, Data/nanorod_pair_recoil.txt, Data/nanorod_pair_spectra.txt,
        the thruster model of ../Fig1/data_generation/compute_thruster_directionality.py
Writes: Results/recoil_against_tilt_and_rotation.{pdf,png}, Results/note8_macros.tex, Results/note8_numbers.txt
RESULT columns: tag, wavelength [nm], polar and azimuth angle of k [deg], polarization, F (3), F_rec (3),
scattering and absorption cross sections [nm^2], seconds.  Nanorod pair: forces as F/(I/c) in nm^2.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG1 = HERE.parent / "Fig1"
sys.path.insert(0, str(FIG1 / "data_generation"))
import compute_reference_cells_directionality as Cells  # noqa: E402
import compute_thruster_directionality as T  # noqa: E402
import directionality as Pm  # noqa: E402
import make_comsol_microdrone_motor_java as Motor  # noqa: E402
import recoil_sphere as R  # noqa: E402

BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"
N_SILICA, N_HSQ = 1.45, 1.4
PN_TO_NM2 = 1e-21 * 299792458.0 * 1e18       # pN per mW/um^2 -> F/(I/c) in nm^2 (motor data)
MAIN = "sph910/h5/r28"
VARIANTS = [("28", "5", MAIN), ("28", "7", "sph910/h7/r28"), ("20", "5", "sph910/h5/r20"),
            ("20", "7", "sph910/h7/r20"), ("0", "5", "sph910/h5/r0"), ("0", "7", "sph980/h7/r0")]
VARIANTS += [("28", "7", f"sph910/h7/r28/g{g}") for g in (60, 80, 120, 140)]      # gap [nm]; 100 nm elsewhere


def read(path):
    out = {}
    for line in path.read_text().splitlines():
        r = line.split()
        if r and r[0] == "RESULT":
            v = [float(x) for x in r[2:14]]
            out.setdefault(r[1], []).append(dict(lam=v[0], th=v[1], ph=v[2], pol=int(v[3]), F=np.array(v[4:7]),
                                                 Frec=np.array(v[7:10]), ext=v[10] + v[11]))
    return out


def zeros(a, f):
    i = np.where(f[1:] * f[:-1] < 0)[0]
    return [float(a[j] - f[j] * (a[j + 1] - a[j]) / (f[j + 1] - f[j])) for j in i]


def pair_tilt(rows):
    """tilt [deg] (+: light travels toward the short rod = along the thrust), recoil_x, total_x."""
    d = {}
    for r in rows:
        if r["ph"] in (0.0, 180.0):
            d[r["th"] if r["ph"] == 0 else -r["th"]] = (r["Frec"][0], r["F"][0])
    a = np.array(sorted(d))
    return (a, *np.array([d[x] for x in a]).T)


def motor_tilt(rows):
    """Same for the motor, helicity +1 (thrust along -x).  The mirror x -> -x exchanges the helicities, so light
    toward -x with helicity +1 is light toward +x with helicity -1, mirrored."""
    d = {}
    for r in rows:
        if r["ph"] != 0:
            continue
        if r["pol"] == 1:
            d[-r["th"]] = (-r["Frec"][0], -r["F"][0])
        elif r["th"] > 0:
            d[r["th"]] = (r["Frec"][0], r["F"][0])
    a = np.array(sorted(d))
    return (a, *np.array([d[x] for x in a]).T)


def balance(rows, n, unit=1.0):
    """Largest error of F - F_rec = (n_h/c) P_ext k [%]; unit: force unit of the rows in nm^2 (I/c)."""
    w = 0.0
    for r in rows:
        t, p = np.radians(r["th"]), np.radians(r["ph"])
        k = np.array([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)])
        w = max(w, np.linalg.norm(unit * (r["F"] - r["Frec"]) - n * r["ext"] * k) / (n * r["ext"]))
    return 100 * w


def main():
    pair = read(HERE / "Data" / "nanorod_pair_recoil.txt")
    wu = read(FIG1 / "Data" / "wu_motor_recoil.txt")
    mac, log = {}, []

    # ---- tilt
    ap, rp, tp = pair_tilt(pair[MAIN])
    aw, rw, tw = motor_tilt(wu["I/end/sph830/h7"])
    aw2, rw2, _ = motor_tilt(wu["I/end/sph830/h10"])
    at = np.arange(-90, 90.5, 1.0)
    P = T.particles()["thruster"]
    k = np.stack([np.sin(np.radians(at)), 0 * at, np.cos(np.radians(at))], -1)
    Ft = T.recoil(P, k)
    i0 = 90
    rt = Ft[:, 2] / Ft[i0, 2]
    dev = np.degrees(np.arctan2(np.abs(Ft[:, 0]), np.abs(Ft[:, 2])))
    zw, zp = zeros(aw, rw), zeros(ap, rp)
    assert len(zw) == 1 and len(zp) == 2 and (rt >= -1e-9).all()
    mac["Wu"] = f"{zw[0]:.0f}"
    mac["WuCoarse"] = f"{zeros(aw2, rw2)[0]:.1f}"
    mac["WuFine"] = f"{zw[0]:.1f}"
    mac["PairNear"], mac["PairFar"] = f"{-zp[0]:.0f}", f"{zp[1]:.0f}"
    n = lambda a, r, x: r[list(a).index(x)] / r[list(a).index(0)]
    mac["WuGrazing"] = f"{n(aw, rw, 90):.1f}"
    mac["PairGrazing"] = f"{n(ap, rp, -90):.1f}"
    for name, a in (("Thirty", 30), ("Sixty", 60)):
        mac["Thruster" + name] = f"{rt[i0 + a]:.2f}"
        mac["Dev" + name] = f"{dev[i0 + a]:.1f}"
    ztw, ztp = zeros(aw, tw), zeros(ap, tp)
    assert len(ztw) == 1 and len(ztp) == 1
    mac["WuTotal"], mac["PairTotal"] = f"{-ztw[0]:.0f}", f"{-ztp[0]:.0f}"
    ext = 4 * np.pi * T.Sc.KUM * np.imag(P["Ep"] + P["Mp"])          # sigma_ext [um^2], normal incidence
    mac["ThrusterRatio"] = f"{ext / abs(Ft[i0, 2]):.1f}"
    mac["WuBalance"] = f"{balance(wu['I/end/sph830/h7'], N_HSQ, PN_TO_NM2):.1f}"
    allp = [r for v in pair.values() for r in v]
    mac["PairBalance"] = f"{balance(allp, N_SILICA):.1f}"

    rowsT, near = ["tag: corner radius [nm] & gold mesh [nm] & wavelength [nm] & recoil reversals & total-force reversal"], []
    for rc, h, tag in VARIANTS:
        a, r, t = pair_tilt(pair[tag])
        z = zeros(a, r)
        assert len(z) == 2
        lam = pair[tag][0]["lam"]
        near.append(min(-z[0], z[1]))
        rowsT.append(f"{tag}: {rc} & {h} & {lam:.0f} & $-{-z[0]:.0f}^\\circ$ & $+{z[1]:.0f}^\\circ$ & "
                     f"$-{-zeros(a, t)[0]:.0f}^\\circ$\\\\")
    mac["NearMin"], mac["NearMax"] = f"{min(near):.0f}", f"{max(near):.0f}"
    # ---- directionality 2P - 1 of the pair for the two extreme corner radii (definition of Fig. 1c)
    def directionality(tag):
        G = Cells.full_grid({(x["th"], x["ph"], x["pol"]): x["Frec"] for x in pair[tag]}, Cells.mirrors(1, 2), True)
        return 2 * Pm.P_of(*R.interpolate_fine(G))[0] - 1

    with ThreadPoolExecutor(2) as ex:
        mac["DirRound"], mac["DirSharp"] = (f"{v:.2f}" for v in ex.map(directionality, (MAIN, "sph910/h5/r0")))
    # ---- in-plane rotation (normal incidence)
    psi = np.array(sorted(int(t.split("psi")[1]) for t in pair if t.startswith(MAIN + "/psi")))
    fx = np.array([pair[f"{MAIN}/psi{q}"][0]["Frec"][0] for q in psi])
    fy = np.array([pair[f"{MAIN}/psi{q}"][0]["Frec"][1] for q in psi])
    f0, f9 = fx[psi == 0][0], fx[psi == 90][0]
    law = f0 * np.cos(np.radians(psi)) ** 2 + f9 * np.sin(np.radians(psi)) ** 2
    mac["LawErr"] = f"{100 * np.abs(fx - law).max() / f0:.2f}"
    mac["Side"] = f"{100 * np.abs(fy).max() / f0:.1f}"
    mac["Ninety"] = f"{100 * max(abs(pair[t + '/psi90'][0]['Frec'][0] / pair[t + '/psi0'][0]['Frec'][0]) for t in ('sph910/h5/r28', 'sph910/h7/r28', 'sph910/h7/r20', 'sph910/h5/r0')):.2f}"
    # ---- spectra: extinction peaks and the minimum between them
    sp = read(HERE / "Data" / "nanorod_pair_spectra.txt")
    for tag, rows in sorted(sp.items()):
        rows = sorted(rows, key=lambda r: r["lam"])
        log.append(f"spectrum {tag}: " + " ".join(f"{r['lam']:.0f}:{r['ext']:.0f}" for r in rows))

    # ---- maps over the hemisphere of incidence directions, thrust direction of the motors along +x
    recw = {(x["th"], x["ph"], x["pol"]): x["Frec"] for x in wu["I/end/sph830/h7"]}
    recp = {(x["th"], x["ph"], x["pol"]): x["Frec"] for x in pair[MAIN]}
    Gw, Gp = R.grid(recw, "I", -1), Cells.full_grid(recp, Cells.mirrors(1, 2), True)
    assert not np.isnan(Gw).any() and not np.isnan(Gp).any()
    th, ph, Fw = R.interpolate_fine(Gw)
    _, _, Fp = R.interpolate_fine(Gp)
    up = th < np.pi / 2
    kk = np.stack(np.broadcast_arrays(np.sin(th[up])[:, None] * np.cos(ph), np.sin(th[up])[:, None] * np.sin(ph),
                                      np.cos(th[up])[:, None]), -1)
    maps = [T.recoil(P, kk)[..., 2] / Ft[i0, 2], Fw[up][..., 0] / Gw[0, 0, 0], Fp[up][..., 0] / Gp[0, 0, 0]]
    for nm, m in zip(("thruster", "Wu type I", "nanorod pair"), maps):
        neg = m < 0
        first = np.degrees(th[up][np.where(neg.any(1))[0][0]]) if neg.any() else np.nan
        az = np.degrees(ph[np.where(neg.any(0) & (neg.argmax(0) == neg.argmax(0)[neg.any(0)].min()))[0]]) if neg.any() else []
        frac = (np.sin(th[up])[:, None] * neg).sum() / (np.sin(th[up])[:, None] * np.ones_like(m)).sum()
        log.append(f"map {nm}: range {m.min():+.2f} to {m.max():+.2f}; first reversal at {first:.2f} deg, azimuth "
                   f"{np.round(az)}; reversed over {100 * frac:.0f}% of the hemisphere")
        if neg.any():
            mac[{"W": "WuShare", "n": "PairShare"}[nm[0]]] = f"{100 * frac:.0f}"

    out = "% written by recoil_against_tilt_and_rotation.py\n"
    out += "".join(f"\\newcommand{{\\NEight{a}}}{{{b}}}\n" for a, b in mac.items())
    (HERE / "Results" / "note8_macros.tex").write_text(out)
    for nm, a, r, t in (("Wu type I, helicity +1", aw, rw, tw), ("nanorod pair", ap, rp, tp)):
        log += [f"{nm}: tilt [deg], recoil and total force along the thrust direction / recoil at normal incidence"]
        s = r[list(a).index(0)]
        log += [f"  {x:+4.0f} {u / s:+.3f} {v / s:+.3f}" for x, u, v in zip(a, r, t)]
    log += ["thruster: tilt, recoil along the axis / normal incidence, angle between recoil and axis [deg]"]
    log += [f"  {x:+4.0f} {u:+.3f} {v:.1f}" for x, u, v in zip(at[::5], rt[::5], dev[::5])]
    log += ["nanorod pair, rotation: angle, F_rec,x and F_rec,y / F_rec,x(0)"]
    log += [f"  {q:4d} {u / f0:+.4f} {v / f0:+.4f}" for q, u, v in zip(psi, fx, fy)]
    log += [f"{a} = {b}" for a, b in mac.items()] + rowsT
    (HERE / "Results" / "note8_numbers.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log[-len(mac) - len(rowsT):]))
    draw(maps, (at, rt), (aw, rw / rw[18]), (ap, rp / rp[18]), (psi, fx / f0, f9 / f0))


def icon(ax, kind):
    """The structure seen along the light at normal incidence, with its thrust direction (red)."""
    from matplotlib.patches import Circle, Rectangle
    ax.set(xlim=(-165, 165), ylim=(-165, 165), aspect="equal")
    ax.axis("off")
    gold, red = "#d9a520", "#c62828"
    if kind == "thruster":                                      # axis normal to the page
        ax.add_patch(Circle((0, 0), 110, fc="#c9d3ea", ec="#28324a", lw=0.6))
        ax.add_patch(Circle((0, 0), 34, fc="white", ec=red, lw=0.9))
        ax.add_patch(Circle((0, 0), 9, color=red, lw=0))
        return
    rods = Motor.rods() if kind == "wu" else [(-110, -87.5, 60, 175), (50, -65, 60, 130)]
    for x0, y0, w, h in rods:
        ax.add_patch(Rectangle((x0, y0), w, h, color=gold, lw=0))
    y = 5 if kind == "wu" else 0
    ax.annotate("", (160, y), (-15, y), arrowprops=dict(arrowstyle="-|>", color=red, lw=1.0, mutation_scale=7,
                                                        shrinkA=0, shrinkB=0))


def draw(maps, thr, wu, pair, rot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.2, "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42})
    W, H = 6.3, 4.25
    fig = plt.figure(figsize=(W, H))
    the, phe = np.arange(0, 90.1, 0.5), np.radians(np.arange(0, 360.1, 2.0))
    names = ("Thruster (this work)", "Wu et al., type I motor", "Tanaka et al., nanorod pair")
    for q, (m, name, kind) in enumerate(zip(maps, names, ("thruster", "wu", "pair"))):
        x0 = 0.045 + 0.297 * q
        ax = fig.add_axes([x0 + 0.035, 0.57, 0.21, 0.21 * W / H], projection="polar")
        im = ax.pcolormesh(phe, the, m, cmap="RdBu_r", vmin=-2, vmax=2, shading="flat", rasterized=True)
        pc = np.radians(np.arange(1, 362, 2.0))                 # closed in azimuth for the contour
        if (m < 0).any():
            ax.contour(pc, np.arange(0.25, 90, 0.5), np.c_[m, m[:, 0]], [0], colors="k", linewidths=0.9)
        ax.set_ylim(0, 90)
        ax.set_yticks([30, 60, 90])
        ax.set_yticklabels([])
        ax.set_xticks(np.radians(np.arange(0, 360, 45)))
        ax.tick_params(axis="x", pad=0, labelsize=6.5)
        for lab, deg in zip(ax.get_xticklabels(), range(0, 360, 45)):
            lab.set_ha("left" if deg in (0, 45, 315) else "right" if deg in (135, 180, 225) else "center")
        ax.grid(color="0.25", lw=0.35, alpha=0.6)
        # the section shown in panel d, in the colour of its curve, with the tilts of its axis
        import matplotlib.patheffects as pe
        halo = [pe.withStroke(linewidth=1.6, foreground="white")]
        ax.plot([np.pi, 0], [90, 90], color=(BLUE, ORANGE, GREEN)[q], lw=1.5, zorder=4,
                path_effects=[pe.withStroke(linewidth=2.7, foreground="white")])
        for t in (-60, -30, 0, 30, 60):
            ax.plot(0 if t >= 0 else np.pi, abs(t), "o", ms=2.6, mfc="white", mec="k", mew=0.6, zorder=5)
            ax.annotate(f"{t}°".replace("-", "−"), (0 if t >= 0 else np.pi, abs(t)), xytext=(0, -3.5),
                        textcoords="offset points", ha="center", va="top", fontsize=6, zorder=6, path_effects=halo)
        fig.text(x0 + 0.14, 0.955, name, ha="center", va="bottom", fontsize=8)
        fig.text(x0 - 0.02, 0.955, "abc"[q], fontsize=9, fontweight="bold", va="bottom")
        icon(fig.add_axes([x0 - 0.028, 0.868, 0.056, 0.056 * W / H]), kind)
    cax = fig.add_axes([0.922, 0.60, 0.013, 0.17 * W / H])
    cb = fig.colorbar(im, cax=cax, ticks=(-2, -1, 0, 1, 2))
    cb.outline.set_linewidth(0.6)
    cb.set_label(r"$\mathbf{F}_{\rm rec}\!\cdot\hat{\mathbf{t}}$ / normal incidence", fontsize=7, labelpad=3)
    a = fig.add_axes([0.075, 0.10, 0.50, 0.335])
    b = fig.add_axes([0.67, 0.10, 0.315, 0.335])
    a.axhspan(-1.6, 0, color="0.93", lw=0, zorder=0)
    a.axhline(0, color="0.35", lw=0.5, zorder=1)
    a.plot(*thr, color=BLUE, label="Thruster (this work)")
    a.plot(*wu, "-o", color=ORANGE, ms=2.4, clip_on=False, label="Wu et al., type I motor")
    a.plot(*pair, "-s", color=GREEN, ms=2.2, clip_on=False, label="Tanaka et al., nanorod pair")
    a.set(xlim=(-90, 90), ylim=(-1.6, 2.75), xticks=range(-90, 91, 30), yticks=(-1, 0, 1, 2),
          xlabel="Tilt of the light from the normal [deg]",
          ylabel=r"$\mathbf{F}_{\rm rec}\!\cdot\hat{\mathbf{t}}$ / normal incidence")
    a.text(-22, -1.5, "recoil reversed", color="0.35", fontsize=7, va="bottom")
    a.legend(frameon=False, loc="upper right", borderaxespad=0.3, handlelength=1.6, labelspacing=0.3)
    x = np.linspace(0, 90, 181)
    c = np.cos(np.radians(x)) ** 2
    b.axhline(0, color="0.35", lw=0.5, zorder=1)
    b.plot(x, np.ones_like(x), color=BLUE)
    b.plot(x, np.ones_like(x), color=ORANGE, ls=(0, (3, 3)))
    b.plot(x, c + rot[2] * (1 - c), color=GREEN)
    m = rot[0] <= 90
    b.plot(rot[0][m], rot[1][m], "s", color=GREEN, ms=3, clip_on=False, zorder=3)
    b.set(xlim=(0, 90), ylim=(-0.08, 1.2), xticks=range(0, 91, 30), yticks=(0, 0.5, 1),
          xlabel="In-plane rotation of the structure [deg]")
    for ax, s, dx in ((a, "d", -0.125), (b, "e", -0.16)):
        ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    for e in ("pdf", "png"):
        fig.savefig(HERE / "Results" / f"recoil_against_tilt_and_rotation.{e}", dpi=300)


if __name__ == "__main__":
    main()
