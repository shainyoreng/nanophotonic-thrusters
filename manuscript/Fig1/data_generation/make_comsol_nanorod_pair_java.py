"""Writes the COMSOL batch jobs (Java) of the nanorod pair of Tanaka et al., Sci. Adv. 6, eabc3726 (2020).

The model is that of the Wu et al. motor (make_comsol_microdrone_motor_java.py), with
  - the two gold rods of the pair, along y: the long one (175 nm) at -x, the short one (130 nm) at +x;
  - silica (n = 1.45) as the surrounding medium;
  - vertical edges rounded with the corner radius RC;
  - linear polarization: the direction of the rods projected on the plane normal to k;
  - forces as F/(I0/c) in nm^2.

Jobs: the sphere of incidence directions (polar angle every 5 deg, azimuth 0, 45, 90, 135, 180 deg).

Run:    python make_comsol_nanorod_pair_java.py     (then run_comsol_jobs.sh jobs_nanorod_pair.txt ...)
Writes: comsol_jobs/<job>.java and comsol_jobs/jobs_nanorod_pair.txt
The RESULT lines of the jobs are ../Data/nanorod_pair_recoil.txt.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_comsol_cell_recoil_java as Cell  # noqa: E402
import make_comsol_microdrone_motor_java as Motor  # noqa: E402

OUT = HERE / "comsol_jobs"
GAP = 100.0                                 # nm, measured on the electron micrograph of the source
RC = 28                                     # nm, corner radius: see ../README.md
MESH = 5                                    # nm, gold mesh
LAM = 910                                   # nm
POLARS = list(range(0, 91, 5))
AZIMUTHS = (0, 45, 90, 135, 180)
JC = list(Motor.JC) + [(1.2155, 0.35, 8.145)]     # Johnson & Christy gold, one more point at long wavelengths

ROUNDED_ROD = """      var wp = g.create("wp" + i, "WorkPlane");
      wp.set("quickplane", "xy");
      wp.set("quickz", -25.0);
      wp.geom().create("r1", "Rectangle");
      wp.geom().feature("r1").set("size", new double[]{RODS[i][2], RODS[i][3]});
      wp.geom().feature("r1").set("pos", new double[]{RODS[i][0], RODS[i][1]});
      wp.geom().create("fil1", "Fillet");
      wp.geom().feature("fil1").selection("point").set("r1", 1, 2, 3, 4);
      wp.geom().feature("fil1").set("radius", RC);
      g.create(t, "Extrude");
      g.feature(t).setIndex("distance", "50", 0);
      g.feature(t).selection("input").set("wp" + i);
"""


def make_template():
    """The Java template of the motor, changed as listed above; and its block that creates one sharp rod."""
    t = Motor.TEMPLATE
    # the linear-polarization helpers of the unit cells
    helpers = Cell.TEMPLATE[Cell.TEMPLATE.index("  static final double[] EPOL"):
                            Cell.TEMPLATE.index("  static void solveAndReport")]
    changes = [
        ("  static void solveAndReport", helpers + "  static void solveAndReport"),
        ('    model.param().set("hel", Integer.toString(hel));\n',
         '    double[] c = linCoef(a, f, hel);\n    model.param().set("cp", Double.toString(c[0]));\n'
         '    model.param().set("cs", Double.toString(c[1]));\n'),
        ('    model.param().set("hel", "1");\n',
         '    model.param().set("cp", "0");\n    model.param().set("cs", "1");\n'),
        ('"E0/sqrt(2)*(px+j*hel*sx)*phs"', '"E0*(cp*px+cs*sx)*phs"'),
        ('"E0/sqrt(2)*(py+j*hel*sy)*phs"', '"E0*(cp*py+cs*sy)*phs"'),
        ('"E0/sqrt(2)*pz*phs"', '"E0*cp*pz*phs"'),
        ("for (int hel : new int[]{1, -1}) solveAndReport(tag, lam, 0, 0, hel);",
         'solveAndReport(tag + "/spec", lam, 0, 0, 0);'),
        ("for (int hel : new int[]{1, -1}) solveAndReport(tag, __LAMOP__, a, f, hel);",
         "for (int hel : linDegenerate(a, f) ? new int[]{2, -2} : new int[]{0}) solveAndReport(tag, __LAMOP__, a, f, hel);"),
        ('model.param().set("nm", "1.4")', 'model.param().set("nm", "1.45")'),
        ('"/I0*1e21"', '"/I0*c_const*1e18"'),
        ("740[nm]/nm/6", "700[nm]/nm/6"),
    ]
    for old, new in changes:
        assert old in t, old
        t = t.replace(old, new)
    a = t.index("    if (__REFINE__) {")                     # no local refinement
    t = t[:a] + t[t.index("    return model;", a):]
    assert "hel*" not in t
    return t, t[t.index('      g.create(t, "Block");'):t.index('      g.feature(t).set("contributeto"')]


TEMPLATE, SHARP_ROD = make_template()


def rods(gap):
    """(x0, y0, width, length) of the long and the short rod [nm]."""
    s = (gap + 60) / 2                                        # half the distance between the centres
    return [(-s - 30, -87.5, 60.0, 175.0), (s - 30, -65.0, 60.0, 130.0)]


def java_table(rows, fmt):
    return "{" + ",".join("{" + ",".join(format(v, fmt) for v in r) + "}" for r in rows) + "}"


def job(name, mesh, rc, polars, azimuths):
    src = TEMPLATE.replace(SHARP_ROD, ROUNDED_ROD.replace("RC", f"{rc:g}"))
    for key, value in {
            "__EPOL__": "new double[]{0,1,0}", "__CLASS__": name, "__KIND__": "Tanaka pair",
            "__VARIANT__": f"gap {GAP:g}", "__TAG__": f"sph{LAM:g}/h{mesh:g}/r{rc:g}",
            "__RODS__": java_table(rods(GAP), ".4f"), "__JC__": java_table(JC, "g"),
            "__T__": "50", "__RINT__": "330", "__RPHYS__": "420", "__TPML__": "314", "__HAU__": f"{mesh:g}",
            "__LAMOP__": f"{LAM:g}", "__LAMS__": "new double[]" + Motor.arr([]),
            "__ALPHAS__": "new double[]" + Motor.arr(list(polars)),
            "__PHIS__": "new double[]" + Motor.arr(list(azimuths))}.items():
        src = src.replace(key, value)
    left = [line for line in src.splitlines() if "__" in line]
    assert not left, left
    (OUT / f"{name}.java").write_text(src, newline="\n")
    return name


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [job(f"T2_h{MESH}_r{RC}_l{LAM}_p{f}_c{c}", MESH, RC, POLARS[c:c + 3], [f])      # three polar angles per job
            for f in AZIMUTHS for c in range(0, 19, 3)]
    (OUT / "jobs_nanorod_pair.txt").write_text("\n".join(jobs) + "\n", newline="\n")
    print(len(jobs), "jobs")


if __name__ == "__main__":
    main()
