"""Writes the COMSOL batch jobs (Java) of the published unit cells of Fig. 1c: recoil over the sphere of incidence.

Model (COMSOL Multiphysics, Wave Optics module, frequency domain): one isolated, lossless unit cell in a
homogeneous host, scattered-field formulation, spherical PML, background plane wave; the recoil is the
stress integral of the SCATTERED field over a sphere in the host -- exact on any closed surface outside the
cell.  The cell is built from blocks and cylinders, one material per part; each job solves a list of
incidence directions and prints one RESULT line per solve (format: ../README.md), the recoil as
F_rec/(I0/c) in nm^2 (the directionality P is scale-free).  z is the slab normal.

Cells:
  srivastava  Srivastava et al., Opt. Express 32, 1756 (2024), unit-cell II: Si ridges (3.5220) 0.80 um tall,
              widths 0.76 / 0.54 um centred at -0.52 / +0.46 um, under a 0.50 um SiO2 slab (1.4582), period
              2.24 um; a 1D grating, taken as a 2.24 x 2.24 um cell; lambda 1.2 um, vacuum; E along x (across
              the ridges).  No z-mirror: polar 0-180 deg.  Mirror y: azimuths 0-180 deg.
  andren      Andren et al., Nat. Nanotechnol. 16, 970 (2021): two Si blocks (3.45) 270 and 400 nm long, 200 nm
              wide, 460 nm tall, 50 nm apart, in n = 1.45; lambda 1064 nm; E along x (along the blocks).
              Mirrors y, z: polar 0-90, azimuths 0-180 deg.
  gao         Gao et al., Nat. Commun. 15, 4203 (2024): SiN (2.0) slab 200 nm with two ridges 600 and 200 nm wide,
              400 nm tall, 1.6 x 1.6 um cell; lambda 1064 nm, vacuum; E along y (along the ridges).  Mirror y.
  paniagua    Paniagua-Dominguez et al., Nano Lett. 18, 2124 (2018): Si dimer (3.77, Palik at 715 nm,
              lossless), disks 150 / 190 nm diameter, 250 nm tall, 50 nm gap; lambda 715 nm; vacuum (the
              published semi-infinite glass substrate cannot be part of an isolated cell); unpolarized (the two
              helicities).  Mirrors y, z: polar 0-90, azimuths 0-180 deg.  Two mesh levels (the uncertainty of
              its P is their difference).

Two job families, each written from the Java template it was run with:
  TEMPLATE             linear polarization (srivastava, andren, gao): the paper's polarization axis projected
                       on the plane perpendicular to k (polarization code 0); where k is along that axis the
                       two orthogonal waves (codes +2, -2).  CHUNK polar angles per job.
                       Classes Cell_<cell>_lin<axis>_<mesh>_p<azimuth>_c<chunk>, list jobs_linear.txt.
  TEMPLATE_HELICITIES  both circular helicities (codes +1, -1), all polar angles of one azimuth per job
                       (paniagua).  Classes Cell_paniagua_<mesh>_p<azimuth>, list jobs_helicities.txt.
The Java sources are written with Windows line ends, as they were for the runs of the paper, so that this
script reproduces those files byte for byte on any system.  (TEMPLATE also carries the geometry code for
extruded polygons, which none of these cells uses.)

Run:    python make_comsol_cell_recoil_java.py [output folder]      (default: comsol_jobs/cells next to this file)
Then:   run_comsol_jobs.sh (compile and run every class of a job list; collect the RESULT lines)
Reads:  nothing
Writes: the Java sources and the two job lists
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTDIR = HERE / "comsol_jobs" / "cells"
L = 2240.0
CHUNK = 4                # incidence polar angles per job of the linear-polarization family


# pol: the paper's linear polarization in the cell frame (None = the two helicities, i.e. unpolarized)
CELLS = {
    "srivastava": dict(lam=1200.0, host=1.0, mats=[1.4582, 3.5220], pol=(1, 0, 0),     # TM, E across the ridges
                       parts=[("block", -L / 2, -L / 2, 0.0, L, L, 500.0, 0),
                              ("block", -900.0, -L / 2, -800.0, 760.0, L, 800.0, 1),
                              ("block", 190.0, -L / 2, -800.0, 540.0, L, 800.0, 1)],
                       alphas=list(range(0, 181, 5)), phis=[0, 45, 90, 135, 180],
                       meshes={"m1": (6.0, 5.0)}),        # (solid lambda/(n*x), host lambda/x)
    "paniagua": dict(lam=715.0, host=1.0, mats=[3.77], pol=None,                       # unpolarized lens
                     parts=[("cyl", -95.0, 0.0, -125.0, 75.0, 250.0, 0),
                            ("cyl", 125.0, 0.0, -125.0, 95.0, 250.0, 0)],
                     alphas=list(range(0, 91, 5)), phis=[0, 45, 90, 135, 180],
                     meshes={"m1": (10.0, 6.0), "m2": (14.0, 7.0)}),
    "andren": dict(lam=1064.0, host=1.45, mats=[3.45], pol=(1, 0, 0),                  # E along the blocks
                   parts=[("block", -360.0, -100.0, -230.0, 270.0, 200.0, 460.0, 0),
                          ("block", -40.0, -100.0, -230.0, 400.0, 200.0, 460.0, 0)],
                   alphas=list(range(0, 91, 5)), phis=[0, 45, 90, 135, 180],
                   meshes={"m1": (10.0, 6.0)}),
    "gao": dict(lam=1064.0, host=1.0, mats=[2.0], pol=(0, 1, 0),                       # TE cell, E along the ridges
                parts=[("block", 0.0, 0.0, 0.0, 1600.0, 1600.0, 200.0, 0),
                       ("block", 300.0, 0.0, 200.0, 600.0, 1600.0, 400.0, 0),
                       ("block", 1090.0, 0.0, 200.0, 200.0, 1600.0, 400.0, 0)],
                alphas=list(range(0, 181, 5)), phis=[0, 45, 90, 135, 180],
                meshes={"m1": (6.0, 5.0)}),
}
RUN_LINEAR = ["srivastava", "andren", "gao"]     # written from TEMPLATE
RUN_HELICITIES = ["paniagua"]                    # written from TEMPLATE_HELICITIES

TEMPLATE = r"""
// Recoil over the sphere of incidence: cell __CELL__, mesh __MESH__, azimuth __PHI__ deg.
// Generated by make_comsol_cell_recoil_java.py -- see that file for the set-up.
import com.comsol.model.*;
import com.comsol.model.util.*;

public class __CLASS__ {
  static Model model;
  static final double[][] PARTS = __PARTS__;     // {type(0 block,1 cyl), a,b,c,d,e,f, mat}
  static final double[] NMAT = __NMAT__;
  static final double[][][][] PRISMS = __PRISMS__;   // per prism: outer polygon, then holes (x, y rows)
  static void tryRun(String what, Runnable r) {
    try { r.run(); } catch (Exception e) { System.out.println("WARN " + what + ": " + e.getMessage()); }
  }
  static double ev(String expr) {
    model.result().numerical("gev1").set("expr", new String[]{expr});
    return model.result().numerical("gev1").getReal()[0][0];
  }
  static final double[] EPOL = __EPOL__;          // linear polarization (cell frame), or null: two helicities
  static double[] linCoef(double a, double f, int hel) {     // E = cp p + cs s, |cp|^2 + |cs|^2 = 1
    if (hel == 2) return new double[]{1, 0};
    if (hel == -2) return new double[]{0, 1};
    double ar = Math.toRadians(a), fr = Math.toRadians(f);
    double[] p = {Math.cos(ar) * Math.cos(fr), Math.cos(ar) * Math.sin(fr), -Math.sin(ar)};
    double[] s = {-Math.sin(fr), Math.cos(fr), 0};
    double cp = EPOL[0] * p[0] + EPOL[1] * p[1] + EPOL[2] * p[2], cs = EPOL[0] * s[0] + EPOL[1] * s[1] + EPOL[2] * s[2];
    double nn = Math.sqrt(cp * cp + cs * cs);
    return new double[]{cp / nn, cs / nn};
  }
  static boolean linDegenerate(double a, double f) {        // k along EPOL: the projection vanishes
    double ar = Math.toRadians(a), fr = Math.toRadians(f);
    double[] k = {Math.sin(ar) * Math.cos(fr), Math.sin(ar) * Math.sin(fr), Math.cos(ar)};
    double d = EPOL[0] * k[0] + EPOL[1] * k[1] + EPOL[2] * k[2];
    return 1 - d * d < 1e-8;
  }
  static void solveAndReport(double a, double f, int hel) {
    model.param().set("alpha", a + "[deg]");
    model.param().set("phi", f + "[deg]");
    if (Math.abs(hel) == 1) {
      model.param().set("hel", Integer.toString(hel));
      model.param().set("cp", "1/sqrt(2)");
      model.param().set("cs", "j*hel/sqrt(2)");
    } else {
      double[] c = linCoef(a, f, hel);
      model.param().set("cp", Double.toString(c[0]));
      model.param().set("cs", Double.toString(c[1]));
    }
    long t0 = System.currentTimeMillis();
    model.sol("sol1").runAll();
    double dt = (System.currentTimeMillis() - t0) / 1000.0;
    String u = "/I0*c_const*1e18";     // N per (W/m^2 / c) -> nm^2
    String p = "/I0*1e18";
    System.out.println("RESULT __CELL__/comsol/c__LAM__/__MESH__ __LAM__ " + a + " " + f + " " + hel
        + " nan nan nan " + ev("intop1(Tsx)" + u) + " " + ev("intop1(Tsy)" + u) + " " + ev("intop1(Tsz)" + u)
        + " " + ev("intop1(Ssn)" + p) + " " + ev("-intop1(Stn)" + p) + " " + dt);
  }

  public static Model run() throws Exception {
    model = ModelUtil.create("Model");
    model.param().set("lda0", "__LAM__[nm]");
    model.param().set("nm", "__HOST__");
    model.param().set("alpha", "0[deg]");
    model.param().set("phi", "0[deg]");
    model.param().set("hel", "1");
    model.param().set("cp", "1/sqrt(2)");
    model.param().set("cs", "j*hel/sqrt(2)");
    model.param().set("E0", "1[V/m]");
    model.param().set("I0", "nm*E0^2/(2*Z0_const)");
    model.param().set("epsm", "epsilon0_const*nm^2");
    model.param().set("khx", "sin(alpha)*cos(phi)");
    model.param().set("khy", "sin(alpha)*sin(phi)");
    model.param().set("khz", "cos(alpha)");
    model.param().set("px", "cos(alpha)*cos(phi)");
    model.param().set("py", "cos(alpha)*sin(phi)");
    model.param().set("pz", "-sin(alpha)");
    model.param().set("sx", "-sin(phi)");
    model.param().set("sy", "cos(phi)");
    model.param().set("Rint", "__RINT__[nm]");
    model.param().set("Rph", "__RPHYS__[nm]");
    model.param().set("tpml", "__TPML__[nm]");

    model.component().create("comp1", true);
    GeomSequence g = model.component("comp1").geom().create("geom1", 3);
    g.lengthUnit("nm");
    for (int m = 0; m < NMAT.length; m++) g.selection().create("cs" + m, "CumulativeSelection");
    for (int i = 0; i < PARTS.length; i++) {
      double[] q = PARTS[i];
      String t = "part" + i;
      if (q[0] == 0) {
        g.create(t, "Block");
        g.feature(t).set("size", new double[]{q[4], q[5], q[6]});
        g.feature(t).set("pos", new double[]{q[1], q[2], q[3]});
      } else if (q[0] == 2) {                              // {2, k, z0, h, 0,0,0, mat}: PRISMS[k]
        double[][][] pr = PRISMS[(int) q[1]];
        var wp = g.create("wp" + i, "WorkPlane");
        wp.set("quickplane", "xy");
        wp.set("quickz", q[2]);
        wp.geom().create("o", "Polygon");
        wp.geom().feature("o").set("source", "table");
        wp.geom().feature("o").set("table", pr[0]);
        String[] holes = new String[pr.length - 1];
        for (int hh = 1; hh < pr.length; hh++) {
          wp.geom().create("h" + hh, "Polygon");
          wp.geom().feature("h" + hh).set("source", "table");
          wp.geom().feature("h" + hh).set("table", pr[hh]);
          holes[hh - 1] = "h" + hh;
        }
        if (holes.length > 0) {
          wp.geom().create("d", "Difference");
          wp.geom().feature("d").selection("input").set("o");
          wp.geom().feature("d").selection("input2").set(holes);
        }
        g.create(t, "Extrude");
        g.feature(t).setIndex("distance", Double.toString(q[3]), 0);
        g.feature(t).selection("input").set("wp" + i);
      } else {
        g.create(t, "Cylinder");
        g.feature(t).set("r", q[4]);
        g.feature(t).set("h", q[5]);
        g.feature(t).set("pos", new double[]{q[1], q[2], q[3]});
      }
      g.feature(t).set("contributeto", "cs" + (int) q[7]);
    }
    g.create("sint", "Sphere");
    g.feature("sint").set("r", "Rint");
    g.create("sph", "Sphere");
    g.feature("sph").set("r", "Rph+tpml");
    g.feature("sph").set("layername", new String[]{"Layer 1"});
    g.feature("sph").setIndex("layer", "tpml", 0);
    g.run();
    System.out.println("INFO domains " + g.getNDomains() + " boundaries " + g.getNBoundaries());

    var sel = model.component("comp1").selection();
    sel.create("inph", "Ball");
    sel.get("inph").set("entitydim", 3);
    sel.get("inph").set("r", "Rph+1[nm]");
    sel.get("inph").set("condition", "inside");
    sel.create("pml", "Complement");
    sel.get("pml").set("entitydim", 3);
    sel.get("pml").set("input", new String[]{"inph"});
    sel.create("bout", "Ball");
    sel.get("bout").set("entitydim", 2);
    sel.get("bout").set("r", "Rint+1[nm]");
    sel.get("bout").set("condition", "inside");
    sel.create("bin", "Ball");
    sel.get("bin").set("entitydim", 2);
    sel.get("bin").set("r", "Rint-1[nm]");
    sel.get("bin").set("condition", "inside");
    sel.create("surf", "Difference");
    sel.get("surf").set("entitydim", 2);
    sel.get("surf").set("add", new String[]{"bout"});
    sel.get("surf").set("subtract", new String[]{"bin"});
    System.out.println("INFO pml domains " + sel.get("pml").entities().length
        + ", surface boundaries " + sel.get("surf").entities().length);

    Material host = model.component("comp1").material().create("mh", "Common");
    host.selection().all();
    host.propertyGroup().create("RefractiveIndex", "Refractive index");
    host.propertyGroup("RefractiveIndex").set("n", new String[]{"nm"});
    host.propertyGroup("RefractiveIndex").set("ki", new String[]{"0"});
    for (int m = 0; m < NMAT.length; m++) {
      Material mt = model.component("comp1").material().create("m" + m, "Common");
      mt.selection().named("geom1_cs" + m + "_dom");
      mt.propertyGroup().create("RefractiveIndex", "Refractive index");
      mt.propertyGroup("RefractiveIndex").set("n", new String[]{Double.toString(NMAT[m])});
      mt.propertyGroup("RefractiveIndex").set("ki", new String[]{"0"});
      System.out.println("INFO material " + m + " (n = " + NMAT[m] + ") domains "
          + sel.get("geom1_cs" + m + "_dom").entities().length);
    }

    model.component("comp1").coordSystem().create("pml1", "PML");
    model.component("comp1").coordSystem("pml1").selection().named("pml");
    tryRun("PML spherical", () -> model.component("comp1").coordSystem("pml1").set("ScalingType", "Spherical"));

    var v = model.component("comp1").variable().create("var1");
    v.set("phs", "exp(-j*nm*ewfd.k0*(khx*x+khy*y+khz*z))");
    v.set("Ebx", "E0*(cp*px+cs*sx)*phs");
    v.set("Eby", "E0*(cp*py+cs*sy)*phs");
    v.set("Ebz", "E0*cp*pz*phs");
    v.set("Hbx", "nm/Z0_const*(khy*Ebz-khz*Eby)");
    v.set("Hby", "nm/Z0_const*(khz*Ebx-khx*Ebz)");
    v.set("Hbz", "nm/Z0_const*(khx*Eby-khy*Ebx)");
    v.set("rr", "sqrt(x^2+y^2+z^2)");
    v.set("nrx", "x/rr"); v.set("nry", "y/rr"); v.set("nrz", "z/rr");
    v.set("Stn", "0.5*real((ewfd.Ey*conj(ewfd.Hz)-ewfd.Ez*conj(ewfd.Hy))*nrx+(ewfd.Ez*conj(ewfd.Hx)-ewfd.Ex*conj(ewfd.Hz))*nry+(ewfd.Ex*conj(ewfd.Hy)-ewfd.Ey*conj(ewfd.Hx))*nrz)");
    v.set("Esx", "ewfd.Ex-Ebx"); v.set("Esy", "ewfd.Ey-Eby"); v.set("Esz", "ewfd.Ez-Ebz");
    v.set("Hsx", "ewfd.Hx-Hbx"); v.set("Hsy", "ewfd.Hy-Hby"); v.set("Hsz", "ewfd.Hz-Hbz");
    v.set("Esn", "Esx*nrx+Esy*nry+Esz*nrz");
    v.set("Hsn", "Hsx*nrx+Hsy*nry+Hsz*nrz");
    v.set("Ws", "0.25*(epsm*(abs(Esx)^2+abs(Esy)^2+abs(Esz)^2)+mu0_const*(abs(Hsx)^2+abs(Hsy)^2+abs(Hsz)^2))");
    v.set("Tsx", "0.5*real(epsm*Esx*conj(Esn)+mu0_const*Hsx*conj(Hsn))-Ws*nrx");
    v.set("Tsy", "0.5*real(epsm*Esy*conj(Esn)+mu0_const*Hsy*conj(Hsn))-Ws*nry");
    v.set("Tsz", "0.5*real(epsm*Esz*conj(Esn)+mu0_const*Hsz*conj(Hsn))-Ws*nrz");
    v.set("Ssn", "0.5*real((Esy*conj(Hsz)-Esz*conj(Hsy))*nrx+(Esz*conj(Hsx)-Esx*conj(Hsz))*nry+(Esx*conj(Hsy)-Esy*conj(Hsx))*nrz)");

    var ph = model.component("comp1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "geom1");
    ph.prop("BackgroundField").set("SolveFor", "scatteredField");
    ph.prop("BackgroundField").set("Eb", new String[]{"Ebx", "Eby", "Ebz"});
    model.component("comp1").cpl().create("intop1", "Integration");
    model.component("comp1").cpl("intop1").selection().geom("geom1", 2);
    model.component("comp1").cpl("intop1").selection().named("surf");

    MeshSequence msh = model.component("comp1").mesh().create("mesh1");
    msh.feature("size").set("custom", "on");
    msh.feature("size").set("hmax", "lda0/nm/__HHOST__");
    msh.feature("size").set("hmin", "lda0/400");
    for (int m = 0; m < NMAT.length; m++) {
      msh.create("sz" + m, "Size");
      msh.feature("sz" + m).selection().geom("geom1", 3);
      msh.feature("sz" + m).selection().named("geom1_cs" + m + "_dom");
      msh.feature("sz" + m).set("custom", "on");
      msh.feature("sz" + m).set("hmaxactive", true);
      msh.feature("sz" + m).set("hmax", "lda0/" + NMAT[m] + "/__HSOLID__");
    }
    msh.create("ftet1", "FreeTet");
    msh.run();
    System.out.println("INFO mesh elements " + msh.getNumElem());

    model.study().create("std1");
    model.study("std1").create("freq", "Frequency");
    model.study("std1").feature("freq").set("plist", "c_const/lda0");
    model.study("std1").createAutoSequences("all");
    model.result().numerical().create("gev1", "EvalGlobal");
    model.result().numerical("gev1").set("data", "dset1");

    double[] alphas = __ALPHAS__;
    for (double a : alphas) {
      if ((a == 0 || a == 180) && __PHI__ != 0) continue;     // the poles once, in the azimuth-0 job
      int[] hs = EPOL == null ? new int[]{1, -1} : (linDegenerate(a, __PHI__) ? new int[]{2, -2} : new int[]{0});
      for (int hel : hs) solveAndReport(a, __PHI__, hel);
    }
    return model;
  }
  public static void main(String[] a) throws Exception { run(); }
}
"""

TEMPLATE_HELICITIES = r"""
// Recoil over the sphere of incidence: cell __CELL__, mesh __MESH__, azimuth __PHI__ deg.
// Generated by make_comsol_cell_recoil_java.py -- see that file for the set-up.
import com.comsol.model.*;
import com.comsol.model.util.*;

public class __CLASS__ {
  static Model model;
  static final double[][] PARTS = __PARTS__;     // {type(0 block,1 cyl), a,b,c,d,e,f, mat}
  static final double[] NMAT = __NMAT__;
  static void tryRun(String what, Runnable r) {
    try { r.run(); } catch (Exception e) { System.out.println("WARN " + what + ": " + e.getMessage()); }
  }
  static double ev(String expr) {
    model.result().numerical("gev1").set("expr", new String[]{expr});
    return model.result().numerical("gev1").getReal()[0][0];
  }
  static void solveAndReport(double a, double f, int hel) {
    model.param().set("alpha", a + "[deg]");
    model.param().set("phi", f + "[deg]");
    model.param().set("hel", Integer.toString(hel));
    long t0 = System.currentTimeMillis();
    model.sol("sol1").runAll();
    double dt = (System.currentTimeMillis() - t0) / 1000.0;
    String u = "/I0*c_const*1e18";     // N per (W/m^2 / c) -> nm^2
    String p = "/I0*1e18";
    System.out.println("RESULT __CELL__/comsol/c__LAM__/__MESH__ __LAM__ " + a + " " + f + " " + hel
        + " nan nan nan " + ev("intop1(Tsx)" + u) + " " + ev("intop1(Tsy)" + u) + " " + ev("intop1(Tsz)" + u)
        + " " + ev("intop1(Ssn)" + p) + " " + ev("-intop1(Stn)" + p) + " " + dt);
  }

  public static Model run() throws Exception {
    model = ModelUtil.create("Model");
    model.param().set("lda0", "__LAM__[nm]");
    model.param().set("nm", "__HOST__");
    model.param().set("alpha", "0[deg]");
    model.param().set("phi", "0[deg]");
    model.param().set("hel", "1");
    model.param().set("E0", "1[V/m]");
    model.param().set("I0", "nm*E0^2/(2*Z0_const)");
    model.param().set("epsm", "epsilon0_const*nm^2");
    model.param().set("khx", "sin(alpha)*cos(phi)");
    model.param().set("khy", "sin(alpha)*sin(phi)");
    model.param().set("khz", "cos(alpha)");
    model.param().set("px", "cos(alpha)*cos(phi)");
    model.param().set("py", "cos(alpha)*sin(phi)");
    model.param().set("pz", "-sin(alpha)");
    model.param().set("sx", "-sin(phi)");
    model.param().set("sy", "cos(phi)");
    model.param().set("Rint", "__RINT__[nm]");
    model.param().set("Rph", "__RPHYS__[nm]");
    model.param().set("tpml", "__TPML__[nm]");

    model.component().create("comp1", true);
    GeomSequence g = model.component("comp1").geom().create("geom1", 3);
    g.lengthUnit("nm");
    for (int m = 0; m < NMAT.length; m++) g.selection().create("cs" + m, "CumulativeSelection");
    for (int i = 0; i < PARTS.length; i++) {
      double[] q = PARTS[i];
      String t = "part" + i;
      if (q[0] == 0) {
        g.create(t, "Block");
        g.feature(t).set("size", new double[]{q[4], q[5], q[6]});
        g.feature(t).set("pos", new double[]{q[1], q[2], q[3]});
      } else {
        g.create(t, "Cylinder");
        g.feature(t).set("r", q[4]);
        g.feature(t).set("h", q[5]);
        g.feature(t).set("pos", new double[]{q[1], q[2], q[3]});
      }
      g.feature(t).set("contributeto", "cs" + (int) q[7]);
    }
    g.create("sint", "Sphere");
    g.feature("sint").set("r", "Rint");
    g.create("sph", "Sphere");
    g.feature("sph").set("r", "Rph+tpml");
    g.feature("sph").set("layername", new String[]{"Layer 1"});
    g.feature("sph").setIndex("layer", "tpml", 0);
    g.run();
    System.out.println("INFO domains " + g.getNDomains() + " boundaries " + g.getNBoundaries());

    var sel = model.component("comp1").selection();
    sel.create("inph", "Ball");
    sel.get("inph").set("entitydim", 3);
    sel.get("inph").set("r", "Rph+1[nm]");
    sel.get("inph").set("condition", "inside");
    sel.create("pml", "Complement");
    sel.get("pml").set("entitydim", 3);
    sel.get("pml").set("input", new String[]{"inph"});
    sel.create("bout", "Ball");
    sel.get("bout").set("entitydim", 2);
    sel.get("bout").set("r", "Rint+1[nm]");
    sel.get("bout").set("condition", "inside");
    sel.create("bin", "Ball");
    sel.get("bin").set("entitydim", 2);
    sel.get("bin").set("r", "Rint-1[nm]");
    sel.get("bin").set("condition", "inside");
    sel.create("surf", "Difference");
    sel.get("surf").set("entitydim", 2);
    sel.get("surf").set("add", new String[]{"bout"});
    sel.get("surf").set("subtract", new String[]{"bin"});
    System.out.println("INFO pml domains " + sel.get("pml").entities().length
        + ", surface boundaries " + sel.get("surf").entities().length);

    Material host = model.component("comp1").material().create("mh", "Common");
    host.selection().all();
    host.propertyGroup().create("RefractiveIndex", "Refractive index");
    host.propertyGroup("RefractiveIndex").set("n", new String[]{"nm"});
    host.propertyGroup("RefractiveIndex").set("ki", new String[]{"0"});
    for (int m = 0; m < NMAT.length; m++) {
      Material mt = model.component("comp1").material().create("m" + m, "Common");
      mt.selection().named("geom1_cs" + m + "_dom");
      mt.propertyGroup().create("RefractiveIndex", "Refractive index");
      mt.propertyGroup("RefractiveIndex").set("n", new String[]{Double.toString(NMAT[m])});
      mt.propertyGroup("RefractiveIndex").set("ki", new String[]{"0"});
      System.out.println("INFO material " + m + " (n = " + NMAT[m] + ") domains "
          + sel.get("geom1_cs" + m + "_dom").entities().length);
    }

    model.component("comp1").coordSystem().create("pml1", "PML");
    model.component("comp1").coordSystem("pml1").selection().named("pml");
    tryRun("PML spherical", () -> model.component("comp1").coordSystem("pml1").set("ScalingType", "Spherical"));

    var v = model.component("comp1").variable().create("var1");
    v.set("phs", "exp(-j*nm*ewfd.k0*(khx*x+khy*y+khz*z))");
    v.set("Ebx", "E0/sqrt(2)*(px+j*hel*sx)*phs");
    v.set("Eby", "E0/sqrt(2)*(py+j*hel*sy)*phs");
    v.set("Ebz", "E0/sqrt(2)*pz*phs");
    v.set("Hbx", "nm/Z0_const*(khy*Ebz-khz*Eby)");
    v.set("Hby", "nm/Z0_const*(khz*Ebx-khx*Ebz)");
    v.set("Hbz", "nm/Z0_const*(khx*Eby-khy*Ebx)");
    v.set("rr", "sqrt(x^2+y^2+z^2)");
    v.set("nrx", "x/rr"); v.set("nry", "y/rr"); v.set("nrz", "z/rr");
    v.set("Stn", "0.5*real((ewfd.Ey*conj(ewfd.Hz)-ewfd.Ez*conj(ewfd.Hy))*nrx+(ewfd.Ez*conj(ewfd.Hx)-ewfd.Ex*conj(ewfd.Hz))*nry+(ewfd.Ex*conj(ewfd.Hy)-ewfd.Ey*conj(ewfd.Hx))*nrz)");
    v.set("Esx", "ewfd.Ex-Ebx"); v.set("Esy", "ewfd.Ey-Eby"); v.set("Esz", "ewfd.Ez-Ebz");
    v.set("Hsx", "ewfd.Hx-Hbx"); v.set("Hsy", "ewfd.Hy-Hby"); v.set("Hsz", "ewfd.Hz-Hbz");
    v.set("Esn", "Esx*nrx+Esy*nry+Esz*nrz");
    v.set("Hsn", "Hsx*nrx+Hsy*nry+Hsz*nrz");
    v.set("Ws", "0.25*(epsm*(abs(Esx)^2+abs(Esy)^2+abs(Esz)^2)+mu0_const*(abs(Hsx)^2+abs(Hsy)^2+abs(Hsz)^2))");
    v.set("Tsx", "0.5*real(epsm*Esx*conj(Esn)+mu0_const*Hsx*conj(Hsn))-Ws*nrx");
    v.set("Tsy", "0.5*real(epsm*Esy*conj(Esn)+mu0_const*Hsy*conj(Hsn))-Ws*nry");
    v.set("Tsz", "0.5*real(epsm*Esz*conj(Esn)+mu0_const*Hsz*conj(Hsn))-Ws*nrz");
    v.set("Ssn", "0.5*real((Esy*conj(Hsz)-Esz*conj(Hsy))*nrx+(Esz*conj(Hsx)-Esx*conj(Hsz))*nry+(Esx*conj(Hsy)-Esy*conj(Hsx))*nrz)");

    var ph = model.component("comp1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "geom1");
    ph.prop("BackgroundField").set("SolveFor", "scatteredField");
    ph.prop("BackgroundField").set("Eb", new String[]{"Ebx", "Eby", "Ebz"});
    model.component("comp1").cpl().create("intop1", "Integration");
    model.component("comp1").cpl("intop1").selection().geom("geom1", 2);
    model.component("comp1").cpl("intop1").selection().named("surf");

    MeshSequence msh = model.component("comp1").mesh().create("mesh1");
    msh.feature("size").set("custom", "on");
    msh.feature("size").set("hmax", "lda0/nm/__HHOST__");
    msh.feature("size").set("hmin", "lda0/400");
    for (int m = 0; m < NMAT.length; m++) {
      msh.create("sz" + m, "Size");
      msh.feature("sz" + m).selection().geom("geom1", 3);
      msh.feature("sz" + m).selection().named("geom1_cs" + m + "_dom");
      msh.feature("sz" + m).set("custom", "on");
      msh.feature("sz" + m).set("hmaxactive", true);
      msh.feature("sz" + m).set("hmax", "lda0/" + NMAT[m] + "/__HSOLID__");
    }
    msh.create("ftet1", "FreeTet");
    msh.run();
    System.out.println("INFO mesh elements " + msh.getNumElem());

    model.study().create("std1");
    model.study("std1").create("freq", "Frequency");
    model.study("std1").feature("freq").set("plist", "c_const/lda0");
    model.study("std1").createAutoSequences("all");
    model.result().numerical().create("gev1", "EvalGlobal");
    model.result().numerical("gev1").set("data", "dset1");

    double[] alphas = __ALPHAS__;
    for (double a : alphas) {
      if ((a == 0 || a == 180) && __PHI__ != 0) continue;     // the poles once, in the azimuth-0 job
      for (int hel : new int[]{1, -1}) solveAndReport(a, __PHI__, hel);
    }
    return model;
  }
  public static void main(String[] a) throws Exception { run(); }
}
"""


def geometry(C):
    """-> parts (Java rows, centred on the origin), bounding radius, R_int, R_phys, PML thickness [nm]."""
    parts = []
    for p in C["parts"]:
        if p[0] == "block":                    # {0, x0, y0, z0, dx, dy, dz, mat}
            parts.append([0, *p[1:7], p[7]])
        else:                                  # {1, cx, cy, z0, r, h, 0, mat}
            parts.append([1, *p[1:6], 0.0, p[6]])
    # centre the cell on the origin
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for p in C["parts"]:
        if p[0] == "block":
            a = np.array(p[1:4]); b = a + np.array(p[4:7])
        else:
            a = np.array([p[1] - p[4], p[2] - p[4], p[3]]); b = np.array([p[1] + p[4], p[2] + p[4], p[3] + p[5]])
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    c = (lo + hi) / 2
    for q in parts:
        q[1] -= c[0]; q[2] -= c[1]; q[3] -= c[2]
    rmax = float(np.linalg.norm((hi - lo) / 2))
    lam = C["lam"] / C["host"]
    rint = rmax + 0.12 * lam
    rphys = rint + 0.15 * lam
    tpml = 0.5 * lam
    return parts, rmax, rint, rphys, tpml


def write_java(outdir, cls, src):
    with open(outdir / f"{cls}.java", "w", newline="\r\n") as fh:
        fh.write(src)


def write_linear(outdir):
    names = []
    for cell in RUN_LINEAR:
        C = CELLS[cell]
        parts, rmax, rint, rphys, tpml = geometry(C)
        jpr = "new double[][][][]{}"           # no extruded polygons in these cells
        epol = "new double[]{" + ",".join(f"{v:g}" for v in C["pol"]) + "}"
        ptag = "lin" + "xyz"[int(np.argmax(np.abs(C["pol"])))]
        for mesh, (hs, hh) in C["meshes"].items():
            for phi in C["phis"]:
                al = [a for a in C["alphas"] if phi == 0 or a not in (0, 180)]
                for k in range(0, len(al), CHUNK):
                    cls = f"Cell_{cell}_{ptag}_{mesh}_p{phi}_c{k // CHUNK}"
                    src = (TEMPLATE.replace("__CLASS__", cls).replace("__CELL__", cell).replace("__MESH__", mesh)
                           .replace("/comsol/c__LAM__", f"/{ptag}/c__LAM__")
                           .replace("__PHI__", f"{phi:g}").replace("__LAM__", f"{C['lam']:g}")
                           .replace("__HOST__", f"{C['host']:g}")
                           .replace("__PARTS__", "{" + ",".join("{" + ",".join(f"{v:.4f}" for v in q) + "}" for q in parts) + "}")
                           .replace("__NMAT__", "new double[]{" + ",".join(f"{n:g}" for n in C["mats"]) + "}")
                           .replace("__PRISMS__", jpr).replace("__EPOL__", epol)
                           .replace("__RINT__", f"{rint:.1f}").replace("__RPHYS__", f"{rphys:.1f}")
                           .replace("__TPML__", f"{tpml:.1f}").replace("__HSOLID__", f"{hs:g}")
                           .replace("__HHOST__", f"{hh:g}")
                           .replace("__ALPHAS__", "new double[]{" + ",".join(f"{a:g}" for a in al[k:k + CHUNK]) + "}"))
                    write_java(outdir, cls, src)
                    names.append(cls)
        print(f"{cell}: pol {C['pol']}, bounding radius {rmax:.0f} nm, Rint {rint:.0f}, Rphys {rphys:.0f}, PML {tpml:.0f} nm")
    (outdir / "jobs_linear.txt").write_bytes(("\n".join(names) + "\n").encode())   # Unix line endings (the run script reads it)
    print(len(names), "jobs (linear polarization)")


def write_helicities(outdir):
    names = []
    for cell in RUN_HELICITIES:
        C = CELLS[cell]
        parts, rmax, rint, rphys, tpml = geometry(C)
        for mesh, (hs, hh) in C["meshes"].items():
            for phi in C["phis"]:
                cls = f"Cell_{cell}_{mesh}_p{phi}"
                src = (TEMPLATE_HELICITIES.replace("__CLASS__", cls).replace("__CELL__", cell).replace("__MESH__", mesh)
                       .replace("__PHI__", f"{phi:g}").replace("__LAM__", f"{C['lam']:g}")
                       .replace("__HOST__", f"{C['host']:g}")
                       .replace("__PARTS__", "{" + ",".join("{" + ",".join(f"{v:.4f}" for v in q) + "}" for q in parts) + "}")
                       .replace("__NMAT__", "new double[]{" + ",".join(f"{n:g}" for n in C["mats"]) + "}")
                       .replace("__RINT__", f"{rint:.1f}").replace("__RPHYS__", f"{rphys:.1f}")
                       .replace("__TPML__", f"{tpml:.1f}").replace("__HSOLID__", f"{hs:g}")
                       .replace("__HHOST__", f"{hh:g}")
                       .replace("__ALPHAS__", "new double[]{" + ",".join(f"{a:g}" for a in C["alphas"]) + "}"))
                write_java(outdir, cls, src)
                names.append(cls)
        print(f"{cell}: bounding radius {rmax:.0f} nm, Rint {rint:.0f}, Rphys {rphys:.0f}, PML {tpml:.0f} nm")
    (outdir / "jobs_helicities.txt").write_bytes(("\n".join(names) + "\n").encode())
    print(len(names), "jobs (two helicities)")


def main():
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTDIR
    outdir.mkdir(parents=True, exist_ok=True)
    write_linear(outdir)
    write_helicities(outdir)


if __name__ == "__main__":
    main()
