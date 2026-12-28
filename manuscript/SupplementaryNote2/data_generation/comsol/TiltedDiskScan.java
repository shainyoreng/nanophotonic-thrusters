// Independent cross-check of the force on one thruster (Supplementary Note 2), COMSOL Multiphysics Java API.
// Si disk (R = 165.5 nm, h = 205 nm, n = 3.5518 + 8.34258e-5 i at 1064 nm) tilted by theta about y, plane wave along +z,
// three-dimensional frequency-domain model, scattered-field formulation, spherical PML. Prints the Maxwell-stress-tensor
// force on a sphere of radius 500 nm, the scattering and absorption cross sections and the long-wavelength dipole
// integrals for theta = 15, 45, 60, 75, 90 deg with the mesh and domain of TiltedDiskFine.java and polarization along x (pol=0) and y (pol=90).
// E0 = 1 V/m. COMSOL uses exp(+j omega t).
// The printed "RESULT" lines are Data/comsol/tilted_disk_scan_results.txt.
// Run in batch mode:  comsol batch -inputfile TiltedDiskScan.class   (after  comsol compile TiltedDiskScan.java)
import com.comsol.model.*;
import com.comsol.model.util.*;

public class TiltedDiskScan {
  static Model model;

  static void tryRun(String what, Runnable r) {
    try { r.run(); } catch (Exception e) { System.out.println("WARN " + what + ": " + e.getMessage()); }
  }

  static void eval(String tag, String name, String expr) {
    try {
      model.result().numerical("gev1").set("expr", new String[]{expr});
      double v = model.result().numerical("gev1").getReal()[0][0];
      System.out.println("RESULT " + tag + " " + name + " " + v);
    } catch (Exception e) {
      System.out.println("WARN eval " + name + ": " + e.getMessage());
    }
  }

  public static Model run() {
    model = ModelUtil.create("Model");
    model.label("h205d331_tilted_disk.mph");

    model.param().set("lda0", "1064[nm]");
    model.param().set("Rd", "165.5[nm]");
    model.param().set("hd", "205[nm]");
    model.param().set("theta", "30[deg]");
    model.param().set("pol", "0[deg]");
    model.param().set("E0", "1[V/m]");
    model.param().set("I0", "E0^2/(2*Z0_const)");
    model.param().set("r_air", "900[nm]");
    model.param().set("t_pml", "300[nm]");
    model.param().set("r_int", "500[nm]");
    model.param().set("n_si", "3.5518");
    model.param().set("k_si", "8.34258e-5");

    model.component().create("comp1", true);
    GeomSequence g = model.component("comp1").geom().create("geom1", 3);
    g.lengthUnit("nm");
    g.create("cyl1", "Cylinder");
    g.feature("cyl1").set("r", "Rd");
    g.feature("cyl1").set("h", "hd");
    g.feature("cyl1").set("pos", new String[]{"0", "0", "-hd/2"});
    g.create("rot1", "Rotate");
    g.feature("rot1").selection("input").set("cyl1");
    g.feature("rot1").set("rot", "theta");
    g.feature("rot1").set("axistype", "y");
    g.feature("rot1").set("pos", new String[]{"0", "0", "0"});
    g.feature("rot1").set("selresult", true);
    g.feature("rot1").set("selresultshow", "all");
    g.create("sph2", "Sphere");
    g.feature("sph2").set("r", "r_int");
    g.feature("sph2").set("selresult", true);
    g.feature("sph2").set("selresultshow", "all");
    g.create("sph1", "Sphere");
    g.feature("sph1").set("r", "r_air+t_pml");
    g.feature("sph1").set("layername", new String[]{"Layer 1"});
    g.feature("sph1").setIndex("layer", "t_pml", 0);
    g.run();
    System.out.println("INFO selections: " + String.join(",", model.component("comp1").selection().tags()));

    model.component("comp1").selection().create("ballin", "Ball");
    model.component("comp1").selection("ballin").set("entitydim", 3);
    model.component("comp1").selection("ballin").set("r", "r_air*1.001");
    model.component("comp1").selection("ballin").set("condition", "inside");
    model.component("comp1").selection().create("pmlsel", "Complement");
    model.component("comp1").selection("pmlsel").set("entitydim", 3);
    model.component("comp1").selection("pmlsel").set("input", new String[]{"ballin"});
    model.component("comp1").selection().create("airsel", "Difference");
    model.component("comp1").selection("airsel").set("entitydim", 3);
    model.component("comp1").selection("airsel").set("add", new String[]{"ballin"});
    model.component("comp1").selection("airsel").set("subtract", new String[]{"geom1_rot1_dom"});

    Material air = model.component("comp1").material().create("mat1", "Common");
    air.label("Air");
    air.selection().all();
    air.propertyGroup().create("RefractiveIndex", "Refractive index");
    air.propertyGroup("RefractiveIndex").set("n", new String[]{"1"});
    air.propertyGroup("RefractiveIndex").set("ki", new String[]{"0"});
    Material si = model.component("comp1").material().create("mat2", "Common");
    si.label("Si (Green 2008, at 1064 nm)");
    si.selection().named("geom1_rot1_dom");
    si.propertyGroup().create("RefractiveIndex", "Refractive index");
    si.propertyGroup("RefractiveIndex").set("n", new String[]{"n_si"});
    si.propertyGroup("RefractiveIndex").set("ki", new String[]{"k_si"});

    model.component("comp1").coordSystem().create("pml1", "PML");
    model.component("comp1").coordSystem("pml1").selection().named("pmlsel");
    tryRun("PML spherical", () -> model.component("comp1").coordSystem("pml1").set("ScalingType", "Spherical"));

    model.component("comp1").physics().create("ewfd", "ElectromagneticWavesFrequencyDomain", "geom1");
    model.component("comp1").physics("ewfd").prop("BackgroundField").set("SolveFor", "scatteredField");
    {
      var bf = model.component("comp1").physics("ewfd").prop("BackgroundField");
      for (String k : bf.properties()) {
        String v; try { v = bf.getString(k); } catch (Exception e) { v = "(non-string)"; }
        System.out.println("INFO BackgroundField." + k + " = " + v);
      }
    }
    model.component("comp1").physics("ewfd").prop("BackgroundField").set("Eb", new String[]{
        "E0*cos(pol)*exp(-j*ewfd.k0*z)", "E0*sin(pol)*exp(-j*ewfd.k0*z)", "0"});
    tryRun("far field", () -> {
      model.component("comp1").physics("ewfd").create("ffd1", "FarFieldDomain", 3);
      model.component("comp1").physics("ewfd").feature("ffd1").selection().named("airsel");
      model.component("comp1").physics("ewfd").feature("ffd1").feature("ffc1").selection().named("geom1_sph2_bnd");
    });

    model.component("comp1").cpl().create("intop1", "Integration");
    model.component("comp1").cpl("intop1").selection().geom("geom1", 2);
    model.component("comp1").cpl("intop1").selection().named("geom1_sph2_bnd");
    model.component("comp1").cpl().create("intop2", "Integration");
    model.component("comp1").cpl("intop2").selection().geom("geom1", 3);
    model.component("comp1").cpl("intop2").selection().named("geom1_rot1_dom");

    model.component("comp1").variable().create("var1");
    String[][] vars = {
      {"rr", "sqrt(x^2+y^2+z^2)"},
      {"nrx", "x/rr"}, {"nry", "y/rr"}, {"nrz", "z/rr"},
      {"En", "ewfd.Ex*nrx+ewfd.Ey*nry+ewfd.Ez*nrz"},
      {"Hn", "ewfd.Hx*nrx+ewfd.Hy*nry+ewfd.Hz*nrz"},
      {"Wem", "0.25*(epsilon0_const*ewfd.normE^2+mu0_const*ewfd.normH^2)"},
      {"Tx", "0.5*real(epsilon0_const*ewfd.Ex*conj(En)+mu0_const*ewfd.Hx*conj(Hn))-Wem*nrx"},
      {"Ty", "0.5*real(epsilon0_const*ewfd.Ey*conj(En)+mu0_const*ewfd.Hy*conj(Hn))-Wem*nry"},
      {"Tz", "0.5*real(epsilon0_const*ewfd.Ez*conj(En)+mu0_const*ewfd.Hz*conj(Hn))-Wem*nrz"}
    };
    for (String[] v : vars) model.component("comp1").variable("var1").set(v[0], v[1]);

    model.component("comp1").mesh().create("mesh1");
    model.component("comp1").mesh("mesh1").autoMeshSize(1);

    model.study().create("std1");
    model.study("std1").create("freq", "Frequency");
    model.study("std1").feature("freq").set("plist", "c_const/lda0");

    String[][] out = {
      {"Fx", "intop1(Tx)"}, {"Fy", "intop1(Ty)"}, {"Fz", "intop1(Tz)"},
      {"sig_abs", "intop2(ewfd.Qh)/I0"},
      {"sig_sca", "intop1(nrx*ewfd.relPoavx+nry*ewfd.relPoavy+nrz*ewfd.relPoavz)/I0"},
      {"px_re", "real(intop2(ewfd.Px))"}, {"px_im", "imag(intop2(ewfd.Px))"},
      {"py_re", "real(intop2(ewfd.Py))"}, {"py_im", "imag(intop2(ewfd.Py))"},
      {"pz_re", "real(intop2(ewfd.Pz))"}, {"pz_im", "imag(intop2(ewfd.Pz))"},
      {"mx_re", "real(0.5*intop2(j*ewfd.omega*(y*ewfd.Pz-z*ewfd.Py)))"},
      {"mx_im", "imag(0.5*intop2(j*ewfd.omega*(y*ewfd.Pz-z*ewfd.Py)))"},
      {"my_re", "real(0.5*intop2(j*ewfd.omega*(z*ewfd.Px-x*ewfd.Pz)))"},
      {"my_im", "imag(0.5*intop2(j*ewfd.omega*(z*ewfd.Px-x*ewfd.Pz)))"},
      {"mz_re", "real(0.5*intop2(j*ewfd.omega*(x*ewfd.Py-y*ewfd.Px)))"},
      {"mz_im", "imag(0.5*intop2(j*ewfd.omega*(x*ewfd.Py-y*ewfd.Px)))"}
    };

    int[] thetas = {15, 45, 60, 75, 90};
    int[] pols = {90, 0};
    boolean first = true;
    for (int t : thetas) {
      for (int p : pols) {
        model.param().set("theta", t + "[deg]");
        model.param().set("pol", p + "[deg]");
        model.component("comp1").geom("geom1").run();
        model.component("comp1").mesh("mesh1").run();
        long t0 = System.currentTimeMillis();
        model.study("std1").run();
        if (first) {
          model.result().numerical().create("gev1", "EvalGlobal");
          model.result().numerical("gev1").set("data", "dset1");
          first = false;
        }
        String tag = "theta=" + t + " pol=" + p;
        System.out.println("RESULT " + tag + " nelem " + model.component("comp1").mesh("mesh1").getNumElem());
        System.out.println("RESULT " + tag + " solve_s " + (System.currentTimeMillis() - t0) / 1000.0);
        for (String[] o : out) eval(tag, o[0], o[1]);
      }
    }
    tryRun("save", () -> {
      try { model.save("h205d331_tilted_disk_scan.mph"); }
      catch (java.io.IOException e) { throw new RuntimeException(e); }
    });
    return model;
  }

  public static void main(String[] args) { run(); }
}
