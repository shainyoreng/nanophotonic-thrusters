// Independent cross-check of the dipole response of the thruster (Supplementary Note 1), COMSOL Multiphysics Java API.
// Si disk (R = 165.5 nm, h = 205 nm, n = 3.5518 + 8.34258e-5 i at 1064 nm), axis along z, in vacuum; three-dimensional
// frequency-domain model, scattered-field formulation, spherical PML. For three plane waves (k along z with E along x;
// k along x with E along z; k along x with E along y) and two meshes it prints the scattering and absorption cross
// sections and the exact electric and magnetic dipole moments of the induced polarization (spherical-Bessel-weighted
// integrals, origin at the disk centre; "naive" = long-wavelength integrals, not used). COMSOL uses exp(+j omega t).
// The printed "RESULT" lines are Data/comsol/polarizability_retrieval_results.txt.
// Run in batch mode:  comsol batch -inputfile PolRetrieval.class   (after  comsol compile PolRetrieval.java)
import com.comsol.model.*;
import com.comsol.model.util.*;

public class PolRetrieval {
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
    model.label("h205d331_polarizability_retrieval.mph");

    model.param().set("lda0", "1064[nm]");
    model.param().set("Rd", "165.5[nm]");
    model.param().set("hd", "205[nm]");
    model.param().set("theta", "0[deg]");
    model.param().set("kx", "0"); model.param().set("ky", "0"); model.param().set("kz", "1");
    model.param().set("ex", "1"); model.param().set("ey", "0"); model.param().set("ez", "0");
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
    model.component("comp1").physics("ewfd").prop("BackgroundField").set("Eb", new String[]{
        "E0*ex*exp(-j*ewfd.k0*(kx*x+ky*y+kz*z))", "E0*ey*exp(-j*ewfd.k0*(kx*x+ky*y+kz*z))", "E0*ez*exp(-j*ewfd.k0*(kx*x+ky*y+kz*z))"});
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
      {"kr", "ewfd.k0*rr"},
      {"sj0", "if(kr<0.05, 1-kr^2/6+kr^4/120, sin(kr)/kr)"},
      {"sj1x", "if(kr<0.05, 1/3-kr^2/30+kr^4/840, (sin(kr)/kr^2-cos(kr)/kr)/kr)"},
      {"sj2x2", "if(kr<0.05, 1/15-kr^2/210+kr^4/7560, ((3/kr^2-1)*sin(kr)/kr-3*cos(kr)/kr^2)/kr^2)"},
      {"rP", "x*ewfd.Px+y*ewfd.Py+z*ewfd.Pz"},
      {"Tz", "0.5*real(epsilon0_const*ewfd.Ez*conj(En)+mu0_const*ewfd.Hz*conj(Hn))-Wem*nrz"}
    };
    for (String[] v : vars) model.component("comp1").variable("var1").set(v[0], v[1]);

    model.component("comp1").mesh().create("mesh1");
    model.component("comp1").mesh("mesh1").autoMeshSize(2);

    model.study().create("std1");
    model.study("std1").create("freq", "Frequency");
    model.study("std1").feature("freq").set("plist", "c_const/lda0");

    String[] cs = {"x", "y", "z"};
    java.util.List<String[]> out = new java.util.ArrayList<>();
    out.add(new String[]{"sig_sca", "intop1(nrx*ewfd.relPoavx+nry*ewfd.relPoavy+nrz*ewfd.relPoavz)/I0"});
    out.add(new String[]{"sig_abs", "intop2(ewfd.Qh)/I0"});
    out.add(new String[]{"Fz", "intop1(Tz)"});
    String[] rc = {"x", "y", "z"};
    for (int a = 0; a < 3; a++) {
      String c = cs[a], r = rc[a];
      String pex = "intop2(ewfd.P" + c + "*sj0+(ewfd.k0^2/2)*(3*rP*" + r + "-rr^2*ewfd.P" + c + ")*sj2x2)";
      String pnv = "intop2(ewfd.P" + c + ")";
      String b1 = rc[(a + 1) % 3], b2 = rc[(a + 2) % 3];
      String cross = "(" + b1 + "*ewfd.P" + b2 + "-" + b2 + "*ewfd.P" + b1 + ")";
      String mex = "1.5*intop2(j*ewfd.omega*" + cross + "*sj1x)";
      String mnv = "0.5*intop2(j*ewfd.omega*" + cross + ")";
      String[][] q = {{"p" + c, pex}, {"pnaive" + c, pnv}, {"m" + c, mex}, {"mnaive" + c, mnv}};
      for (String[] e : q) {
        out.add(new String[]{e[0] + "_re", "real(" + e[1] + ")"});
        out.add(new String[]{e[0] + "_im", "imag(" + e[1] + ")"});
      }
    }
    // incidence cases: name, k-direction, E-direction
    String[][] cases = {
      {"kz_Ex", "0", "0", "1", "1", "0", "0"},
      {"kx_Ez", "1", "0", "0", "0", "0", "1"},
      {"kx_Ey", "1", "0", "0", "0", "1", "0"}};
    boolean first = true;
    for (int ms : new int[]{2, 1}) {
      model.component("comp1").mesh("mesh1").autoMeshSize(ms);
      model.component("comp1").mesh("mesh1").run();
      for (String[] cse : cases) {
        model.param().set("kx", cse[1]); model.param().set("ky", cse[2]); model.param().set("kz", cse[3]);
        model.param().set("ex", cse[4]); model.param().set("ey", cse[5]); model.param().set("ez", cse[6]);
        long t0 = System.currentTimeMillis();
        model.study("std1").run();
        if (first) {
          model.result().numerical().create("gev1", "EvalGlobal");
          model.result().numerical("gev1").set("data", "dset1");
          first = false;
        }
        String tag = "mesh=" + ms + " case=" + cse[0];
        System.out.println("RESULT " + tag + " nelem " + model.component("comp1").mesh("mesh1").getNumElem());
        System.out.println("RESULT " + tag + " solve_s " + (System.currentTimeMillis() - t0) / 1000.0);
        for (String[] o : out) eval(tag, o[0], o[1]);
      }
    }
    tryRun("save", () -> {
      try { model.save("h205d331_polarizability_retrieval.mph"); }
      catch (java.io.IOException e) { throw new RuntimeException(e); }
    });
    return model;
  }

  public static void main(String[] args) { run(); }
}
