"""Keeps, from the output of patch_source_split.py --patch l50r10 -0.5 10, only the maps of the light
that reaches the patch of Fig. 4c from far away, as float32 -- the one small file that is carried on.
Step 2 of the data pipeline of Supplementary Note 5; run once per incident polarization
(run_source_split.sh), in the directory that holds the per-polarization output directory.

  --um RHO   (used for the paper, RHO = 40) the maps for a FIXED cutoff of RHO um, one of the split's
             "far<rho>" groups, read from <FIG4R50_OUT>/source_split_l50r10.npz and written to
             <FIG4R50_OUT>/far<RHO>um_share_l50r10.npz
  (default)  the maps for the cutoffs of n lattice constants ("far<n>d"), from the _small file, written
             to <FIG4R50_OUT>/far_nd_share_l50r10.npz (not used in the paper)

Two measures per cutoff: the intensity share "ishare" (|E_far|^2 / (|E_far|^2 + |E_near|^2), E . e only,
the beam not counted) and the energy fraction "fen" (Re(E_far . conj E_tot) / |E_tot|^2 over whole
vectors, summed over the patch, the beam one of the sources; additive, not clipped), with its
per-thruster mean "fenm" and its rescattered-only version "fens". Checks that the patch is that of
Fig. 4c (the same thrusters at every lattice constant as in reduce_scan.py's patch.npz) and prints a summary.

Reads   <FIG4R50_OUT>/source_split_l50r10.npz (or ..._small.npz), <FIG4R50_OUT>/patch.npz
Writes  <FIG4R50_OUT>/far<RHO>um_share_l50r10.npz (or far_nd_share_l50r10.npz)
Run     FIG4R50_OUT=<per-polarization output dir> python3 extract_far_share.py --um 40      (--test: the test file;
        without FIG4R50_OUT: fig4r50_out_unpolcorr_fa0, the folder run_source_split.sh uses for E along x)
Needs   numpy
"""
import os
import sys
import numpy as np

tag = "_test" if "--test" in sys.argv[1:] else ""
# the output directory of reduce_scan.py / patch_source_split.py for one polarization; run_source_split.sh
# sets it (fig4r50_out_unpolcorr_fa0, ..._fa90); the default is its folder of the polarization E along x
OUT = os.environ.get("FIG4R50_OUT", "fig4r50_out_unpolcorr_fa0")
# --um RHO: instead, the map for a FIXED cutoff of RHO um (the same at every spacing; one of the split's
# "far<rho>" groups), read from the full output, written to <FIG4R50_OUT>/far<RHO>um_share_l50r10[_test].npz
if "--um" in sys.argv[1:]:
    rho = sys.argv[sys.argv.index("--um") + 1]
    z = np.load(f"{OUT}/source_split_l50r10{tag}.npz")
    if not tag:
        p = np.load(f"{OUT}/patch.npz")
        assert np.array_equal(z["n_patch"], p["l50r10_n"]), "not the thrusters of the patch of Fig. 4c"
    out = {k: z[k] for k in ("spacings_um", "tilts_deg", "n_patch", "check_A", "patch")}
    out["rho_um"] = np.array(float(rho))
    for q in ("ishare", "fen", "fenm", "fens"):
        out[f"{q}_far{rho}"] = z[f"{q}_far{rho}"].astype(np.float32)
    out[f"nsrc_far{rho}"] = z[f"nsrc_far{rho}"]
    np.savez(f"{OUT}/far{rho}um_share_l50r10{tag}.npz", **out)
    s = 100 * z[f"ishare_far{rho}"]
    print(f"> {rho} um: {len(z['spacings_um'])} spacings, split exact to {float(z['check_A'].max()):.1e}; "
          f"ishare median {np.median(s):.1f}%, range {s.min():.2f} .. {s.max():.1f}%; sources beyond, per "
          f"patch disk: {z[f'nsrc_far{rho}'].min():.0f}-{z[f'nsrc_far{rho}'].max():.0f}")
    sys.exit()
z = np.load(f"{OUT}/source_split_l50r10{tag}_small.npz")
ns = sorted(int(k[len("ishare_far"):-1]) for k in z.files if k.startswith("ishare_far") and k.endswith("d"))
if not tag:
    p = np.load(f"{OUT}/patch.npz")
    assert np.array_equal(z["n_patch"], p["l50r10_n"]), "not the thrusters of the patch of Fig. 4c"
out = {"spacings_um": z["spacings_um"], "tilts_deg": z["tilts_deg"], "n_patch": z["n_patch"],
       "check_A": z["check_A"], "patch": z["patch"], "n_spacings": np.array(ns)}
for k in ("fen_beam", "fenm_beam", "u_min", "check_vec", "check_fen"):
    out[k] = z[k].astype(np.float32) if z[k].ndim > 1 else z[k]
for n in ns:
    for q in ("ishare", "fen", "fenm", "fens"):
        out[f"{q}_far{n}d"] = z[f"{q}_far{n}d"].astype(np.float32)
    out[f"nsrc_far{n}d"] = z[f"nsrc_far{n}d"]
np.savez(f"{OUT}/far_nd_share_l50r10{tag}.npz", **out)
print(f"{len(z['spacings_um'])} spacings; split exact to {float(z['check_A'].max()):.1e}, whole vectors "
      f"{float(z['check_vec'].max()):.1e}, energy fractions add to 1 within {float(z['check_fen'].max()):.1e}; "
      f"smallest |E|^2/|E_inc|^2 on the patch {float(z['u_min'].min()):.2e}")
print(f"  beam: fen median {100 * np.median(z['fen_beam']):6.1f}%, range "
      f"{100 * z['fen_beam'].min():6.1f} .. {100 * z['fen_beam'].max():6.1f}%")
for n in ns:
    s, f = 100 * z[f"ishare_far{n}d"], 100 * z[f"fen_far{n}d"]
    print(f"  >= {n:2d} d: ishare median {np.median(s):5.1f}%;  fen median {np.median(f):6.1f}%, range "
          f"{f.min():7.1f} .. {f.max():6.1f}%;  sources beyond, per patch disk: "
          f"{z[f'nsrc_far{n}d'].min():.0f}-{z[f'nsrc_far{n}d'].max():.0f}")
