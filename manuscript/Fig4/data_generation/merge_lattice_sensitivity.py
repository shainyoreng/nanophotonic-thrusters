"""Merge the per-case files of lattice_sensitivity.py into the one file Fig. 4d reads,
Data/fig4r50_dsens_unpolcorr_theta30.npz. Step 5 of the data pipeline (../README.md).

The merged file is the union of the per-case files' arrays (names unchanged: d<d>_fa<a>_pos and
d<d>_fa<a>_b<beta>_{sE, dsE, p, dp, p_resid, fd<h>nm}), with `cases` the sorted list of all
(d [um], beta [deg]) pairs and `angles`, `fd_steps_um` as in every per-case file. Two cases at the same
lattice constant share their thruster positions (d<d>_fa<a>_pos), which must agree.

Reads   <in_dir>/dsens_<d>_b<beta>.npz for the eight CASES (written by run_lattice_sensitivity.sh)
Writes  <out.npz> (default ../Data/fig4r50_dsens_unpolcorr_theta30.npz); with --compare nothing is
        written and every array is compared, bit for bit, with those of the existing <out.npz>
Run     python merge_lattice_sensitivity.py <in_dir> [<out.npz>] [--compare]
Needs   numpy
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "Data" / "fig4r50_dsens_unpolcorr_theta30.npz"
# (lattice constant [um], sail tilt [deg]), written as in the per-case file names: on the (-2, 0) and
# (2, 0) Rayleigh anomalies and away from them; Fig. 4d draws six of them (plot_fig4.BU_ON, BU_OFF)
CASES = (("2.0", "-3.65"), ("2.0", "3.65"), ("2.25", "0"), ("2.2875", "11.55"), ("2.34", "-5.2"),
         ("2.34", "5.2"), ("2.3825", "-6.15"), ("2.3825", "6.15"))
SHARED = ("angles", "fd_steps_um")


def merge(in_dir: Path) -> dict:
    out, cases = {}, []
    for d, b in CASES:
        with np.load(in_dir / f"dsens_{d}_b{b}.npz", allow_pickle=False) as z:
            cases += [tuple(c) for c in z["cases"].tolist()]
            for k in z.files:
                if k == "cases":
                    continue
                v = z[k]
                if k in out and (k in SHARED or k.endswith("_pos")):
                    if not np.array_equal(out[k], v):
                        raise ValueError(f"{k} differs between the per-case files")
                    continue
                if k in out:
                    raise ValueError(f"{k} occurs in two per-case files")
                out[k] = v
    if sorted(cases) != sorted((float(d), float(b)) for d, b in CASES):
        raise ValueError(f"the files hold other cases: {sorted(cases)}")
    out["cases"] = np.array(sorted(cases))
    return out


def compare(new: dict, path: Path) -> bool:
    with np.load(path, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
    same = set(old) == set(new)
    for k in sorted(set(old) & set(new)):
        a, b = old[k], new[k]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            print("differs:", k)
            same = False
    for k in sorted(set(old) ^ set(new)):
        print("only in", "the existing file:" if k in old else "the merge:", k)
    print(f"{path.name}: {len(new)} arrays merged, {len(old)} in the existing file -- "
          + ("all bit-identical" if same else "NOT identical"))
    return same


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit("usage: python merge_lattice_sensitivity.py <in_dir> [<out.npz>] [--compare]")
    out_path = Path(args[1]) if len(args) > 1 else OUT
    merged = merge(Path(args[0]))
    if "--compare" in sys.argv:
        sys.exit(0 if compare(merged, out_path) else 1)
    np.savez(out_path, **merged)
    print(f"wrote {out_path.name}: {len(CASES)} cases, {len(merged)} arrays")
