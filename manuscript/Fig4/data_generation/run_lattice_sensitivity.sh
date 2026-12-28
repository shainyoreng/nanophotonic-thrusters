#!/bin/sh
# Step 4 of the Fig. 4 data pipeline: the exact sensitivity to the lattice constant (lattice_sensitivity.py)
# for the eight cases (lattice constant [um], sail tilt [deg]) of merge_lattice_sensitivity.py, each with
# the fixed-set central differences at +-5 and +-2.5 nm; one file dsens_<d>_b<beta>.npz and one log per
# case in $LIGHTSAIL_DATA_DIR (each case: two polarizations, about 1 min on 32 threads).
#   LIGHTSAIL_DATA_DIR=<dir> sh run_lattice_sensitivity.sh
: "${LIGHTSAIL_DATA_DIR:?set LIGHTSAIL_DATA_DIR to the directory that holds the scan output}"
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$LIGHTSAIL_DATA_DIR" || exit 1
export OMP_NUM_THREADS=32
while read -r d b; do
  python3 "$HERE/lattice_sensitivity.py" "dsens_${d}_b${b}.npz" "[[$d,$b]]" 0.005,0.0025 > "dsens_${d}_b${b}.log" 2>&1 || exit 1
done <<CASES
2.0 -3.65
2.0 3.65
2.25 0
2.2875 11.55
2.34 -5.2
2.34 5.2
2.3825 -6.15
2.3825 6.15
CASES
