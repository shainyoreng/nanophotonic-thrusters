#!/bin/sh
# Step 1b of the Fig. 4 data pipeline: the same scan without coupling between the thrusters
# (run_tilt_scan.py --unc; sums only, about 1 min with 32 workers x 2 threads).
#   LIGHTSAIL_DATA_DIR=<dir> sh run_scan_uncoupled.sh
: "${LIGHTSAIL_DATA_DIR:?set LIGHTSAIL_DATA_DIR to the directory that receives the scan output}"
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$LIGHTSAIL_DATA_DIR" || exit 1
echo START > run_scan_uncoupled.status
python3 "$HERE/run_tilt_scan.py" --unc > run_scan_uncoupled.log 2>&1 && echo DONE >> run_scan_uncoupled.status || echo FAILED >> run_scan_uncoupled.status
