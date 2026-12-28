#!/bin/sh
# Step 1a of the Fig. 4 data pipeline: the coupled whole-sail tilt scan (run_tilt_scan.py), both
# polarizations; about 2 h with 16 workers x 20 threads, about 47 GB of per-thruster files.
# Log and status go to $LIGHTSAIL_DATA_DIR. To run detached from the terminal:
#   LIGHTSAIL_DATA_DIR=<dir> setsid nohup sh run_scan_coupled.sh > /dev/null 2>&1 &
: "${LIGHTSAIL_DATA_DIR:?set LIGHTSAIL_DATA_DIR to the directory that receives the scan output}"
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$LIGHTSAIL_DATA_DIR" || exit 1
echo START > run_scan_coupled.status
python3 "$HERE/run_tilt_scan.py" > run_scan_coupled.log 2>&1 && echo DONE >> run_scan_coupled.status || echo FAILED >> run_scan_coupled.status
