#!/bin/sh
# Launcher of the four time-domain runs of sails 1 and 4 (Fig. 3d), as run on the compute server.
# The runs are written to $LIGHTSAIL_DATA_DIR/sails1_4/out (default: ./lightsail_data/sails1_4/out);
# start it detached, e.g.  setsid nohup sh run_sails1_4.sh &
HERE=$(cd "$(dirname "$0")" && pwd)
RUN_DIR=${LIGHTSAIL_DATA_DIR:-$PWD/lightsail_data}/sails1_4
mkdir -p "$RUN_DIR" && cd "$RUN_DIR" || exit 1
echo START > run.status
RUN_THREADS=64 python3 "$HERE/run_time_domain.py" "$HERE/../Data/run_configs_sails1_4.json" out > driver.log 2>&1 && echo DONE >> run.status || echo FAILED >> run.status
