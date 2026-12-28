#!/bin/sh
# Launcher of the four time-domain runs of sails 2 and 3 (Fig. 3d), as run on the compute server.
# The runs are written to $LIGHTSAIL_DATA_DIR/sails2_3/out (default: ./lightsail_data/sails2_3/out);
# start it detached, e.g.  setsid nohup sh run_sails2_3.sh &
HERE=$(cd "$(dirname "$0")" && pwd)
RUN_DIR=${LIGHTSAIL_DATA_DIR:-$PWD/lightsail_data}/sails2_3
mkdir -p "$RUN_DIR" && cd "$RUN_DIR" || exit 1
RUN_THREADS=64 python3 "$HERE/run_time_domain.py" "$HERE/../Data/run_configs_sails2_3.json" "$RUN_DIR/out" > run.log 2>&1
