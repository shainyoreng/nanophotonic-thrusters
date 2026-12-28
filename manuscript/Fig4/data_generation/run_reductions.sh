#!/bin/sh
# Step 2 of the Fig. 4 data pipeline: reduce the per-thruster files of the coupled scan to the patch-field
# maps and the push-change maps (reduce_scan.py), once per polarization, the two in parallel
# (32 processes each, a few minutes). Output: $LIGHTSAIL_DATA_DIR/fig4r50_out_unpolcorr_fa{0,90}/.
#   LIGHTSAIL_DATA_DIR=<dir> sh run_reductions.sh
: "${LIGHTSAIL_DATA_DIR:?set LIGHTSAIL_DATA_DIR to the directory that holds the scan output}"
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$LIGHTSAIL_DATA_DIR" || exit 1
echo START > run_reductions.status
B=$LIGHTSAIL_DATA_DIR/h205d331/percell_unpol_corr_R50um_w300um_theta30
post() {
  a=$1; O=fig4r50_out_unpolcorr_fa$a
  export FIG4R50_DIR=$B/fa$a FIG4R50_SAILS=2.09,2.12
  python3 "$HERE/reduce_scan.py" $O > run_reductions_fa$a.log 2>&1 || return 1
  echo "fa$a done" >> run_reductions.status
}
post 0 & p0=$!
post 90 & p90=$!
wait $p0 && wait $p90 && echo DONE >> run_reductions.status || echo FAILED >> run_reductions.status
