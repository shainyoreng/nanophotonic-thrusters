#!/bin/sh
# Steps 1 and 2 of the data pipeline of Supplementary Note 5: split the rescattered field at the thrusters
# of the patch by source (patch_source_split.py) and keep the maps of the light from more than 40 um away
# (extract_far_share.py), once per polarization, the two in parallel (16 processes x 4 threads each).
# Needs the per-thruster files of the coupled scan of Fig. 4 and the output of its reduction step
# (../../Fig4/data_generation/run_scan_coupled.sh, run_reductions.sh) in $LIGHTSAIL_DATA_DIR.
# Output: $LIGHTSAIL_DATA_DIR/fig4r50_out_unpolcorr_fa{0,90}/far40um_share_l50r10.npz.
#   LIGHTSAIL_DATA_DIR=<dir> sh run_source_split.sh
: "${LIGHTSAIL_DATA_DIR:?set LIGHTSAIL_DATA_DIR to the directory that holds the scan output}"
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$LIGHTSAIL_DATA_DIR" || exit 1
echo START > run_source_split.status
B=$LIGHTSAIL_DATA_DIR/h205d331/percell_unpol_corr_R50um_w300um_theta30
post() {
  a=$1; O=fig4r50_out_unpolcorr_fa$a
  export FIG4R50_DIR=$B/fa$a FIG4R50_OUT=$O
  python3 "$HERE/patch_source_split.py" --patch l50r10 -0.5 10 $O > run_source_split_fa$a.log 2>&1 || return 1
  python3 "$HERE/extract_far_share.py" --um 40 > run_far_share_fa$a.log 2>&1 || return 1
  echo "fa$a done" >> run_source_split.status
}
post 0 & p0=$!
post 90 & p90=$!
wait $p0 && wait $p90 && echo DONE >> run_source_split.status || echo FAILED >> run_source_split.status
