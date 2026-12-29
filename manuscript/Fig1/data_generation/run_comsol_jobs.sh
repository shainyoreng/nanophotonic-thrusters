#!/bin/bash
# Compile and run the COMSOL batch jobs of one job list, several side by side, and collect their RESULT lines.
#
#   usage:  run_comsol_jobs.sh JOBLIST CORES_PER_JOB JOBS_AT_ONCE
#   run it in the folder that holds the Java sources written by make_comsol_cell_recoil_java.py,
#   make_comsol_microdrone_motor_java.py or make_comsol_nanorod_pair_java.py.  As run for the manuscript (two 160-core processors):
#       run_comsol_jobs.sh jobs_helicities.txt 16 10     (Paniagua-Dominguez et al., both meshes)
#       run_comsol_jobs.sh jobs_linear.txt      6 48     (Srivastava, Andren, Gao; 4 polar angles per job)
#       run_comsol_jobs.sh jobs_motor.txt      12 10     (Wu et al. type I, both gold meshes)
#       run_comsol_jobs.sh jobs_nanorod_pair.txt 5 60    (Tanaka et al. nanorod pair)
#   Output: <class>.out and <class>.log per job, and results_<JOBLIST> with all the RESULT lines, which are
#   the lines of ../Data/reference_cells_recoil.txt (cells), ../Data/wu_motor_recoil.txt (motor)
#   and ../Data/nanorod_pair_recoil.txt (nanorod pair).
#
# Requires COMSOL Multiphysics with the Wave Optics module.
# set your COMSOL license environment here

JOBS=$1; NP=$2; PAR=$3
C=${COMSOL:-comsol}                         # the comsol launcher
SCRATCH=${COMSOL_SCRATCH:-$PWD/comsol_local}   # per-job temporary, recovery, preference and configuration folders
LOG=queue_${JOBS%.txt}.log

echo "$(date -u +%T) compile" > $LOG
for f in $(cat $JOBS); do
  [ -f $f.class ] || $C compile $f.java > compile_$f.out 2>&1 || echo "compile fail $f" >> $LOG
done

one() {
  N=$1
  L=$SCRATCH/$N; mkdir -p $L/tmp $L/rec $L/prefs $L/conf $L/data
  echo "$(date -u +%T) $N start" >> $LOG
  $C batch -np $NP -tmpdir $L/tmp -recoverydir $L/rec -autosave off -prefsdir $L/prefs -configuration $L/conf \
     -data $L/data -inputfile $N.class -batchlog $N.log > $N.out 2>&1 < /dev/null
  rm -rf $L
  echo "$(date -u +%T) $N done, $(grep -c ^RESULT $N.out) results" >> $LOG
}
export -f one; export C NP SCRATCH LOG
xargs -P $PAR -I{} bash -c 'one {}' < $JOBS
echo "$(date -u +%T) all done" >> $LOG

for f in $(cat $JOBS); do grep ^RESULT $f.out; done > results_$JOBS
echo "$(wc -l < results_$JOBS) RESULT lines in results_$JOBS"
