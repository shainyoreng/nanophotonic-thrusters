#!/bin/bash
# The FFT discrete-dipole runs of Fig. 1c (Norder et al. and Decker et al.), as run for the manuscript, and the
# collection of their RESULT lines.  Run in this folder; numpy and scipy only.  Each solver starts one
# process per incidence direction (NWORKERS at most), one thread each: lower the two numbers below to
# the cores and memory at hand (the 20 nm Norder grid holds 150 x 150 x 10 cells, FFT arrays of twice
# that per side).
#
# Output: one file per (cell, grid); together their RESULT lines are the DDA lines of
# ../Data/reference_cells_recoil.txt.

PY=${PYTHON:-python}
MASK=../Data/norder_cell_mask_100x100.csv

for d in 25 20; do                          # Norder et al.: unpolarized (two helicities), two grids [nm]
  $PY norder_dda_recoil.py $d 60 norder_d$d.txt $MASK
done
for d in 11 7.333333; do                    # Decker et al.: E along x, two grids [nm] (220 nm = 20 and 30 layers)
  $PY cell_dda_recoil.py decker $d 56 cell_decker_linx_d$d.txt 0 x
done

cat norder_d*.txt cell_decker_linx_d*.txt | grep ^RESULT > results_dda.txt
echo "$(wc -l < results_dda.txt) RESULT lines in results_dda.txt"
