#!/bin/sh
# Builds the NFM-DS T-matrix driver used by tmq.py and installs smuthi's pure-Python parts (no f2py needed).
# Needs: gfortran, python3, numpy, scipy, numba, sympy, mpmath, pyyaml, tqdm, psutil, h5py, pywigxjpf (pip).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$HERE/build" && cd "$HERE/build"
URL=https://files.pythonhosted.org/packages/eb/91/4614ddffd7bdac84aceec1bd7abb9445329a88453b18833c8dd8bd8a8a2c/SMUTHI-2.2.4.tar.gz
[ -f SMUTHI-2.2.4.tar.gz ] || curl -sL -o SMUTHI-2.2.4.tar.gz "$URL"
tar xzf SMUTHI-2.2.4.tar.gz
SRC=SMUTHI-2.2.4/smuthi/linearsystem/tmatrix/nfmds/NFM-DS/TMATSOURCES
python3 - "$SRC" "$HERE/driver.f90" <<'PY'
import re, sys, os
src, drv = sys.argv[1], sys.argv[2]
def inline(prec):
    def inc(m):
        name = m.group(1)
        if name == 'Parameters.f90' and prec == 'quad': name = 'Parameters_extended.f90'
        return open(os.path.join(src, name), encoding='latin-1').read()
    s = open(os.path.join(src, 'TAXSYM_SMUTHI.f90'), encoding='latin-1').read()
    return re.sub(r"^include '([^']+)'\s*$", inc, s, flags=re.M) + open(drv).read()
for prec in ('dbl', 'quad'):
    open('taxsym_%s.f90' % prec, 'w', encoding='latin-1').write(inline(prec))
s = inline('dbl').replace("0._O, .false., 2, FileFEM, 2, surf, 3, &", "0._O, .false., 1, FileFEM, 2, surf, 1, &")
assert "FileFEM, 2, surf, 1," in s
open('taxsym_sph.f90', 'w', encoding='latin-1').write(s)                 # TypeGeom=1: spheroid
PY
gfortran -O2 -ffree-line-length-none -w taxsym_dbl.f90 -o taxsym_dbl
gfortran -O2 -ffree-line-length-none -w taxsym_sph.f90 -o taxsym_sph
if [ "$1" = "quad" ]; then gfortran -O2 -ffree-line-length-none -w taxsym_quad.f90 -o taxsym_quad; fi   # optional, identical results here
# smuthi Python package (only its pure-Python index converter and VSWF routines are used)
cp -r SMUTHI-2.2.4/smuthi "$HERE/build/pylib_smuthi" 2>/dev/null || true
mkdir -p "$HERE/build/pylib" && rm -rf "$HERE/build/pylib/smuthi" && mv "$HERE/build/pylib_smuthi" "$HERE/build/pylib/smuthi"
echo "done. export PYTHONPATH=$HERE/build/pylib:$HERE"
