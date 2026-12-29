export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=../../ZYGOTE-REPAIR/ML/.venv/Scripts/python.exe
for s in 3 10 90; do echo "=== $s s"; $PY -B -W ignore -m tests.e25_little pilot-core-muon pilot-ear-studio 24 $s 2>&1 | tail -12 | cut -c1-240; done
echo "=== alike"; $PY -B -W ignore -m tests.e27_alike pilot-core-muon pilot-ear-studio 2>&1 | tail -24 | cut -c1-240
