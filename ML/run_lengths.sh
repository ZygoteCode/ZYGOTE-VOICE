export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PY=../../ZYGOTE-REPAIR/ML/.venv/Scripts/python.exe
for n in 1100 4400; do $PY -B -W ignore -m zvista.train --name length-$n --ear pilot-ear-studio --muon 1.2e-3 --steps $n --looks 2; done
