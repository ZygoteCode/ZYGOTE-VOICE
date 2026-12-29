#!/bin/bash
# THE DEFINITIVE TRAINING. ONLY ON THE OWNER'S ORDER: his word goes into runs/ordered, nobody else's. Three runs of an hour for the voice and three for the restoration (its twin), each with a
# chance of its own, all from the best network so far (FROM, FROM_MEND), and the mean of what they have learnt. A file "pause" in runs/<run> stops within seconds; the same script goes on from there.
# PYTHON=<python with PyTorch> bash tools/final.sh ; with "rehearsal" behind it the same chain runs in some ten minutes, under other names.
cd "$(dirname "$0")/.."; P=${PYTHON:-python}; export OMP_NUM_THREADS=4 PYTHONIOENCODING=utf-8
FROM=${FROM:-duo-10}; FROM_MEND=${FROM_MEND:-mend-2}; MINUTES=${MINUTES:-60}
VOICE="--window --lr 0.000012 --alike 0.25 --push 0.35 --cross 0.2 --moods 0.5 --pairs 0.12 --start $FROM"; MEND="--mend --where --alike 0.4 --cross 0 --start $FROM_MEND"
[ -f runs/ordered ] || [ "$1" = "rehearsal" ] || { echo "not ordered: the owner's word goes into runs/ordered"; exit 1; }
[ "$1" = "rehearsal" ] && MINUTES=1 && N=rehearsal && export COUNT=2 || N=final
run() { # name, seed, flags: from the beginning, or from where it stopped
  [ -f runs/$1/done ] && return 0
  if [ -f runs/$1/state.pt ]; then $P -u -B -W ignore -m zvista.tune $1 --on >> runs/$1.log 2>&1; else $P -u -B -W ignore -m zvista.tune $1 --minutes $MINUTES --seed $2 $3 > runs/$1.log 2>&1; fi
  grep -q "kept:" runs/$1.log && touch runs/$1/done
}
[ "$N" = final ] && $P -B -W ignore -m zvista.tune enrol # all three Italian singers
for k in 1 2 3; do run $N-$k 1$k "$VOICE" || exit 0; done
mean() { # new run, its three runs, what they began with, flags: how much of the way to the mean of their ends? The best on people nobody has learnt from is kept, and never a worse one than the start
  E="$2-1/end+$2-2/end+$2-3/end"; grep -q "kept as" runs/$1.log 2>/dev/null || $P -u -B -W ignore tools/mixes.py $4 --keep $1 $3 "$E" "$E+$3:1" "$E+$3:3" > runs/$1.log 2>&1
}
mean $N $N $FROM
for k in 1 2 3; do run $N-mend-$k 2$k "$MEND" || exit 0; done
mean $N-mend $N-mend $FROM_MEND --mend
echo "$N: both networks are there"
