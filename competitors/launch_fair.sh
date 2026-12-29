#!/bin/bash
# Usage: bash launch_fair.sh <method> <gpu> [seed] [extra args]
# Waits until <gpu> is idle (< 1 GB used, two checks 2 min apart), then runs
# fair_train.py for <method> (polyppvt | ctnet | asgnet) on it.
M=$1; G=$2; S=${3:-1}; shift $(( $# < 3 ? $# : 3 )); EXTRA="$@"
cd "$(dirname "$0")" || exit 1
mkdir -p logs
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$G" | tr -d ' '; }
while true; do
  if [ "$(used)" -lt 1000 ]; then sleep 120; [ "$(used)" -lt 1000 ] && break; fi
  echo "$(date '+%H:%M') GPU $G busy ($(used) MiB), waiting"; sleep 120
done
echo "$(date '+%F %H:%M') start $M seed $S on GPU $G $EXTRA" | tee -a logs/${M}_s${S}.out
${PYTHON:-python3} fair_train.py --method "$M" --gpu "$G" --seed "$S" $EXTRA 2>&1 | tee -a logs/${M}_s${S}.out
echo "$(date '+%F %H:%M') exit ${PIPESTATUS[0]}" | tee -a logs/${M}_s${S}.out
