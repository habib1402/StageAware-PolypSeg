#!/usr/bin/env bash
# GPU job runner for tmux.
#
#   ./tmux_run.sh jobs/step1.txt            # launch, session name = jobfile stem
#   ./tmux_run.sh jobs/step1.txt mysession
#   DRYRUN=1 ./tmux_run.sh jobs/step1.txt   # print the plan, launch nothing
#   NGPU=2 ./tmux_run.sh jobs/step1.txt     # restrict to GPUs 0..1
#   GPUS=2 ./tmux_run.sh jobs/x.txt sess    # pin every job to GPU 2
#   GPUS=1,3 ./tmux_run.sh jobs/x.txt sess  # deal jobs across GPUs 1 and 3
#
# Job file format, one job per line, '#' comments and blanks ignored:
#   <label>|<args passed verbatim to Train.py>
#
# <label> names the log file and the tmux line only. The args must carry their
# own --tag, and every seed of one config MUST share a --tag -- aggregate.py
# groups by tag to compute mean +- std, so a per-seed tag would report n=1.
#
# Jobs are dealt round-robin across GPUs; each GPU's jobs run SEQUENTIALLY in
# its own tmux window, so two runs never share a card. More jobs than GPUs is
# fine -- they queue.
set -u

JOBFILE=${1:?usage: tmux_run.sh <jobfile> [session]}
[ -f "$JOBFILE" ] || { echo "no such job file: $JOBFILE" >&2; exit 1; }

SESSION=${2:-$(basename "${JOBFILE%.*}")}
NGPU=${NGPU:-4}
DRYRUN=${DRYRUN:-0}
# GPUS pins the run to specific cards, e.g. GPUS=2 or GPUS=1,3
if [ -n "${GPUS:-}" ]; then
  IFS=',' read -r -a GPU_ARR <<< "$GPUS"
else
  GPU_ARR=(); for ((i=0;i<NGPU;i++)); do GPU_ARR+=("$i"); done
fi
NGPU=${#GPU_ARR[@]}
PYTHON=${PYTHON:-python3}

cd "$(dirname "$0")" || exit 1
mkdir -p logs runs results .jobscripts

# Per-GPU runner scripts. A running tmux window executes its script with bash,
# which reads the file as it goes, so rewriting it under a live session corrupts
# that session's remaining jobs. Hence: refuse up front if the session exists,
# and let a dry run write to its own files.
if [ "$DRYRUN" != "1" ] && tmux has-session -t "=$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Kill it or pick another name:" >&2
  echo "  tmux kill-session -t =$SESSION" >&2
  exit 1
fi
SPFX=".jobscripts/${SESSION}"
[ "$DRYRUN" = "1" ] && SPFX=".jobscripts/dryrun_${SESSION}"

mapfile -t JOBS < <(grep -vE '^[[:space:]]*(#|$)' "$JOBFILE")
[ ${#JOBS[@]} -gt 0 ] || { echo "job file has no jobs" >&2; exit 1; }

echo "session : $SESSION"
echo "jobs    : ${#JOBS[@]} across $NGPU gpu(s)"
echo

# ---- deal jobs round-robin and write one runner script per GPU ----------------
for g in "${GPU_ARR[@]}"; do : > "${SPFX}_gpu${g}.sh"; done

for i in "${!JOBS[@]}"; do
  line=${JOBS[$i]}
  label=${line%%|*}
  args=${line#*|}
  [ "$args" = "$line" ] && args=""          # no '|' present -> no extra args
  label=$(echo "$label" | xargs)            # trim

  case "$args" in
    *--tag*) ;;
    *) echo "job '$label' has no --tag; refusing (aggregate.py groups by tag)" >&2; exit 1 ;;
  esac

  slot=$((i % NGPU))
  g=${GPU_ARR[$slot]}
  script="${SPFX}_gpu${g}.sh"

  {
    echo "echo \"[gpu ${g}] START ${label}  \$(date)\""
    echo "$PYTHON -W ignore Train.py --gpu ${g} ${args} 2>&1 | tee logs/${label}.out"
    echo "echo \"[gpu ${g}] DONE  ${label}  \$(date)\""
  } >> "$script"

  printf '  gpu%d  %-24s %s\n' "$g" "$label" "$args"
done

for g in "${GPU_ARR[@]}"; do
  s="${SPFX}_gpu${g}.sh"
  if [ -s "$s" ]; then
    echo "echo; echo \"[gpu ${g}] all jobs finished. window stays open; exit to close.\"; exec bash" >> "$s"
    chmod +x "$s"
  else
    rm -f "$s"
  fi
done

echo
if [ "$DRYRUN" = "1" ]; then
  echo "DRYRUN -- nothing launched. Per-GPU scripts written to .jobscripts/"
  exit 0
fi

if tmux has-session -t "=$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' already exists. Kill it or pick another name:" >&2
  echo "  tmux kill-session -t $SESSION" >&2
  exit 1
fi

# ---- launch one tmux window per GPU -----------------------------------------
first=1
for g in "${GPU_ARR[@]}"; do
  s="${SPFX}_gpu${g}.sh"
  [ -f "$s" ] || continue
  if [ $first -eq 1 ]; then
    tmux new-session -d -s "$SESSION" -n "gpu${g}" "bash $s"
    first=0
  else
    tmux new-window -t "=$SESSION:" -n "gpu${g}" "bash $s"
  fi
done

echo "launched. attach with:   tmux attach -t $SESSION"
echo "switch windows:          Ctrl-b <window number>"
echo "detach:                  Ctrl-b d"
echo "kill everything:         tmux kill-session -t $SESSION"
