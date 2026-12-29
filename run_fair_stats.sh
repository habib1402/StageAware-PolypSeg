#!/bin/bash
# Statistics for the controlled comparison with the retrained competitors.
#
#   bash run_fair_stats.sh [gpu]        (default gpu 0)
#
# 1. Per-image results of our final model (tag final, 3 seeds, best_val checkpoint):
#    runs Test.py --save_maps for any seed that has no test_best_val/per_image.csv
#    (waits if a Test.py for that run is already running).
# 2. Scores any retrained competitor map folder that is not scored yet.
# 3. analysis.py: per dataset x competitor, mean Dice of both, paired bootstrap 95 % CI,
#    Wilcoxon signed-rank p, Holm-corrected p, wins/ties/losses; plus Dice/BIoU/HD95 by
#    lesion size (small < 2 %, medium 2-10 %, large > 10 % of the image).
#    Both sides are averaged per image over their 3 seeds.
# 4. Prints the 3-seed mean +- std table and saves everything in results/analysis_fair/.
set -e
GPU=${1:-0}
PY=${PYTHON:-python3}
cd "$(dirname "$0")" || exit 1
COMP=../competitors/maps
OUT=results/analysis_fair
mkdir -p $OUT logs

echo "== 1. our final model: per-image results"
OURS=()
for r in $(compgen -G "runs/final_s*"); do
  f=$r/test_best_val/per_image.csv
  while pgrep -f "Test.py --run $r " >/dev/null; do echo "   $r: Test.py already running, waiting"; sleep 30; done
  if [ ! -f "$f" ]; then
    echo "   $r: running Test.py on GPU $GPU"
    $PY Test.py --run $r --ckpt best_val --gpu $GPU --save_maps > logs/test_$(basename $r).log 2>&1
  fi
  [ -f "$f" ] || { echo "   missing $f, see logs/test_$(basename $r).log"; exit 1; }
  OURS+=("$r/test_best_val")
done
echo "   seeds: ${OURS[*]}"

echo "== 2. competitor maps"
for m in polyppvt asgnet ctnet; do
  for s in 1 2 3; do
    n=${m}_s${s}_fair
    if [ ! -f results/maps_eval/$n/summary.json ]; then
      echo "   scoring $n"; $PY eval_maps.py --maps $COMP/${m}_s${s} --name $n | tail -n 1
    fi
  done
done

echo "== 3. significance and size groups"
$PY analysis.py --out $OUT --ours "${OURS[@]}" --competitors \
  Polyp-PVT=polyppvt_s1_fair,polyppvt_s2_fair,polyppvt_s3_fair \
  CTNet=ctnet_s1_fair,ctnet_s2_fair,ctnet_s3_fair \
  ASGNet=asgnet_s1_fair,asgnet_s2_fair,asgnet_s3_fair | tee $OUT/significance.txt

echo "== 4. summary tables"
$PY - "$OUT" "${OURS[@]}" <<'E' | tee $OUT/summary.txt
import csv, json, os, sys
import numpy as np
out, ours = sys.argv[1], sys.argv[2:]
D = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
SH = ['CVC-300', 'ClinicDB', 'Kvasir', 'ColonDB', 'ETIS', 'mDice']

def per_seed(csv_path):
    acc = {d: [] for d in D}
    for r in csv.DictReader(open(csv_path)):
        if r['dataset'] in acc:
            acc[r['dataset']].append(float(r['dice']))
    v = [np.mean(acc[d]) for d in D]
    return v + [np.mean(v)]

rows = {'Ours': [per_seed(os.path.join(f, 'per_image.csv')) for f in ours]}
for m, name in [('polyppvt', 'Polyp-PVT'), ('ctnet', 'CTNet'), ('asgnet', 'ASGNet')]:
    rows[name] = [per_seed(f'results/maps_eval/{m}_s{s}_fair/per_image.csv') for s in (1, 2, 3)]

print('\nDice, mean +- std over 3 seeds (validation-selected, same split and evaluator)')
print(f'{"method":<11}' + ''.join(f'{h:>15}' for h in SH))
for k, v in rows.items():
    a = np.array(v)
    print(f'{k:<11}' + ''.join(f'{m:>9.3f}±{s:.3f}' for m, s in zip(a.mean(0), a.std(0, ddof=1))))

print('\nDice by lesion size (all 5 test sets pooled)')
by = list(csv.DictReader(open(os.path.join(out, 'by_size.csv'))))
for b in ('small', 'medium', 'large'):
    line = [r for r in by if r['dataset'] == 'ALL' and r['size'] == b]
    if line:
        print(f'  {b:<7} n={line[0]["n"]:>4}  ' +
              '  '.join(f'{r["method"]} {float(r["dice"]):.3f}' for r in line))

print('\nSignificance (Holm-corrected Wilcoxon, per-image Dice averaged over seeds)')
for r in csv.DictReader(open(os.path.join(out, 'significance.csv'))):
    p = float(r['p_holm'])
    star = '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'
    print(f'  vs {r["competitor"]:<10}{r["dataset"]:<18} diff {float(r["diff"]):+.4f} '
          f'[{float(r["ci_lo"]):+.4f}, {float(r["ci_hi"]):+.4f}]  p_holm {p:.3g} {star}  '
          f'W/T/L {r["wins"]}/{r["ties"]}/{r["losses"]}')
E
echo "== done: $OUT/{significance.csv,by_size.csv,summary.txt}"
