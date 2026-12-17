#!/usr/bin/env bash
# Appendix A.2 seed ablation under the matched Contextual Cartridges training protocol.
set -euo pipefail
if [[ $# != 6 ]]; then
  echo 'Usage: bash scripts/scart_ablation.sh DOC_DIR MODEL DATASET DRAWS SEED NEW_OUTPUT_DIR' >&2
  exit 2
fi
doc=$1
model=$2
dataset=$3
draws=$4
seed=$5
out=$6
steps=${STEPS:-4096}
[[ $steps =~ ^[1-9][0-9]*$ ]] || exit 2
case "$dataset" in
  longhealth) metric=accuracy ;;
  qasper) metric=f1 ;;
  mtob) metric=chrf ;;
  *) echo 'Choose longhealth, qasper or mtob' >&2; exit 2 ;;
esac
test -s "$doc/document.txt" && test -s "$doc/questions.jsonl" || exit 2
[[ ! -e "$out" ]] || { echo 'Choose a new output directory' >&2; exit 2; }
python -m cckv.seeds
for mode in five generic; do
  root="$out/$mode"
  mkdir -p "$root"
  python -m cckv study "$doc/document.txt" --pool scart --scart-seeds "$mode" \
    --dataset "$dataset" --draws "$draws" --seed "$seed" --model "$model" \
    --out "$root/pool.jsonl" --trace "$root/calls.jsonl" > "$root/counts.json"
done
python - "$out" <<'PY'
from pathlib import Path
import sys
from cckv.evaluate import read_lines

a,b = [[c["ranges"] for c in read_lines(Path(sys.argv[1])/mode/"calls.jsonl")]
       for mode in ("five","generic")]
if not a or a != b:
    raise ValueError("Mismatched random-window sequences")
PY
for mode in five generic; do
  root="$out/$mode"
  expected=generic
  if [[ $mode == five ]]; then expected=scart; fi
  python -m cckv fit "$doc/document.txt" --study "$root/pool.jsonl" --init first \
    --expect-pool "$expected" --rho 0.10 --steps "$steps" --pack 2048 --model "$model" \
    --seed "$seed" --out "$root/z.safetensors" > "$root/train.jsonl"
  python -m cckv eval --model "$model" --cache "$root/z.safetensors" --metric "$metric" \
    --questions "$doc/questions.jsonl" --out "$root/predictions.jsonl" > "$root/score.json"
done
python - "$out" "$metric" "$steps" <<'PY'
import sys,json
from pathlib import Path

root,metric = Path(sys.argv[1]),sys.argv[2]
scores = {m:json.loads((root/m/"score.json").read_text())[metric] for m in ("five","generic")}
print(json.dumps({"metric":metric, "steps":int(sys.argv[3]), **scores, "five_minus_generic":scores["five"]-scores["generic"]}))
PY
