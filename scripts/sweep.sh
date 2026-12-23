#!/usr/bin/env bash
# Run the 2 x 2 comparison on one prepared document. Use a fresh output directory.
set -euo pipefail
if [[ $# != 4 ]]; then
  echo 'Usage: bash scripts/sweep.sh DOC_DIR MODEL METRIC NEW_OUTPUT_DIR' >&2
  exit 2
fi
doc=$1
model=$2
metric=$3
out=$4
test -s "$doc/document.txt" && test -s "$doc/questions.jsonl" || exit 2
if [[ -e "$out" ]]; then
  echo 'Output directory exists. Choose a new directory to keep study pools separate.' >&2
  exit 2
fi
case "$metric" in
  accuracy) dataset=longhealth ;;
  f1) dataset=qasper ;;
  chrf) dataset=mtob ;;
  *) echo 'Choose accuracy, f1 or chrf' >&2; exit 2 ;;
esac
if [[ -n ${SEB_NEIGHBORS:-} && ! $SEB_NEIGHBORS =~ ^[34]$ ]]; then
  echo 'SEB_NEIGHBORS must be 3 or 4 for the paper sweep.' >&2
  exit 2
fi
memory=(--positions "${POSITIONS:-strict}")
case "${CPU_OFFLOAD:-0}" in
  1) memory+=(--cpu-offload) ;;
  0) ;;
  *) echo 'CPU_OFFLOAD must be 0 or 1' >&2; exit 2 ;;
esac
python -m cckv.seeds
mkdir -p "$out"
for seed in 42 43 44; do
  budgets=(0.10)
  if [[ $seed == 42 ]]; then budgets=(0.05 0.10 0.15 0.20); fi
  for pool in seb single; do
    root="$out/$seed/$pool"
    mkdir -p "$root"
    expected=seb
    settings=(--pool seb)
    if [[ -n ${SEB_NEIGHBORS:-} ]]; then settings+=(--neighbors "$SEB_NEIGHBORS"); fi
    if [[ $pool == single ]]; then
      expected=scart
      settings=(--pool scart --scart-seeds five)
    fi
    python -m cckv study "$doc/document.txt" --model "$model" "${settings[@]}" \
      --dataset "$dataset" --draws 250 --seed "$seed" \
      --trace "$root/calls.jsonl" --out "$root/pool.jsonl" > "$root/counts.json"
    for rho in "${budgets[@]}"; do
      for init in am first; do
        run="$root/$rho/$init"
        mkdir -p "$run"
        python -m cckv fit "${memory[@]}" --expect-pool "$expected" "$doc/document.txt" --model "$model" --study "$root/pool.jsonl" \
          --init "$init" --rho "$rho" --steps 4096 --pack 2048 --seed "$seed" --measure-every "${MEASURE_EVERY:-0}" --out "$run/z.safetensors" \
          > "$run/train.jsonl"
        python -m cckv eval "${memory[@]}" --model "$model" --cache "$run/z.safetensors" --metric "$metric" \
          --questions "$doc/questions.jsonl" --out "$run/predictions.jsonl" > "$run/score.json"
      done
    done
  done
done
