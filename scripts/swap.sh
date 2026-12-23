#!/usr/bin/env bash
# Figure 3, one document and one selected pair of chunks. Use a fresh output directory.
set -euo pipefail
if [[ $# != 5 ]]; then
  echo 'Usage: bash scripts/swap.sh DOCUMENT LEFT RIGHT MODEL NEW_OUTPUT_DIR' >&2
  exit 2
fi
model=$4
out=$5
pair="$out/pair"
[[ ! -e "$out" ]] || { echo 'Output directory already exists' >&2; exit 2; }
python -m cckv swap-prepare "$1" --left "$2" --right "$3" --out "$pair"
if [[ -f "$(dirname "$1")/dataset.json" ]]; then
  cp "$(dirname "$1")/dataset.json" "$pair/dataset.json"
fi
function compare_orders() {
  local method=$1
  shift
  python -m cckv swap "$pair" --model "$model" --rho 0.15 --require-prefix \
    --out "$out/$method.jsonl" "$@" | tee "$out/$method.summary.json"
}
for init in first am; do
  for side in original swapped; do
    mkdir -p "$out/$side"
    python -m cckv fit "$pair/$side.txt" --model "$model" --init "$init" \
      --rho 0.15 --steps 0 --out "$out/$side/$init.safetensors"
  done
  compare_orders "$init" --cache "$out/original/$init.safetensors" "$out/swapped/$init.safetensors"
done
for method in cartridges c-cart; do
  if [[ $method == cartridges ]]; then pool=scart; init=first; else pool=seb; init=am; fi
  for side in original swapped; do
    if [[ $side == original ]]; then seed=42; else seed=43; fi
    dest="$out/$side/$method"
    mkdir -p "$dest"
    python -m cckv study "$pair/$side.txt" --model "$model" --pool "$pool" \
      --draws 250 --seed "$seed" --trace "$dest/calls.jsonl" --out "$dest/pool.jsonl" > "$dest/counts.json"
    python -m cckv fit "$pair/$side.txt" --model "$model" --init "$init" --seed "$seed" \
      --study "$dest/pool.jsonl" --expect-pool "$pool" --rho 0.15 --steps 4096 --pack 2048 \
      --out "$dest/z.safetensors" > "$dest/train.jsonl"
  done
  compare_orders "$method" --cache "$out/original/$method/z.safetensors" "$out/swapped/$method/z.safetensors"
done
compare_orders whole --whole
