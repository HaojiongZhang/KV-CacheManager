#!/usr/bin/env bash
set -euo pipefail

samples=${1:-30}
depth=${2:-2}
repeats=${3:-3}
if [[ ! $samples =~ ^[1-9][0-9]*$ || ! $depth =~ ^(2|3|compare-depths)$ || ! $repeats =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: bash run-stage3.sh [samples-per-process] [2|3|compare-depths] [process-repeats]' >&2
  exit 2
fi

./paged-kv-stage3 mechanics
if [[ $depth == compare-depths ]]; then
  for weight_mib in 32 128 256; do
    for ((repeat = 1; repeat <= repeats; ++repeat)); do
      depths=(2 3)
      if (( (repeat + weight_mib / 32) % 2 == 0 )); then depths=(3 2); fi
      for buffers in "${depths[@]}"; do
        printf '\nrepeat=%s backend=packed-dma weights_mib=%s depth=%s restored_tokens=2048\n' \
          "$repeat" "$weight_mib" "$buffers"
        ./paged-kv-stage3 layers packed-dma "$weight_mib" "$buffers" "$samples"
      done
    done
  done
  exit 0
fi

for weight_mib in 32 64 128 256 512; do
  for ((repeat = 1; repeat <= repeats; ++repeat)); do
    case $((repeat % 3)) in
      1) backends=(packed-dma packed-gpu layer-major-dma) ;;
      2) backends=(packed-gpu layer-major-dma packed-dma) ;;
      0) backends=(layer-major-dma packed-dma packed-gpu) ;;
    esac
    for backend in "${backends[@]}"; do
      printf '\nrepeat=%s backend=%s weights_mib=%s depth=%s restored_tokens=2048\n' \
        "$repeat" "$backend" "$weight_mib" "$depth"
      ./paged-kv-stage3 layers "$backend" "$weight_mib" "$depth" "$samples"
    done
  done
done
