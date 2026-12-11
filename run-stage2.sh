#!/usr/bin/env bash
set -euo pipefail

repeats=${1:-3}
resident_tokens=${2:-8192}
if [[ ! $repeats =~ ^[1-9][0-9]*$ || ! $resident_tokens =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: bash run-stage2.sh [positive-repeat-count] [positive-resident-token-count]' >&2
  exit 2
fi

run_case() {
  local layout=$1 page_tokens=$2 pages=$3
  local rep mode
  local -a modes flags
  for ((rep = 1; rep <= repeats; ++rep)); do
    modes=(batch gpu-copy)
    if (( rep % 2 == 0 )); then modes=(gpu-copy batch); fi
    for mode in "${modes[@]}"; do
      flags=()
      if [[ $mode == gpu-copy ]]; then flags=(--gpu-copy); fi
      printf '\nrepeat=%s mode=%s layout=%s layout_pages=%s tokens_per_page=%s layers=36 resident_tokens=%s restore_tokens=256\n' \
        "$rep" "$mode" "$layout" "$pages" "$page_tokens" "$resident_tokens"
      ./paged-kv-cuda --layers 36 --layout "$layout" --layout-pages "$pages" \
        --tokens-per-page "$page_tokens" --compute-tokens "$resident_tokens" "${flags[@]}"
    done
  done
}

run_case scattered 1 9216
run_case scattered 16 576
run_case packed 16 576
