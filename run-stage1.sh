#!/usr/bin/env bash
set -euo pipefail

repeats=${1:-3}
if [[ ! $repeats =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: bash run-stage1.sh [positive-repeat-count]' >&2
  exit 2
fi

run_case() {
  local layout=$1 page_tokens=$2 pages=$3
  local rep mode
  local -a modes flags
  for ((rep = 1; rep <= repeats; ++rep)); do
    case $((rep % 3)) in
      1) modes=(batch gpu-copy per-page) ;;
      2) modes=(gpu-copy per-page batch) ;;
      0) modes=(per-page batch gpu-copy) ;;
    esac
    for mode in "${modes[@]}"; do
      flags=()
      if [[ $mode != batch ]]; then flags=("--$mode"); fi
      printf '\nrepeat=%s mode=%s layout=%s layout_pages=%s tokens_per_page=%s layers=36\n' \
        "$rep" "$mode" "$layout" "$pages" "$page_tokens"
      ./paged-kv-cuda --layers 36 --layout "$layout" --layout-pages "$pages" \
        --tokens-per-page "$page_tokens" "${flags[@]}"
    done
  done
}

for entries in 8 64 256; do
  run_case scattered 1 "$entries"
  run_case scattered 16 "$entries"
  run_case packed 16 "$((36 * entries))"
done

# Equal payload of 36 MiB per direction, varying the copy granularity.
run_case scattered 1 9216
run_case scattered 16 576
run_case packed 16 576
