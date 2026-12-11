#!/usr/bin/env bash
set -euo pipefail

mode=${1:-shared}
samples=${2:-30}
repeats=${3:-3}
log_parent=${4:-${TMPDIR:-/tmp}}
chunk_mib=${5:-16}
if [[ ! $mode =~ ^(controls|shared|priority|cache-shared|cache-paced)$ || ! $samples =~ ^[1-9][0-9]*$ || ! $repeats =~ ^[1-9][0-9]*$ || ! $chunk_mib =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: bash run-stage4.sh [controls|shared|priority] [samples] [process-repeats] [log-parent-dir]' >&2
  echo '       bash run-stage4.sh cache-shared active-steps paired-repeats [log-parent-dir]' >&2
  echo '       bash run-stage4.sh cache-paced active-steps paired-repeats [log-parent-dir] [chunk-MiB]' >&2
  exit 2
fi
export TZ=UTC

log_dir=$(mktemp -d "${log_parent%/}/t4-stage4-${mode}.XXXXXX")
printf 'Saving timing and GPU telemetry to %s\n' "$log_dir"
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_fields=timestamp,index,pci.bus_id,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,utilization.memory,pstate
  for clock_field in clocks_event_reasons.active clocks_throttle_reasons.active; do
    if nvidia-smi --query-gpu="$clock_field" --format=csv,noheader >/dev/null 2>&1; then
      gpu_fields+=,$clock_field
      break
    fi
  done
  nvidia-smi --query-gpu="$gpu_fields" --format=csv -lms 200 >"$log_dir/gpu.csv" 2>"$log_dir/gpu-errors.log" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
else
  : >"$log_dir/gpu.csv"
  printf 'nvidia-smi unavailable\n' >"$log_dir/gpu-errors.log"
fi

if [[ $mode == cache-shared || $mode == cache-paced ]]; then
  args=(--shared-fixed 8192 "$samples" 6988)
  if [[ $mode == cache-paced ]]; then
    args=(--shared-paced 8192 "$samples" 6988 "$chunk_mib")
  fi
  ./paged-kv-cache-consumer 2048 2048 128 "$repeats" "${args[@]}" 2>&1 |
    tee "$log_dir/benchmark.log"
  if [[ ! -s "$log_dir/gpu.csv" ]] || ! sed -n '2p' "$log_dir/gpu.csv" | grep -q .; then
    printf 'No telemetry samples captured. See %s/gpu-errors.log\n' "$log_dir" >&2
  fi
  exit 0
fi

if [[ $mode == controls ]]; then
  weights=(256 512)
  active=()
elif [[ $mode == shared ]]; then
  weights=(128 256)
  active=(8192 32)
else
  weights=(128 256)
  active=(8192 64 --compare-priority)
fi

{
  printf 'event,time,benchmark,repeat,backend,weight_mib,depth,restored_tokens,active_tokens,active_steps\n'
  for weight in "${weights[@]}"; do
    for ((repeat = 1; repeat <= repeats; ++repeat)); do
      if [[ $mode == priority ]]; then
        backends=(packed-dma)
      else
        backends=(packed-dma layer-major-dma)
        if (( repeat % 2 == 0 )); then backends=(layer-major-dma packed-dma); fi
      fi
      for backend in "${backends[@]}"; do
        printf '\nstart,%s,%s,%s,%s,%s,2,2048,%s,%s\n' "$(date '+%F %T.%3N')" "$mode" \
          "$repeat" "$backend" "$weight" "${active[0]:-0}" "${active[1]:-0}"
        ./paged-kv-stage3 layers "$backend" "$weight" 2 "$samples" "${active[@]}"
        printf 'end,%s,%s,%s,%s,%s,2,2048,%s,%s\n' "$(date '+%F %T.%3N')" "$mode" \
          "$repeat" "$backend" "$weight" "${active[0]:-0}" "${active[1]:-0}"
      done
    done
  done
} 2>&1 | tee "$log_dir/benchmark.log"
