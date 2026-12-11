# Paged KV cache baseline

This is Phase 1 of the KV-cache offloading design. The C++17 cache manager and the deterministic workload runner share a backend interface. The CUDA implementation preallocates one device pool and one pinned host pool. The CPU implementation backs both pools with host memory so the same cache logic and workloads can run without a GPU.

## Build and run

A C++17 compiler and Make are sufficient for CPU emulation.

```sh
make test
./paged-kv --pages 32 --tokens-per-page 4
```

On a machine with an NVIDIA GPU, a compatible driver, and the CUDA Toolkit:

```sh
make cuda CUDA_HOME=/usr/local/cuda
make test-cuda CUDA_HOME=/usr/local/cuda
./paged-kv-cuda --pages 32 --tokens-per-page 4
./paged-kv-cuda --pages 32 --tokens-per-page 4 --per-page
```

To compare the normal layer-page cache and the packed cache with the same pool
capacities in bytes and the same transfer payload, run:

```sh
./paged-kv-cuda --layers 36 --tokens-per-page 16 --pages 6 --transfer-groups 8
./paged-kv-cuda --layers 36 --tokens-per-page 16 --pages 6 --transfer-groups 8 --packed-cache
```

`--packed-cache` selects allocation in the cache trace. The separate `--layout`
options run the transfer-only benchmark. In the trace, Offload and Restore page
counts refer to physical slots: a layer page or a whole token group depending on
the layout. Both commands above move 18 MiB each way.

### Opt-in async resume into cache slots

```sh
./paged-kv-cuda --layers 36 --tokens-per-page 16 --pages 6 --transfer-groups 8 --packed-cache
./paged-kv-cuda --layers 36 --tokens-per-page 16 --pages 6 --transfer-groups 8 --packed-cache --async-resume
```

Both traces restore 128 transferred tokens from a 288-token synthetic request.
The synchronous path copies eight whole packed slots. The async path copies
each layer's slices directly into those same final GPU slots. Its restore time
measures elapsed time from submission through cache commit. The trace exercises
the cache API without running model attention.

A consumer calls `begin_resume` to reserve all missing GPU slots and submit
the first two layers. It calls `pin_layer(id, index, consumer_stream)` before
using each layer in ascending order. The method orders subsequent work on
that CUDA stream after the layer's restore event and submits one layer ahead
of the layer requested. The cache can serve the stream-ordered layer while the
physical slots still show `Restoring`. The old `pin` and synchronous `resume`
remain available. After submitting the final layer, poll for completion with
`poll_resume`, or use `wait_resume` to submit and finish any remaining layers.
Host slots are released at commit. The consumer must `unpin` after its GPU
reads finish. Pausing and appending require a completed resume. Finishing a
request waits for its restore after checking that all pins are released.

The async path supports the packed cache with CUDA DMA or CPU emulation.
It reserves final device capacity up front and copies directly into the final
slots. The CUDA cache tests read a restored layer before the final layer is
submitted and check failed admission, slot retention, and byte correctness.

The trace prints the token count of the restored request and the number of
tokens moved per direction. Add `--trace-timing` to report synthetic byte
initialization, backend upload and readback calls (including synchronization),
and CPU byte verification separately. The existing Offload and Restore lines
still time transfers between the pools. `Other trace work` is the remainder of
the trace wall time after subtracting those measured phases.

Override `CUDA_LIBDIR` if the toolkit's libraries are outside `$CUDA_HOME/lib64`. The CUDA build uses `nvcc` for the GPU kernel and defaults to the T4 target `sm_75`. Override `NVCC` or `CUDA_ARCH` if needed. The CUDA executable defaults to GPU and accepts `--cpu` to run the same trace through emulation. Multi-page batches use `cudaMemcpyBatchAsync` with a toolkit and driver at version 12.8 or later when the API is available. `--per-page` enqueues one `cudaMemcpyAsync` per page. `--gpu-copy` uploads the slot pairs and launches a gather/scatter kernel that reads or writes the mapped pinned host pool directly. All modes wait once per logical batch before updating residency.

## Stage 1 transfer sweep

```sh
make cuda
bash run-stage1.sh 3 | tee t4-stage1.log
````

The script rotates the order of batched DMA, individual DMA, and GPU gather/scatter across fresh processes. Each configuration replays the same source and destination slot offsets for all three modes. It sweeps copy entry counts at 4 KiB, 64 KiB, and 2.25 MiB per entry and includes an equal-payload comparison. Output includes requested token coverage, copy completion latency, and CPU submission latency by direction. The GPU kernel's submission includes filling and enqueuing the descriptor upload, and its completion includes waiting for that upload and the kernel. Each direction is verified separately against individual DMA outside the timed loop.

## Stage 2 contention sweep

```bash
make cuda
set -o pipefail
bash run-stage2.sh 3 8192 | tee t4-stage2.log
```

The script compares batched DMA and GPU gather/scatter for a 256-token HtoD restore (36 MiB) at each Stage 1 copy size. A separate GPU stream scans 8,192 resident tokens' worth of KV data (1.125 GiB). The scan reads and reduces the resident bytes as a memory-bound proxy for decode. Its allocation is separate from the transfer destination.

Each process measures compute-only, serialized compute then restore, and concurrent compute and restore, rotating their order. Compute time uses CUDA events. Restore time is host wall time from entering the copy backend through completion, including submission. Total time is host wall time until both operations are complete. The program reports the two token counts, 30 samples per mode, medians, p95s, and verification of the scan checksum and an untimed concurrent restore into poisoned slots. The concurrent case submits the scan first and then immediately calls the copy backend. Actual overlap depends on how long the backend takes to submit and how the GPU schedules the work.

## Stage 3 dependent restore and layer pipeline

```bash
make stage3
make test-stage3
./paged-kv-stage3 layers packed-dma 128 2 3
set -o pipefail
bash run-stage3.sh 30 2 3 | tee t4-stage3-depth2.log
```

The mechanics check moves eight 256-token packed chunks with serialized DMA
and double buffering. It checks every restored byte and the chained consumer
results. A deliberately stale input is read in an ordered test with no copy
in flight. This negative control must produce a different checksum.

The layer test restores 2,048 tokens across 36 layers (288 MiB total, 8 MiB per
layer). For each layer, a deterministic integer GPU consumer reads the restored
KV and streams a reusable resident weight buffer. Its output feeds the next
layer. The weight buffer is a compute-intensity control, and the results are
synthetic decode-proxy timings. The CLI takes backend, weight MiB per layer,
staging depth (2 or 3), and measured repetitions. The script rotates backend
order and sweeps 32–512 MiB of weights. Repeat it at depth 3 to measure the
effect of one additional 8 MiB staging buffer.

The backends are `packed-dma` and `packed-gpu` (128 × 64 KiB ranges per layer),
and `layer-major-dma` (8 × 1 MiB ranges per layer). Batch descriptors are built
before timing and retained through completion. GPU scatter includes the
descriptor upload on the copy stream, with separate descriptor storage for
each in-flight layer. Batched DMA requires a CUDA 12.8+ toolkit and driver.

The run measures copy-only, compute-only on preloaded KV, whole-context blocking
restore, event-serialized per-layer restore, and an event-pipelined restore.
Serialized and pipelined runs allocate the same staging capacity for a given
depth. The whole-context controls allocate 288 MiB of device KV. Output includes
host wall time, CUDA event time, time to first consumer, raw per-layer waits,
steady-state wait percentiles, and overlap efficiency against the finite-pipeline
ideal. Copy-only and compute-only control times determine that ideal. Compare
depths with their reported memory footprints.

### Paired staging-depth comparison

```bash
make stage3
set -o pipefail
bash run-stage3.sh 30 compare-depths 3 2>&1 | tee /tmp/t4-stage3-depths.log
```

This compares packed DMA using two and three staging buffers, at 32, 128,
and 256 MiB of synthetic weight reads per layer. Each depth restores 2,048
tokens (288 MiB across 36 layers), with three adjacent process pairs per
weight and 30 samples per mode in each process. Depth order alternates
between pairs. The layer pipeline uses 16 MiB at depth two and 24 MiB at
depth three, so the comparison includes the cost of one additional 8 MiB
buffer. One copy stream serves both depths.

Compare pipeline median and p95 device time with copy-only device time and
the buffer-reuse wait statistics. Copy-only effective bandwidth in GiB/s is
281.25 divided by the copy-only median device time in milliseconds. A faster
pipeline and shorter reuse waits at similar copy-only bandwidth would
indicate that the extra buffer allows more overlap. Check the before/after
calibration lines before pooling process pairs from different service bands.

## Interleaved controls and shared-GPU validation

```bash
make stage3
bash run-stage4.sh controls 30 3
bash run-stage4.sh shared 30 3
```

The runner creates a writable log directory under `${TMPDIR:-/tmp}`. It saves
benchmark output and timestamped `nvidia-smi` telemetry for SM and memory
clocks, temperature, power, utilization, and clock-event reasons when supported.
Telemetry is sampled at 200 ms intervals. Benchmark start/end timestamps join
the two files at the process level, while CUDA events measure individual waits.
The benchmark also prints the CUDA device's PCI bus ID for matching GPU rows.
Pass an existing writable directory as the fourth argument to change the log
parent. The runner prints the new run directory before any benchmark starts.
Each performance process also runs a fixed 8,192-token GPU scan before and
after the workload. The five measured scan times help flag timing-band changes
when telemetry is missing or too coarse to identify them.

The control run interleaves copy-only, compute-only, whole-blocking, serialized,
and pipelined measurements within each process at 256 and 512 MiB of weight
reads per layer. The staged and preloaded KV buffers coexist for those comparisons.
Per-mode buffer sizes identify what that mode touches. The pipeline reports
copy-stream buffer-reuse waits separately from the time spent copying. That
wait includes event overhead. The model prints overlap efficiency as unavailable
when the observed pipeline is materially faster than its control-based ideal.

The shared run restores 2,048 tokens through 16 MiB of staging alongside an
independent scan of 8,192 resident tokens over 32 proxy decode steps. It compares
active-only, serialized resume, and pipelined resume. It reports the resumed
request's completion time, p95 active-step service time, and time to finish both
jobs. It also reports active steps that started before the resume finished.
Both workloads check their chained outputs. The active scan models memory
traffic and compute contention, so report these as proxy results.

To run one configuration without the sweep:

```bash
./paged-kv-stage3 layers packed-dma 128 2 3 8192 32
```

### Stream priority comparison

```bash
bash run-stage4.sh priority 30 3
```

This runs the 128 and 256 MiB cases with packed DMA. Each trial restores
2,048 tokens with depth 2 and measures 64 active proxy steps over 8,192 resident
tokens. The six combinations of equal priority or active-first priority and
active-only, serialized resume, or pipelined resume run in rotating order
within each process. Active-first selects the highest priority reported by
CUDA for the active compute stream. Resume compute and DMA stay at their
default priority. The binary checks the actual active priority before timing.

The output reports p95, p99, and max for active step service time and gaps
between active completions. Each is reported over all measured steps and over
the steps that started before the resume completed. Active-only and joint
timings provide process-level controls. These are synthetic service times
with all active steps queued, suitable for comparing the two stream-priority
policies under the same load.

## Cache semantics

- A layer page uses `2 × tokens_per_page × kv_heads × head_dimension × element_bytes` bytes. By default a physical slot holds one layer page. With `--packed-cache`, one slot holds all layer pages for a token group, in layer order. The public block indices and IDs still refer to individual layer pages, with `slot_offset` identifying the byte offset within the slot. Logical block IDs survive eviction and restoration.
- A request starts active. Active requests and paused requests with any pinned blocks are protected from eviction. Memory pressure visits paused requests in least-recently-used order and offloads only as many pages as needed. The last request may be partially offloaded. Resuming restores all missing pages before making the request active.
- The manager reserves both slots while a page is moving. A backend call must complete before the source slot returns to the free list. A backend fault stops the cache and reserved slots stay unavailable through teardown. Capacity errors can be retried when slots become available. Restoration requires free GPU slots or enough free host slots to evict another paused request.
- `Cache::pin` returns the layer's GPU address for an active resident block. Callers must wait for GPU work using the address before unpinning. `read` requires callers to release all pins in the shared slot. The control plane runs on one host thread. The initializer fills one layer page and must not call back into the cache.

## Deterministic workload

The default trace creates a two-layer request with noncontiguous slot mappings, pauses it, and offloads it under pressure. Another request takes up the freed capacity. The trace checks that a restore is delayed, releases the competing request, and verifies the original logical IDs and every restored byte. `--pages N` scales the trace's request sizes and both pool capacities. `--tokens-per-page N` sets the physical page size with eight heads, a head dimension of 128, and two-byte elements.

Offload and restore report aggregate host-side time inside the transfer backend, including submission and synchronization. Trace time also includes initialization, metadata operations, and byte verification. Pool allocation is outside the timed trace. CPU emulation timings describe host copies.

The tests exercise capacity exhaustion, active and pinned protection, request-level LRU, partial eviction, failed initialization, and repeated reuse of host and GPU slots. The documented GPU test command runs the same cache tests and trace in both copy modes.

## Layer resume into cache slots

```bash
make cache-consumer
./paged-kv-cache-consumer 128 288 128 10 | tee /tmp/t4-cache-consumer.log
```

The arguments give restored tokens, total request tokens, synthetic weight
MiB read per layer, and repetitions per mode. With the arguments above a
36-layer consumer reads KV for all 288 tokens. The cache restores 128 of
those tokens (18 MiB) into their final packed GPU slots. Per-layer pointer
tables tell the consumer where the KV lives. The three modes use the same
consumer and input data.

- Whole blocking restores all missing packed slots, then runs the consumer.
- Layer serialized copies one layer and waits for its consumer before
  submitting the next layer's copy.
- Layer pipeline can copy the next layer while the current layer runs.

Both layer modes wait for each consumer on the host before admitting the next
consumer. The pipeline submits one layer of DMA ahead and includes the host
handoff cost in the measurement.

Reported wall time ends when the consumer and cache resume have completed.
Device time spans the first event through the last consumer. Time to first
consumer includes the first layer's pointer-table upload. Offload, overwriting
the freed device slots, and verifying the chained checksums run outside the
timed region. This consumer scans KV and streams a synthetic weight buffer.
Use the measurements to compare cache resume scheduling on the same workload.

### Shared GPU with fixed offered load

```bash
make cache-consumer
set -o pipefail
for load in 35 85; do
  ./paged-kv-cache-consumer 2048 2048 128 30 --shared 8192 256 "$load" 2>&1 |
    tee "/tmp/t4-cache-shared-${load}pct.log" || break
done
```

Each resumed request reads 2,048 tokens, all restored directly from the pinned
host pool into the packed cache (288 MiB). The independent active decode proxy
reads 8,192 resident tokens per step. One measured trial submits 256 active
steps, with one resume in each sharing arm. The proxy uses the existing
synthetic integer scan and checksum chain.

The last argument sets the offered load relative to a local active-only
calibration. The program divides the measured median scan time by 0.35 or 0.85
to get a fixed interarrival period for that process. Active-only, whole-slot
blocking, and layer prefetch use identical absolute arrival schedules, and mode
order rotates across repetitions. The producer enqueues due steps even if
earlier ones are still running. Resume is scheduled after the first eight
active arrivals. These percentages target load based on the calibration.
Use the reported actual period and active-only timings to characterize load.

Use active response (scheduled arrival to GPU completion, including queueing)
and GPU service time to distinguish added work from queue buildup. Each trial
reports raw times with a common host origin and an event-to-host calibration
uncertainty. The matched 80 ms arrival window starts at the scheduled resume
time in every mode, including active-only. Joint completion rate counts the
active steps and, in sharing arms, one resumed step over the duration from
the first scheduled arrival through the final completion. Compare window tails,
resume completion and completion rates together. The before/after scan medians
help identify GPU state drift. The output includes all samples and verification
runs after the timed work.

### Fixed-rate high-load confirmation

```bash
make cache-consumer
bash run-stage4.sh cache-shared 256 30 "$PWD"
```

The runner uses a **6,988 µs** period (about 143.1 steps/s) for 256 active
steps over **8,192 resident tokens**. Every resume trial restores **2,048 of
2,048 request tokens (288 MiB)**. The second and third script arguments select
active steps and paired repeats. The runner prints the directory holding
`benchmark.log`, `gpu.csv`, and `gpu-errors.log`. GPU telemetry records UTC
timestamps, SM and memory clocks, temperature, power, utilization, P-state,
and the active clock event field when supported.

Fixed-rate mode runs an active-only scan immediately before and after each
three-mode repeat. The period stays fixed even if the probe gets slower.
For this T4 workload, a fast band has at least 90% of service times below
10 ms, and a slow band has at least 90% at or above 10 ms. The probes use
their last 32 scans. Trials use active steps 50 onward to classify the device
outside the initial resume window. A matched repeat requires both probes
and all three modes to agree on fast or slow. All other repeats are marked
mixed. The benchmark retains every raw row and prints both pooled and
matched-band summaries. These labels describe observed service rates.
Correlate them with GPU telemetry before attributing them to clocks or power.
The `trial-service-band` rows include the scheduled first-arrival time as
Unix milliseconds. Add the per-step offsets to align a trial with telemetry.

## Pipelined swap under memory pressure

```bash
make cache-consumer
set -o pipefail
./paged-kv-cache-consumer swap 2048 16 30 2>&1 | tee /tmp/t4-cache-swap.log
```

The swap arguments are tokens per request, packed slots per exchange chunk,
and measured repeats. The example initially has zero free device slots. A
2,048-token incoming request and a 2,048-token victim each move 288 MiB. A
16-slot chunk holds 256 tokens (36 MiB). The victim has distinct pinned host
destinations. The existing resume path evicts the full victim before it
restores the incoming request. The experimental path schedules D2H and H2D
on separate streams. H2D waits on the matching chunk's D2H event before
overwriting its GPU slots, while D2H can advance to the next chunk. Cache
ownership changes after both directions complete. The experimental cache
path delegates to regular resume when the initial device pool has free slots.
Its directional cache counters have the common exchange wall span, so use the
benchmark's wall time for end-to-end comparisons.

The disjoint-buffer controls report D2H-only, H2D-only, back-to-back copies,
and concurrent copies. Compare concurrent time to the larger single-direction
time to estimate how much duplex overlap the hardware exposes. Compare
`cache-evict-then-restore` with `cache-pipelined-swap` for the actual gain
under pressure. Every timed cache trial verifies both complete payloads
outside the timed region and restores the initial placement for the next arm.

### Swap alongside an active workload

```bash
make cache-consumer
set -o pipefail
./paged-kv-cache-consumer swap-active 2048 16 20 8192 96 19252 2>&1 | tee /tmp/t4-cache-swap-active.log
```

The last three arguments are active resident tokens, active steps per trial,
and microseconds between step arrivals. The example runs 96 paced steps at
about 52 steps/s over an 8,192-token synthetic decode workload with its own
protected residence. The swap pool starts full in both swap arms.

Compare active-only, sequential swap, and pipelined swap. Read resume wall
time as time to KV readiness. The incoming request runs no decode in this
benchmark. For active tail latency, use whole-trial response p99 and p99
within a common window running through 40 ms past the slower swap's
completion. Report all repeats along with matched service-band comparisons
when the calibration probes and pre-swap service times agree. Each trial
verifies the active output chain and each swap checks both request payloads.

## Paced layer resume

```bash
make cache-consumer
bash run-stage4.sh cache-paced 256 30 "$PWD" 16
```

The runner prints the directory containing `benchmark.log` and `gpu.csv`.
Each sharing trial restores 2,048 of 2,048 tokens (288 MiB). The active proxy
runs 256 steps over 8,192 resident tokens, with a fixed 6,988 µs interarrival
period. The resumed proxy reads 128 MiB of synthetic weights per layer.
In the example, each weight launch covers up to 16 MiB, and each layer
still reads and checksums the same weights and KV in every sharing arm.

The trial arms are active-only, whole-slot blocking, the existing layer
pipeline, chunked whole-slot blocking, a chunked pipeline, and a paced
chunked pipeline. All three layer pipelines restore one layer ahead.
The two unpaced chunked arms use the same weight chunk size, compute launches,
and host policy of admitting one layer at a time. Chunking alone enqueues
the short kernels for a layer without waiting between them. Pacing waits for each resumed
compute launch to complete and gives any already-due active steps a chance
to submit before dispatching the next one. This is a scheduling mechanism.
The resulting delay is measured and still depends on GPU scheduling and
the work already queued on the active stream.

Compare `whole-chunked` with `layer-chunked` to measure the contribution of
prefetch over chunking alone. The paired resume summary reports per-repeat
wall-time savings and wins. Positive savings favor prefetch. The benchmark
reports matched-band and all-trial results, and counts fast, slow, and mixed
trials per mode.

The original 80 ms window remains. The resume-plus-tail window starts at
the scheduled resume arrival and ends 40 ms after the slowest resume
finishes in that repeat. All arms use the same arrival window and include
each selected step's full response time, including completion after the
window. The `resume-window` record logs both bounds. A repeat that runs past
the available arrival schedule remains in the original summaries. It is
flagged and omitted from the resume-plus-tail summaries. Increase active
steps if the output reports truncated windows.

Compare p95/p99 submit-to-start and active response, resumed wall time,
and joint completion rate. Start with 16 MiB chunks. Repeat at 8 or 32 MiB
with the same offered load and request sizes to measure launch overhead
against interference.
