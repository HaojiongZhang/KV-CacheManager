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

The trace prints the token count of the restored request and the number of
tokens moved per direction. Add `--trace-timing` to report synthetic byte
initialization, backend upload and readback calls (including synchronization),
and CPU byte verification separately. The existing Offload and Restore lines
still time transfers between the pools. `Other trace work` is the remainder of
the trace wall time after subtracting those measured phases.

Override `CUDA_LIBDIR` if the toolkit's libraries are outside `$CUDA_HOME/lib64`. The CUDA executable defaults to GPU and accepts `--cpu` to run the same trace through emulation. Multi-page batches use `cudaMemcpyBatchAsync` with a toolkit and driver at version 12.8 or later when the API is available. The per-page mode enqueues one `cudaMemcpyAsync` per page on a single stream. Both modes wait once per logical batch before updating residency. `--per-page` forces the per-page mode on a CUDA build.

## Cache semantics

- A layer page uses `2 × tokens_per_page × kv_heads × head_dimension × element_bytes` bytes. By default a physical slot holds one layer page. With `--packed-cache`, one slot holds all layer pages for a token group, in layer order. The public block indices and IDs still refer to individual layer pages, with `slot_offset` identifying the byte offset within the slot. Logical block IDs survive eviction and restoration.
- A request starts active. Active requests and paused requests with any pinned blocks are protected from eviction. Memory pressure visits paused requests in least-recently-used order and offloads only as many pages as needed. The last request may be partially offloaded. Resuming restores all missing pages before making the request active.
- The manager reserves both slots while a page is moving. A backend call must complete before the source slot returns to the free list. A backend fault stops the cache and reserved slots stay unavailable through teardown. Capacity errors can be retried when slots become available. Restoration requires free GPU slots or enough free host slots to evict another paused request.
- `Cache::pin` returns the layer's GPU address for an active resident block. Callers must wait for GPU work using the address before unpinning. `read` requires callers to release all pins in the shared slot. The control plane runs on one host thread. The initializer fills one layer page and must not call back into the cache.

## Deterministic workload

The default trace creates a two-layer request with noncontiguous slot mappings, pauses it, and offloads it under pressure. Another request takes up the freed capacity. The trace checks that a restore is delayed, releases the competing request, and verifies the original logical IDs and every restored byte. `--pages N` scales the trace's request sizes and both pool capacities. `--tokens-per-page N` sets the physical page size with eight heads, a head dimension of 128, and two-byte elements.

Offload and restore report aggregate host-side time inside the transfer backend, including submission and synchronization. Trace time also includes initialization, metadata operations, and byte verification. Pool allocation is outside the timed trace. CPU emulation timings describe host copies.

The tests exercise capacity exhaustion, active and pinned protection, request-level LRU, partial eviction, failed initialization, and repeated reuse of host and GPU slots. The documented GPU test command runs the same cache tests and trace in both copy modes.
