#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace kv {

struct CopySlots {
    std::size_t gpu;
    std::size_t host;
};

cudaError_t launch_page_copy(void* gpu, void* mapped_host, const CopySlots* slots,
                             std::size_t count, std::size_t page_bytes, bool offload,
                             cudaStream_t stream);

}  // namespace kv
