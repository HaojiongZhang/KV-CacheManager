#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace kv {

using Stage3Word = std::uint32_t;
inline constexpr std::size_t stage3_partials = 256;

cudaError_t launch_stage3_consumer(const void* kv, std::size_t kv_bytes, const void* weights,
                                   std::size_t weight_bytes, Stage3Word* scratch,
                                   const Stage3Word* query, Stage3Word* next_query,
                                   cudaStream_t stream);

cudaError_t launch_cache_layer_consumer(const void* const* pages, std::size_t page_count,
                                        std::size_t page_bytes, const void* weights,
                                        std::size_t weight_bytes, Stage3Word* scratch,
                                        const Stage3Word* query, Stage3Word* next_query,
                                        cudaStream_t stream);

cudaError_t launch_cache_layer_pages(const void* const* pages, std::size_t page_count,
                                    std::size_t page_bytes, Stage3Word* scratch,
                                    const Stage3Word* query, cudaStream_t stream);
cudaError_t launch_cache_weight_chunk(const void* weights, std::size_t bytes, Stage3Word* scratch,
                                      const Stage3Word* query, bool accumulate, cudaStream_t stream);
cudaError_t finish_cache_layer(Stage3Word* scratch, const Stage3Word* query, Stage3Word* next_query,
                               cudaStream_t stream);

}  // namespace kv
