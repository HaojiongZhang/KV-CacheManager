#pragma once

#include <cuda_runtime_api.h>

#include <type_traits>
#include <vector>

namespace kv {

#if CUDART_VERSION >= 12080
template <typename Destination, typename... Args>
auto batch_destinations(cudaError_t (*)(Destination*, Args...)) {
    return std::vector<std::remove_cv_t<Destination>>{};
}

using BatchDestinations = decltype(batch_destinations(&cudaMemcpyBatchAsync));
#if CUDART_VERSION >= 13000
using BatchSources = std::vector<const void*>;
#else
using BatchSources = std::vector<void*>;
#endif

inline cudaError_t submit_batch(BatchDestinations& destinations, BatchSources& sources,
                                std::vector<std::size_t>& sizes, cudaMemcpyAttributes& attributes,
                                std::size_t& first, std::size_t& failed, cudaStream_t stream) {
#if CUDART_VERSION >= 13000
    (void)failed;
    return cudaMemcpyBatchAsync(destinations.data(), sources.data(), sizes.data(), sizes.size(),
                                &attributes, &first, 1, stream);
#else
    return cudaMemcpyBatchAsync(destinations.data(), sources.data(), sizes.data(), sizes.size(),
                                &attributes, &first, 1, &failed, stream);
#endif
}
#endif

}  // namespace kv
