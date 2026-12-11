#include "cuda_stage3_compute.hpp"

#include <cuda_runtime.h>

namespace kv {
namespace {

constexpr unsigned threads = 256;

__device__ void store_reduction(Stage3Word sum, Stage3Word* shared, Stage3Word* partials,
                                bool accumulate = false) {
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned offset = threads / 2; offset; offset /= 2) {
        if (threadIdx.x < offset) shared[threadIdx.x] += shared[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = shared[0] + (accumulate ? partials[blockIdx.x] : 0U);
    }
}

__global__ void reduce_words(const Stage3Word* input, std::size_t count, const Stage3Word* query,
                             Stage3Word* partials, bool accumulate) {
    __shared__ Stage3Word sums[threads];
    Stage3Word sum = 0;
    const auto scale = *query | 1U;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x) {
        const auto word = input[i];
        sum += word * scale + (word >> 16);
    }
    store_reduction(sum, sums, partials, accumulate);
}

__global__ void reduce_layer_pages(const void* const* pages, std::size_t page_count,
                                    std::size_t page_words, const Stage3Word* query,
                                    Stage3Word* partials) {
    constexpr std::size_t tile_words = 4096;
    __shared__ Stage3Word sums[threads];
    Stage3Word sum = 0;
    const auto scale = *query | 1U;
    const auto tiles_per_page = 1 + (page_words - 1) / tile_words;
    for (std::size_t tile = blockIdx.x; tile < tiles_per_page * page_count; tile += gridDim.x) {
        const auto group = tile / tiles_per_page;
        const auto begin = (tile % tiles_per_page) * tile_words;
        const auto end = (page_words - begin < tile_words) ? page_words : begin + tile_words;
        const auto* page = static_cast<const Stage3Word*>(pages[group]);
        const auto position = static_cast<Stage3Word>(group + 1);
        for (std::size_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
            const auto word = page[i];
            sum += (word * scale + (word >> 16)) * position;
        }
    }
    store_reduction(sum, sums, partials);
}

__global__ void update_query(const Stage3Word* partials, bool use_weights,
                             const Stage3Word* query, Stage3Word* next_query) {
    __shared__ Stage3Word sums[threads];
    const auto i = threadIdx.x;
    sums[i] = partials[i] + (use_weights ? partials[stage3_partials + i] : 0U);
    __syncthreads();
    for (unsigned offset = threads / 2; offset; offset /= 2) {
        if (i < offset) sums[i] += sums[i + offset];
        __syncthreads();
    }
    if (i == 0) *next_query = ((*query ^ sums[0]) * 1664525U) + 1013904223U;
}

}  // namespace

static cudaError_t finish_consumer(const void* weights, std::size_t weight_bytes, Stage3Word* scratch,
                                   const Stage3Word* query, Stage3Word* next_query, cudaStream_t stream,
                                   cudaError_t status) {
    if (status != cudaSuccess) return status;
    if (weight_bytes) {
        reduce_words<<<stage3_partials, threads, 0, stream>>>(static_cast<const Stage3Word*>(weights),
            weight_bytes / sizeof(Stage3Word), query, scratch + stage3_partials, false);
        status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    update_query<<<1, threads, 0, stream>>>(scratch, weight_bytes != 0, query, next_query);
    return cudaGetLastError();
}

cudaError_t launch_stage3_consumer(const void* kv, std::size_t kv_bytes, const void* weights,
                                   std::size_t weight_bytes, Stage3Word* scratch,
                                   const Stage3Word* query, Stage3Word* next_query,
                                   cudaStream_t stream) {
    reduce_words<<<stage3_partials, threads, 0, stream>>>(static_cast<const Stage3Word*>(kv),
        kv_bytes / sizeof(Stage3Word), query, scratch, false);
    return finish_consumer(weights, weight_bytes, scratch, query, next_query, stream, cudaGetLastError());
}

cudaError_t launch_cache_layer_consumer(const void* const* pages, std::size_t page_count,
                                        std::size_t page_bytes, const void* weights,
                                        std::size_t weight_bytes, Stage3Word* scratch,
                                        const Stage3Word* query, Stage3Word* next_query,
                                        cudaStream_t stream) {
    const auto status = launch_cache_layer_pages(pages, page_count, page_bytes, scratch, query, stream);
    return finish_consumer(weights, weight_bytes, scratch, query, next_query, stream, status);
}

cudaError_t launch_cache_layer_pages(const void* const* pages, std::size_t page_count,
                                     std::size_t page_bytes, Stage3Word* scratch,
                                     const Stage3Word* query, cudaStream_t stream) {
    reduce_layer_pages<<<stage3_partials, threads, 0, stream>>>(
        pages, page_count, page_bytes / sizeof(Stage3Word), query, scratch);
    return cudaGetLastError();
}

cudaError_t launch_cache_weight_chunk(const void* weights, std::size_t bytes, Stage3Word* scratch,
                                      const Stage3Word* query, bool accumulate, cudaStream_t stream) {
    reduce_words<<<stage3_partials, threads, 0, stream>>>(static_cast<const Stage3Word*>(weights),
        bytes / sizeof(Stage3Word), query, scratch + stage3_partials, accumulate);
    return cudaGetLastError();
}

cudaError_t finish_cache_layer(Stage3Word* scratch, const Stage3Word* query, Stage3Word* next_query,
                               cudaStream_t stream) {
    update_query<<<1, threads, 0, stream>>>(scratch, true, query, next_query);
    return cudaGetLastError();
}

}  // namespace kv
