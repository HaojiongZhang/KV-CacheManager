#include "cuda_page_copy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace kv {
namespace {

constexpr unsigned threads = 256;
constexpr std::size_t tile_bytes = 32 * 1024;
constexpr std::size_t max_grid_blocks = 65535;

template <typename Word, bool Offload>
__global__ void copy_pages(Word* gpu, Word* host, const CopySlots* slots, std::size_t page_words,
                           std::size_t tiles_per_page, std::size_t total_tiles) {
    constexpr auto tile_words = tile_bytes / sizeof(Word);
    for (std::size_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        const auto entry = slots[tile / tiles_per_page];
        const auto start = (tile % tiles_per_page) * tile_words;
        const auto remaining = page_words - start;
        const auto words = remaining < tile_words ? remaining : tile_words;
        auto* gpu_words = gpu + entry.gpu * page_words + start;
        auto* host_words = host + entry.host * page_words + start;
        const Word* source = Offload ? gpu_words : host_words;
        Word* destination = Offload ? host_words : gpu_words;
        for (std::size_t i = threadIdx.x; i < words; i += blockDim.x) {
            destination[i] = source[i];
        }
    }
}

template <typename Word>
void launch(void* gpu, void* host, const CopySlots* slots, std::size_t page_bytes,
            std::size_t tiles_per_page, std::size_t total_tiles, unsigned grid,
            bool offload, cudaStream_t stream) {
    if (offload) {
        copy_pages<Word, true><<<grid, threads, 0, stream>>>(
            static_cast<Word*>(gpu), static_cast<Word*>(host), slots,
            page_bytes / sizeof(Word), tiles_per_page, total_tiles);
    } else {
        copy_pages<Word, false><<<grid, threads, 0, stream>>>(
            static_cast<Word*>(gpu), static_cast<Word*>(host), slots,
            page_bytes / sizeof(Word), tiles_per_page, total_tiles);
    }
}

}  // namespace

cudaError_t launch_page_copy(void* gpu, void* mapped_host, const CopySlots* slots,
                             std::size_t count, std::size_t page_bytes, bool offload,
                             cudaStream_t stream) {
    const auto tiles_per_page = 1 + (page_bytes - 1) / tile_bytes;
    const auto total_tiles = count * tiles_per_page;
    const auto grid = static_cast<unsigned>(std::min(total_tiles, max_grid_blocks));
    const auto alignment = reinterpret_cast<std::uintptr_t>(gpu) |
                           reinterpret_cast<std::uintptr_t>(mapped_host);
    if (alignment % alignof(uint4) == 0 && page_bytes % sizeof(uint4) == 0) {
        launch<uint4>(gpu, mapped_host, slots, page_bytes, tiles_per_page, total_tiles, grid,
                      offload, stream);
    } else {
        launch<unsigned char>(gpu, mapped_host, slots, page_bytes, tiles_per_page, total_tiles, grid,
                              offload, stream);
    }
    return cudaGetLastError();
}

}  // namespace kv
