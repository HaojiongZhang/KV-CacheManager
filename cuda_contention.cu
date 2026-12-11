#include "cuda_contention.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

namespace kv {
namespace {

using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::duration<double, std::micro>;
using Word = std::uint32_t;
using Sum = unsigned long long;
constexpr unsigned threads = 256;
constexpr unsigned blocks = 1024;
constexpr std::size_t warmups = 5;
constexpr std::size_t samples = 30;
constexpr Sum expected_per_word = 1028;  // Two 0x0101 lanes, with weights 1 and 3.

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

// Stream the resident K/V bytes and write one weighted reduction per CTA.
// This supplies a repeatable memory-bound decode proxy.
__global__ void scan_kv(const Word* kv, std::size_t words, Sum* partials) {
    __shared__ Sum sums[threads];
    Sum local = 0;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += gridDim.x * blockDim.x) {
        const auto pair = kv[i];
        local += (pair & 0xffffU) + 3U * (pair >> 16);
    }
    sums[threadIdx.x] = local;
    __syncthreads();
    for (unsigned offset = threads / 2; offset; offset /= 2) {
        if (threadIdx.x < offset) sums[threadIdx.x] += sums[threadIdx.x + offset];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = sums[0];
}

class ResidentWork {
public:
    explicit ResidentWork(std::size_t bytes) : words_(bytes / sizeof(Word)) {
        if (!words_ || bytes % sizeof(Word) || words_ > std::numeric_limits<Sum>::max() / expected_per_word) {
            throw std::invalid_argument("invalid resident KV size for contention benchmark");
        }
        try {
            check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "create compute stream");
            check(cudaEventCreate(&start_), "create compute start event");
            check(cudaEventCreate(&end_), "create compute completion event");
            check(cudaMalloc(&input_, bytes), "allocate resident KV");
            check(cudaMalloc(&output_, blocks * sizeof(Sum)), "allocate compute checksum");
            check(cudaMemsetAsync(input_, 1, bytes, stream_), "initialize resident KV");
            check(cudaStreamSynchronize(stream_), "wait for resident KV initialization");
        } catch (...) {
            release();
            throw;
        }
    }

    ~ResidentWork() { release(); }
    ResidentWork(const ResidentWork&) = delete;
    ResidentWork& operator=(const ResidentWork&) = delete;

    void enqueue() {
        check(cudaEventRecord(start_, stream_), "record compute start");
        scan_kv<<<blocks, threads, 0, stream_>>>(static_cast<const Word*>(input_), words_,
                                                static_cast<Sum*>(output_));
        check(cudaGetLastError(), "launch resident KV scan");
        check(cudaEventRecord(end_, stream_), "record compute completion");
    }

    void wait() { check(cudaEventSynchronize(end_), "wait for resident KV scan"); }

    double elapsed_us() const {
        float milliseconds = 0;
        check(cudaEventElapsedTime(&milliseconds, start_, end_), "measure resident KV scan");
        return 1000.0 * milliseconds;
    }

    void verify() const {
        std::array<Sum, blocks> partials{};
        check(cudaMemcpy(partials.data(), output_, sizeof(partials), cudaMemcpyDeviceToHost),
              "read resident KV checksum");
        for (std::size_t block = 0; block < blocks; ++block) {
            const auto stride = blocks * threads;
            const auto first = block * threads;
            const auto remainder = words_ % stride;
            const auto tail = remainder > first ? std::min<std::size_t>(remainder - first, threads) : 0;
            const auto words_in_block = words_ / stride * threads + tail;
            if (partials[block] != words_in_block * expected_per_word) {
                throw std::runtime_error("resident KV scan checksum mismatch");
            }
        }
    }

private:
    void release() noexcept {
        if (stream_) cudaStreamSynchronize(stream_);
        if (output_) cudaFree(output_);
        if (input_) cudaFree(input_);
        if (end_) cudaEventDestroy(end_);
        if (start_) cudaEventDestroy(start_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    std::size_t words_;
    void* input_ = nullptr;
    void* output_ = nullptr;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t start_ = nullptr;
    cudaEvent_t end_ = nullptr;
};

struct Timing {
    double restore_us = 0;
    std::optional<double> submission_us;
    double compute_us = 0;
    double total_us = 0;
};

constexpr std::array<const char*, 3> variants{"compute-only", "serialized", "concurrent"};
constexpr std::size_t compute_only = 0;
constexpr std::size_t concurrent = 2;

void summarize(const char* variant, const char* metric, std::array<double, samples> values) {
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    const auto p95 = (95 * values.size() + 99) / 100 - 1;
    std::cout << variant << ' ' << metric << " median " << (values[middle - 1] + values[middle]) / 2
              << " us | p95 " << values[p95] << " us\n";
}

}  // namespace

void run_cuda_contention(Backend& backend, const std::vector<Transfer>& plan,
                         std::size_t resident_bytes, const std::function<void()>& poison_destination,
                         const std::function<void()>& verify_restore) {
    ResidentWork work(resident_bytes);
    const auto run = [&](std::size_t variant) {
        Timing timing;
        const auto start = Clock::now();
        work.enqueue();
        if (variant != concurrent) work.wait();
        if (variant != compute_only) {
            const auto copy_start = Clock::now();
            backend.copy(Direction::Restore, plan);
            timing.restore_us = Microseconds(Clock::now() - copy_start).count();
            timing.submission_us = backend.last_copy_submission_us();
        }
        if (variant == concurrent) work.wait();
        timing.total_us = Microseconds(Clock::now() - start).count();
        timing.compute_us = work.elapsed_us();
        return timing;
    };

    for (std::size_t i = 0; i < warmups; ++i) {
        for (std::size_t mode = 0; mode < variants.size(); ++mode) run(mode);
    }
    work.verify();
    std::array<std::array<Timing, samples>, variants.size()> timings{};
    for (std::size_t i = 0; i < samples; ++i) {
        for (std::size_t j = 0; j < variants.size(); ++j) {
            const auto mode = (i + j) % variants.size();
            timings[mode][i] = run(mode);
        }
    }

    poison_destination();
    run(concurrent);
    verify_restore();
    work.verify();

    std::cout << "Contention backend " << backend.name() << " | " << warmups
              << " warmups per mode | compute and restore data verified\n"
              << "variant,sample,restore_us,restore_submission_us,compute_us,total_us\n"
              << std::fixed << std::setprecision(3);
    for (std::size_t mode = 0; mode < variants.size(); ++mode) {
        std::array<double, samples> compute{}, restore{}, total{};
        for (std::size_t i = 0; i < samples; ++i) {
            const auto& timing = timings[mode][i];
            compute[i] = timing.compute_us;
            restore[i] = timing.restore_us;
            total[i] = timing.total_us;
            std::cout << variants[mode] << ',' << i + 1 << ',';
            if (mode != compute_only) std::cout << timing.restore_us;
            std::cout << ',';
            if (timing.submission_us) std::cout << *timing.submission_us;
            std::cout << ',' << timing.compute_us << ',' << timing.total_us << '\n';
        }
        if (mode != compute_only) summarize(variants[mode], "restore", restore);
        summarize(variants[mode], "compute", compute);
        summarize(variants[mode], "total", total);
    }
}

}  // namespace kv
