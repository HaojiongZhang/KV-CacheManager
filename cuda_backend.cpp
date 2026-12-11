#include "paged_kv.hpp"
#include "cuda_page_copy.hpp"
#include "cuda_batch_api.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <new>
#include <string>

namespace kv {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

class CudaRestoreFence final : public RestoreFence {
public:
    CudaRestoreFence() {
        check(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming), "cudaEventCreate restore");
    }
    ~CudaRestoreFence() override {
        if (recorded_) cudaEventSynchronize(event_);
        cudaEventDestroy(event_);
    }

    void record(cudaStream_t stream) {
        check(cudaEventRecord(event_, stream), "cudaEventRecord restore");
        recorded_ = true;
    }

    bool ready() const override {
        const auto status = cudaEventQuery(event_);
        if (status == cudaErrorNotReady) return false;
        check(status, "cudaEventQuery restore");
        return true;
    }

    void wait() const override {
        check(cudaEventSynchronize(event_), "cudaEventSynchronize restore");
    }

    void wait_on(void* consumer_stream) const override {
        check(cudaStreamWaitEvent(static_cast<cudaStream_t>(consumer_stream), event_, 0),
              "cudaStreamWaitEvent restore");
    }

#if CUDART_VERSION >= 12080
    BatchDestinations destinations;
    BatchSources sources;
    std::vector<std::size_t> sizes;
    cudaMemcpyAttributes attributes{};
    std::size_t first = 0;
    std::size_t failed = 0;
#endif

private:
    cudaEvent_t event_{};
    bool recorded_ = false;
};

class CudaBackend final : public Backend {
public:
    CudaBackend(PoolShape shape, bool prefer_batch, bool gpu_copy)
        : Backend(shape), gpu_copy_(gpu_copy) {
#if CUDART_VERSION >= 12080
        if (prefer_batch && !gpu_copy_) {
            int driver = 0;
            check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
            use_batch_ = driver >= 12080;
        }
#else
        (void)prefer_batch;
#endif
        try {
            check(cudaMalloc(&gpu_, shape.gpu_bytes()), "cudaMalloc GPU pool");
            if (shape.host_slots) {
                check(cudaHostAlloc(&host_, shape.host_bytes(), cudaHostAllocMapped),
                      "cudaHostAlloc offload pool");
                if (gpu_copy_) {
                    check(cudaHostGetDevicePointer(&mapped_host_, host_, 0), "cudaHostGetDevicePointer");
                    descriptor_capacity_ = std::min(shape.gpu_slots, shape.host_slots);
                    if (descriptor_capacity_ > std::numeric_limits<std::size_t>::max() / sizeof(CopySlots)) {
                        throw std::overflow_error("GPU copy descriptor size overflow");
                    }
                    const auto bytes = descriptor_capacity_ * sizeof(CopySlots);
                    check(cudaMallocHost(&host_descriptors_, bytes), "cudaMallocHost copy descriptors");
                    check(cudaMalloc(&device_descriptors_, bytes), "cudaMalloc copy descriptors");
                }
            }
            check(cudaMallocHost(&scratch_, shape.page_bytes), "cudaMallocHost verification page");
            check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        } catch (...) {
            release();
            throw;
        }
    }

    ~CudaBackend() override { release(); }

    const char* name() const override {
        if (gpu_copy_) return "CUDA GPU gather/scatter";
        return use_batch_ ? "CUDA batch direct copies" : "CUDA per-page direct copies";
    }

    std::optional<double> last_copy_submission_us() const override { return last_submission_us_; }
    bool supports_layer_restore() const override { return !gpu_copy_; }

    std::unique_ptr<RestoreFence> submit_layer_restore(const std::vector<Transfer>& plan,
                                                        std::size_t offset, std::size_t bytes) override {
        if (gpu_copy_) throw std::logic_error("layer restore requires CUDA DMA");
        return enqueue_dma(false, plan.data(), plan.size(), offset, bytes, stream_);
    }

    void copy_exchange(const std::vector<Transfer>& offload, const std::vector<Transfer>& restore,
                       std::size_t chunk_slots, bool reuse_slots) override {
        if (gpu_copy_) throw std::logic_error("exchange requires CUDA DMA");
        if (!chunk_slots || offload.size() != restore.size()) {
            throw std::invalid_argument("invalid exchange plan");
        }
        if (offload.empty()) return;
        if (!offload_stream_) {
            check(cudaStreamCreateWithFlags(&offload_stream_, cudaStreamNonBlocking), "create offload stream");
        }
        const auto chunks = 1 + (offload.size() - 1) / chunk_slots;
        std::vector<std::unique_ptr<CudaRestoreFence>> evicted, restored;
        evicted.reserve(chunks);
        restored.reserve(chunks);
        try {
            for (std::size_t begin = 0; begin < offload.size();) {
                const auto count = std::min(chunk_slots, offload.size() - begin);
                evicted.push_back(enqueue_dma(true, offload.data() + begin, count, 0,
                                              shape_.page_bytes, offload_stream_));
                if (reuse_slots) evicted.back()->wait_on(stream_);
                restored.push_back(enqueue_dma(false, restore.data() + begin, count, 0,
                                               shape_.page_bytes, stream_));
                begin += count;
            }
            evicted.back()->wait();
            restored.back()->wait();
        } catch (...) {
            cudaStreamSynchronize(offload_stream_);
            cudaStreamSynchronize(stream_);
            throw;
        }
    }

    void copy(Direction direction, const std::vector<Transfer>& plan) override {
        last_submission_us_.reset();
        if (plan.empty()) return;
        const auto start = Clock::now();
        const bool offload = direction == Direction::Offload;
        if (gpu_copy_) {
            enqueue_gpu_copy(offload, plan);
            finish_copy(start);
            return;
        }
#if CUDART_VERSION >= 12080
        if (use_batch_ && plan.size() > 1) {
            const auto status = batch_copy(offload, plan, start);
            if (status == cudaSuccess) return;
            if (status != cudaErrorNotSupported) check(status, "cudaMemcpyBatchAsync");
            use_batch_ = false;
        }
#endif
        enqueue_dma_copies(offload, plan);
        finish_copy(start);
    }

    void reference_copy(Direction direction, const std::vector<Transfer>& plan) override {
        enqueue_dma_copies(direction == Direction::Offload, plan);
        synchronize();
    }

private:
    using Clock = std::chrono::steady_clock;

    std::unique_ptr<CudaRestoreFence> enqueue_dma(bool offload, const Transfer* plan, std::size_t count,
                                                 std::size_t offset, std::size_t bytes, cudaStream_t stream) {
        auto done = std::make_unique<CudaRestoreFence>();
        try {
#if CUDART_VERSION >= 12080
            if (use_batch_ && count > 1) {
                done->destinations.reserve(count);
                done->sources.reserve(count);
                done->sizes.assign(count, bytes);
                for (std::size_t i = 0; i < count; ++i) {
                    const auto& entry = plan[i];
                    auto* gpu = static_cast<std::byte*>(gpu_address(entry.gpu_slot)) + offset;
                    auto* host = static_cast<std::byte*>(host_address(entry.host_slot)) + offset;
                    done->destinations.push_back(offload ? host : gpu);
                    done->sources.push_back(offload ? gpu : host);
                }
                done->attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
                const auto status = submit_batch(done->destinations, done->sources, done->sizes,
                                                 done->attributes, done->first, done->failed, stream);
                if (status == cudaSuccess) {
                    done->record(stream);
                    return done;
                }
                if (status != cudaErrorNotSupported) check(status, "cudaMemcpyBatchAsync queued DMA");
                use_batch_ = false;
            }
#endif

            const auto kind = offload ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
            for (std::size_t i = 0; i < count; ++i) {
                auto* gpu = static_cast<std::byte*>(gpu_address(plan[i].gpu_slot)) + offset;
                auto* host = static_cast<std::byte*>(host_address(plan[i].host_slot)) + offset;
                check(cudaMemcpyAsync(offload ? host : gpu, offload ? gpu : host, bytes, kind, stream),
                      "cudaMemcpyAsync queued DMA");
            }
            done->record(stream);
            return done;
        } catch (...) {
            // Submission can fail after work has referenced this fence's arrays.
            cudaStreamSynchronize(stream);
            throw;
        }
    }

    void enqueue_dma_copies(bool offload, const std::vector<Transfer>& plan) {
        const auto kind = offload ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        for (const auto& entry : plan) {
            auto* gpu = gpu_address(entry.gpu_slot);
            auto* host = host_address(entry.host_slot);
            check(cudaMemcpyAsync(offload ? host : gpu, offload ? gpu : host,
                                  shape_.page_bytes, kind, stream_), "cudaMemcpyAsync");
        }
    }

    void enqueue_gpu_copy(bool offload, const std::vector<Transfer>& plan) {
        if (plan.size() > descriptor_capacity_) {
            throw std::invalid_argument("GPU copy plan exceeds descriptor capacity");
        }
        auto* slots = static_cast<CopySlots*>(host_descriptors_);
        for (std::size_t i = 0; i < plan.size(); ++i) {
            new (slots + i) CopySlots{plan[i].gpu_slot, plan[i].host_slot};
        }
        check(cudaMemcpyAsync(device_descriptors_, host_descriptors_, plan.size() * sizeof(CopySlots),
                              cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync copy descriptors");
        check(launch_page_copy(gpu_, mapped_host_, static_cast<const CopySlots*>(device_descriptors_),
                               plan.size(), shape_.page_bytes, offload, stream_),
              "launch CUDA gather/scatter");
    }

    void finish_copy(Clock::time_point start) {
        last_submission_us_ = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        synchronize();
    }

public:
    void upload(Slot slot, const std::byte* page) override {
        std::memcpy(scratch_, page, shape_.page_bytes);
        check(cudaMemcpyAsync(gpu_address(slot), scratch_, shape_.page_bytes,
                              cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync upload");
        synchronize();
    }

    void download(Slot slot, std::byte* page) override {
        download_range(slot, 0, shape_.page_bytes, page);
    }

    void download_range(Slot slot, std::size_t offset, std::size_t bytes, std::byte* page) override {
        const auto* source = static_cast<const std::byte*>(gpu_address(slot)) + offset;
        check(cudaMemcpyAsync(scratch_, source, bytes,
                              cudaMemcpyDeviceToHost, stream_), "cudaMemcpyAsync download");
        synchronize();
        std::memcpy(page, scratch_, bytes);
    }

    void* gpu_address(Slot slot) override {
        return static_cast<std::byte*>(gpu_) + slot * shape_.page_bytes;
    }

private:
    void* host_address(Slot slot) {
        return static_cast<std::byte*>(host_) + slot * shape_.page_bytes;
    }

#if CUDART_VERSION >= 12080
    cudaError_t batch_copy(bool offload, const std::vector<Transfer>& plan, Clock::time_point start) {
        BatchDestinations destinations;
        BatchSources sources;
        std::vector<std::size_t> sizes(plan.size(), shape_.page_bytes);
        destinations.reserve(plan.size());
        sources.reserve(plan.size());
        for (const auto& entry : plan) {
            auto* gpu = gpu_address(entry.gpu_slot);
            auto* host = host_address(entry.host_slot);
            destinations.push_back(offload ? host : gpu);
            sources.push_back(offload ? gpu : host);
        }
        cudaMemcpyAttributes attributes{};
        attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        std::size_t first = 0;
        std::size_t failed_index = 0;
        const auto status = submit_batch(destinations, sources, sizes, attributes, first, failed_index, stream_);
        if (status == cudaSuccess) finish_copy(start);
        return status;
    }
#endif

    void synchronize() {
        check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
    }

    void release() noexcept {
        if (offload_stream_) {
            cudaStreamSynchronize(offload_stream_);
            cudaStreamDestroy(offload_stream_);
        }
        if (stream_) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
        if (scratch_) cudaFreeHost(scratch_);
        if (device_descriptors_) cudaFree(device_descriptors_);
        if (host_descriptors_) cudaFreeHost(host_descriptors_);
        if (host_) cudaFreeHost(host_);
        if (gpu_) cudaFree(gpu_);
    }

    void* gpu_ = nullptr;
    void* host_ = nullptr;
    void* mapped_host_ = nullptr;
    void* host_descriptors_ = nullptr;
    void* device_descriptors_ = nullptr;
    std::size_t descriptor_capacity_ = 0;
    void* scratch_ = nullptr;
    cudaStream_t offload_stream_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool use_batch_ = false;
    bool gpu_copy_;
    std::optional<double> last_submission_us_;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(PoolShape shape, bool prefer_batch, bool gpu_copy) {
    return std::make_unique<CudaBackend>(shape, prefer_batch, gpu_copy);
}

}  // namespace kv
