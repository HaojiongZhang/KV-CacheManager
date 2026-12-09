#include "paged_kv.hpp"

#include <cuda_runtime_api.h>

#include <cstring>
#include <string>
#include <type_traits>

namespace kv {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

#if CUDART_VERSION >= 12080
// CUDA releases have used different destination pointer qualifiers.
template <typename Destination, typename... Args>
auto batch_destinations(cudaError_t (*)(Destination*, Args...)) {
    return std::vector<std::remove_cv_t<Destination>>{};
}
#endif

class CudaBackend final : public Backend {
public:
    CudaBackend(PoolShape shape, bool prefer_batch) : Backend(shape) {
#if CUDART_VERSION >= 12080
        int driver = 0;
        check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
        use_batch_ = prefer_batch && driver >= 12080;
#else
        (void)prefer_batch;
#endif
        try {
            check(cudaMalloc(&gpu_, shape.gpu_bytes()), "cudaMalloc GPU pool");
            if (shape.host_slots) {
                check(cudaMallocHost(&host_, shape.host_bytes()), "cudaMallocHost offload pool");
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
        return use_batch_ ? "CUDA batch direct copies" : "CUDA per-page direct copies";
    }

    void copy(Direction direction, const std::vector<Transfer>& plan) override {
        if (plan.empty()) return;
        const bool offload = direction == Direction::Offload;
#if CUDART_VERSION >= 12080
        if (use_batch_ && plan.size() > 1) {
            const auto status = batch_copy(offload, plan);
            if (status == cudaSuccess) return;
            if (status != cudaErrorNotSupported) check(status, "cudaMemcpyBatchAsync");
            use_batch_ = false;
        }
#endif
        const auto kind = offload ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        for (const auto& entry : plan) {
            auto* gpu = gpu_address(entry.gpu_slot);
            auto* host = host_address(entry.host_slot);
            check(cudaMemcpyAsync(offload ? host : gpu, offload ? gpu : host,
                                  shape_.page_bytes, kind, stream_), "cudaMemcpyAsync");
        }
        synchronize();
    }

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
    cudaError_t batch_copy(bool offload, const std::vector<Transfer>& plan) {
        auto destinations = batch_destinations(&cudaMemcpyBatchAsync);
#if CUDART_VERSION >= 13000
        std::vector<const void*> sources;
#else
        std::vector<void*> sources;
#endif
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
#if CUDART_VERSION >= 13000
        const auto status = cudaMemcpyBatchAsync(destinations.data(), sources.data(), sizes.data(), plan.size(),
                                    &attributes, &first, 1, stream_);
#else
        std::size_t failed_index = 0;
        const auto status = cudaMemcpyBatchAsync(destinations.data(), sources.data(), sizes.data(), plan.size(),
                                    &attributes, &first, 1, &failed_index, stream_);
#endif
        if (status == cudaSuccess) synchronize();
        return status;
    }
#endif

    void synchronize() {
        check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
    }

    void release() noexcept {
        if (stream_) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
        if (scratch_) cudaFreeHost(scratch_);
        if (host_) cudaFreeHost(host_);
        if (gpu_) cudaFree(gpu_);
    }

    void* gpu_ = nullptr;
    void* host_ = nullptr;
    void* scratch_ = nullptr;
    cudaStream_t stream_ = nullptr;
    bool use_batch_ = false;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(PoolShape shape, bool prefer_batch) {
    return std::make_unique<CudaBackend>(shape, prefer_batch);
}

}  // namespace kv
