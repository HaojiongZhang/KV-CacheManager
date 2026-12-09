#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace kv {

using RequestId = std::uint64_t;
using BlockId = std::uint64_t;
using Slot = std::size_t;

struct Layout {
    std::size_t tokens_per_page = 16;
    std::size_t kv_heads = 8;
    std::size_t head_dimension = 128;
    std::size_t element_bytes = 2;
    std::size_t layers = 1;
    bool packed = false;

    std::size_t page_bytes() const;
    std::size_t layers_per_slot() const { return packed ? layers : 1; }
    std::size_t slot_bytes() const;
};

struct PoolShape {
    std::size_t page_bytes;
    std::size_t gpu_slots;
    std::size_t host_slots;

    std::size_t gpu_bytes() const;
    std::size_t host_bytes() const;
};

enum class Direction { Offload, Restore };
enum class Residency { Gpu, Offloading, Host, Restoring };

struct Transfer {
    BlockId block;
    Slot gpu_slot;
    Slot host_slot;
};

class Backend {
public:
    virtual ~Backend() = default;
    PoolShape shape() const { return shape_; }
    virtual const char* name() const = 0;

    // Each call returns only after all writes are complete. A backend error is
    // terminal for the cache. Destruction must drain outstanding pool access.
    virtual void copy(Direction direction, const std::vector<Transfer>& plan) = 0;
    virtual void upload(Slot slot, const std::byte* page) = 0;
    virtual void download(Slot slot, std::byte* page) = 0;
    virtual void download_range(Slot slot, std::size_t offset, std::size_t bytes, std::byte* page);
    virtual void* gpu_address(Slot slot) = 0;

protected:
    explicit Backend(PoolShape shape) : shape_(shape) {}
    PoolShape shape_;
};

std::unique_ptr<Backend> make_cpu_backend(PoolShape shape);
#ifdef KV_WITH_CUDA
std::unique_ptr<Backend> make_cuda_backend(PoolShape shape, bool prefer_batch = true);
#endif

struct Block {
    BlockId id;
    RequestId request;
    std::size_t layer;
    Residency residency;
    std::optional<Slot> gpu_slot;
    std::optional<Slot> host_slot;
    std::size_t pins = 0;
    std::size_t slot_offset = 0;
};

struct TransferStats {
    std::uint64_t pages = 0;
    std::uint64_t batches = 0;
    double seconds = 0;
};

struct CapacityError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Call from one host thread. Logical blocks are indexed in token-page, then
// layer order. Packed layouts share one physical slot across those layers.
class Cache {
public:
    using Initializer = std::function<void(const Block&, std::byte*, std::size_t)>;

    Cache(Layout layout, std::unique_ptr<Backend> backend);

    void start(RequestId id);
    // The initializer fills one layer page and must not reenter the cache.
    void append(RequestId id, std::size_t token_pages, const Initializer& initialize);
    void pause(RequestId id);
    void resume(RequestId id);
    void finish(RequestId id);
    void ensure_gpu_free(std::size_t slots);  // Counts physical slots.

    Block block(RequestId id, std::size_t index) const;
    std::size_t block_count(RequestId id) const;
    bool active(RequestId id) const;
    std::vector<std::byte> read(RequestId id, std::size_t index);
    void* pin(RequestId id, std::size_t index);
    // Release only after all GPU work using the pinned address has completed.
    void unpin(RequestId id, std::size_t index);

    std::size_t gpu_free() const { return gpu_free_.size(); }
    std::size_t host_free() const { return host_free_.size(); }
    TransferStats offloads() const { return offloads_; }
    TransferStats restores() const { return restores_; }

private:
    struct Request {
        std::vector<Block> blocks;
        std::vector<std::size_t> layer_pins;
        std::uint64_t last_access = 0;
        bool active = true;
    };

    void check_backend() const;
    void touch(Request& request);
    static bool pinned(const Request& request);
    static void require_readable(const Request& request, const Block& block);
    Block layer_view(const Block& slot, std::size_t index, std::size_t pins) const;
    void make_room(std::size_t slots, const Request* excluded);
    void move(Direction direction, const std::vector<Block*>& blocks);

    Layout layout_;
    std::unique_ptr<Backend> backend_;
    std::vector<Slot> gpu_free_;
    std::vector<Slot> host_free_;
    std::unordered_map<RequestId, Request> requests_;
    BlockId next_block_ = 0;
    std::uint64_t clock_ = 0;
    bool failed_ = false;
    TransferStats offloads_;
    TransferStats restores_;
};

}  // namespace kv
