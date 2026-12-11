#pragma once

#include <cstddef>
#include <cstdint>
#include <chrono>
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

class RestoreFence {
public:
    virtual ~RestoreFence() = default;
    virtual bool ready() const = 0;
    virtual void wait() const = 0;
    // A CUDA backend accepts a cudaStream_t handle. nullptr is the default stream.
    virtual void wait_on(void* consumer_stream) const = 0;
};

class Backend {
public:
    virtual ~Backend() = default;
    PoolShape shape() const { return shape_; }
    virtual const char* name() const = 0;

    // Each call returns only after all writes are complete. A backend error is
    // terminal for the cache. Destruction must drain outstanding pool access.
    virtual void copy(Direction direction, const std::vector<Transfer>& plan) = 0;
    // Corresponding chunks may share GPU slots when reuse_slots is true.
    // Both host ranges must be disjoint. Return after both directions drain.
    virtual void copy_exchange(const std::vector<Transfer>& offload, const std::vector<Transfer>& restore,
                               std::size_t chunk_slots, bool reuse_slots);
    virtual void reference_copy(Direction direction, const std::vector<Transfer>& plan) {
        copy(direction, plan);
    }
    virtual std::optional<double> last_copy_submission_us() const { return std::nullopt; }
    virtual bool supports_layer_restore() const { return false; }
    virtual std::unique_ptr<RestoreFence> submit_layer_restore(const std::vector<Transfer>&,
                                                               std::size_t, std::size_t) {
        throw std::logic_error("backend does not support layer restore");
    }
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
std::unique_ptr<Backend> make_cuda_backend(PoolShape shape, bool prefer_batch = true,
                                           bool gpu_copy = false);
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
    // At a full pool, exchange whole victim slots in chunks before admitting
    // this request. Other capacity cases use the regular resume path.
    void resume_swap(RequestId id, std::size_t chunk_slots);
    // Opt-in packed restore. A lookahead of one submits layers 0 and 1.
    // Shared slots remain reserved until the final layer completes.
    void begin_resume(RequestId id, std::size_t lookahead = 1);
    bool poll_resume(RequestId id);
    void wait_resume(RequestId id);
    void finish(RequestId id);
    void ensure_gpu_free(std::size_t slots);  // Counts physical slots.

    Block block(RequestId id, std::size_t index) const;
    std::size_t block_count(RequestId id) const;
    bool active(RequestId id) const;
    std::vector<std::byte> read(RequestId id, std::size_t index);
    void* pin(RequestId id, std::size_t index);
    // Orders reads on consumer_stream after this layer's restore. Access in
    // ascending layer order for one-layer lookahead. Unpin after consumer work.
    void* pin_layer(RequestId id, std::size_t index, void* consumer_stream);
    // Pin one layer across the request in token-page order with one stream wait.
    // Release each returned page with unpin(id, group * layers + layer).
    std::vector<void*> pin_layer_pages(RequestId id, std::size_t layer, void* consumer_stream);
    // Release only after all GPU work using the pinned address has completed.
    void unpin(RequestId id, std::size_t index);

    std::size_t gpu_free() const { return gpu_free_.size(); }
    std::size_t host_free() const { return host_free_.size(); }
    TransferStats offloads() const { return offloads_; }
    TransferStats restores() const { return restores_; }

private:
    struct PendingResume {
        std::vector<std::size_t> slots;
        std::vector<Transfer> plan;
        std::vector<std::unique_ptr<RestoreFence>> layers;
        std::chrono::steady_clock::time_point started;
        std::size_t lookahead = 1;
    };

    struct Request {
        std::vector<Block> blocks;
        std::vector<std::size_t> layer_pins;
        std::uint64_t last_access = 0;
        bool active = true;
        std::unique_ptr<PendingResume> pending;
    };

    void check_backend() const;
    void touch(Request& request);
    static bool pinned(const Request& request);
    static void require_readable(const Request& request, const Block& block);
    Block layer_view(const Block& slot, std::size_t index, std::size_t pins) const;
    void make_room(std::size_t slots, const Request* excluded);
    std::vector<Block*> select_victims(std::size_t deficit, const Request* excluded);
    void move(Direction direction, const std::vector<Block*>& blocks);
    void submit_through(PendingResume& pending, std::size_t layer);
    void order_layer(PendingResume& pending, std::size_t layer, void* consumer_stream);
    void commit_resume(Request& request);
    void* pin_address(Request& request, Block& slot, std::size_t index);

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
