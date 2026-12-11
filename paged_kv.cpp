#include "paged_kv.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

namespace kv {

void Backend::copy_exchange(const std::vector<Transfer>& offload, const std::vector<Transfer>& restore,
                            std::size_t, bool) {
    copy(Direction::Offload, offload);
    copy(Direction::Restore, restore);
}
namespace {

std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("KV size overflow");
    }
    return a * b;
}

std::vector<Slot> free_slots(std::size_t count) {
    std::vector<Slot> slots;
    slots.reserve(count);
    while (count > 0) slots.push_back(--count);
    return slots;
}

Slot take(std::vector<Slot>& slots) {
    const auto slot = slots.back();
    slots.pop_back();
    return slot;
}

class CompletedRestore final : public RestoreFence {
public:
    bool ready() const override { return true; }
    void wait() const override {}
    void wait_on(void*) const override {}
};

class CpuBackend final : public Backend {
public:
    explicit CpuBackend(PoolShape shape)
        : Backend(shape), gpu_(shape.gpu_bytes()), host_(shape.host_bytes()) {}

    const char* name() const override { return "CPU emulation"; }
    bool supports_layer_restore() const override { return true; }

    std::unique_ptr<RestoreFence> submit_layer_restore(const std::vector<Transfer>& plan,
                                                        std::size_t offset, std::size_t bytes) override {
        auto complete = std::make_unique<CompletedRestore>();
        for (const auto& entry : plan) {
            auto* gpu = static_cast<std::byte*>(gpu_address(entry.gpu_slot)) + offset;
            auto* host = host_.data() + entry.host_slot * shape_.page_bytes + offset;
            std::memcpy(gpu, host, bytes);
        }
        return complete;
    }

    void copy(Direction direction, const std::vector<Transfer>& plan) override {
        for (const auto& entry : plan) {
            auto* gpu = gpu_.data() + entry.gpu_slot * shape_.page_bytes;
            auto* host = host_.data() + entry.host_slot * shape_.page_bytes;
            if (direction == Direction::Offload) {
                std::memcpy(host, gpu, shape_.page_bytes);
            } else {
                std::memcpy(gpu, host, shape_.page_bytes);
            }
        }
    }

    void upload(Slot slot, const std::byte* page) override {
        std::memcpy(gpu_address(slot), page, shape_.page_bytes);
    }

    void download(Slot slot, std::byte* page) override {
        download_range(slot, 0, shape_.page_bytes, page);
    }

    void download_range(Slot slot, std::size_t offset, std::size_t bytes, std::byte* page) override {
        std::memcpy(page, static_cast<std::byte*>(gpu_address(slot)) + offset, bytes);
    }

    void* gpu_address(Slot slot) override {
        return gpu_.data() + slot * shape_.page_bytes;
    }

private:
    std::vector<std::byte> gpu_;
    std::vector<std::byte> host_;
};

}  // namespace

std::size_t Layout::page_bytes() const {
    if (!tokens_per_page || !kv_heads || !head_dimension || !element_bytes || !layers) {
        throw std::invalid_argument("KV dimensions must be positive");
    }
    auto bytes = multiply(2, tokens_per_page);
    bytes = multiply(bytes, kv_heads);
    bytes = multiply(bytes, head_dimension);
    return multiply(bytes, element_bytes);
}

std::size_t Layout::slot_bytes() const {
    return multiply(page_bytes(), layers_per_slot());
}

std::size_t PoolShape::gpu_bytes() const {
    if (!page_bytes || !gpu_slots) {
        throw std::invalid_argument("GPU slots and page bytes must be positive");
    }
    return multiply(gpu_slots, page_bytes);
}

std::size_t PoolShape::host_bytes() const {
    return multiply(host_slots, page_bytes);
}

std::unique_ptr<Backend> make_cpu_backend(PoolShape shape) {
    return std::make_unique<CpuBackend>(shape);
}

void Backend::download_range(Slot slot, std::size_t offset, std::size_t bytes, std::byte* page) {
    if (offset == 0 && bytes == shape_.page_bytes) {
        download(slot, page);
        return;
    }
    std::vector<std::byte> staging(shape_.page_bytes);
    download(slot, staging.data());
    std::memcpy(page, staging.data() + offset, bytes);
}

Cache::Cache(Layout layout, std::unique_ptr<Backend> backend)
    : layout_(layout), backend_(std::move(backend)) {
    if (!backend_ || backend_->shape().page_bytes != layout_.slot_bytes()) {
        throw std::invalid_argument("KV layout and backend slot sizes must match");
    }
    backend_->shape().gpu_bytes();
    backend_->shape().host_bytes();
    gpu_free_ = free_slots(backend_->shape().gpu_slots);
    host_free_ = free_slots(backend_->shape().host_slots);
}

void Cache::check_backend() const {
    if (failed_) throw std::runtime_error("cache stopped after a backend failure");
}

void Cache::touch(Request& request) {
    request.last_access = ++clock_;
}

bool Cache::pinned(const Request& request) {
    return std::any_of(request.blocks.begin(), request.blocks.end(),
                       [](const Block& block) { return block.pins != 0; });
}

void Cache::require_readable(const Request& request, const Block& block) {
    if (!request.active || block.residency != Residency::Gpu) {
        throw std::logic_error("access requires an active GPU-resident block");
    }
}

Block Cache::layer_view(const Block& slot, std::size_t index, std::size_t pins) const {
    auto block = slot;
    const auto layer_in_slot = index % layout_.layers_per_slot();
    block.id += layer_in_slot;
    block.layer = index % layout_.layers;
    block.slot_offset = layer_in_slot * layout_.page_bytes();
    block.pins = pins;
    return block;
}

void Cache::start(RequestId id) {
    check_backend();
    auto [it, inserted] = requests_.try_emplace(id);
    if (!inserted) throw std::logic_error("request already exists");
    touch(it->second);
}

void Cache::append(RequestId id, std::size_t token_pages, const Initializer& initialize) {
    check_backend();
    auto& request = requests_.at(id);
    if (!request.active) throw std::logic_error("resume the request before appending");
    if (request.pending) throw std::logic_error("wait for resume before appending");
    const auto count = multiply(token_pages, layout_.layers);
    if (!count) return;
    const auto layers_per_slot = layout_.layers_per_slot();
    const auto slots = count / layers_per_slot;
    if (slots > backend_->shape().gpu_slots - request.blocks.size()) {
        throw CapacityError("request would exceed GPU capacity");
    }
    if (count > std::numeric_limits<BlockId>::max() - next_block_) {
        throw std::overflow_error("logical block IDs exhausted");
    }

    const auto first = request.blocks.size();
    const auto first_layer = request.layer_pins.size();
    request.blocks.reserve(first + slots);
    request.layer_pins.reserve(first_layer + count);
    const auto layer_bytes = layout_.page_bytes();
    std::vector<std::byte> page(layout_.slot_bytes());
    make_room(slots, &request);

    try {
        for (std::size_t i = 0; i < slots; ++i) {
            const Block block{next_block_, id, 0, Residency::Gpu, gpu_free_.back(), std::nullopt};
            for (std::size_t layer = 0; layer < layers_per_slot; ++layer) {
                const auto view = layer_view(block, first_layer + i * layers_per_slot + layer, 0);
                ++next_block_;
                initialize(view, page.data() + view.slot_offset, layer_bytes);
            }
            const auto slot = take(gpu_free_);
            try {
                backend_->upload(slot, page.data());
            } catch (...) {
                failed_ = true;
                throw;
            }
            request.blocks.push_back(block);
        }
    } catch (...) {
        if (!failed_) {
            while (request.blocks.size() > first) {
                gpu_free_.push_back(*request.blocks.back().gpu_slot);
                request.blocks.pop_back();
            }
        }
        throw;
    }
    request.layer_pins.resize(first_layer + count);
    touch(request);
}

void Cache::pause(RequestId id) {
    check_backend();
    auto& request = requests_.at(id);
    if (request.pending) throw std::logic_error("wait for resume before pausing");
    request.active = false;
}

void Cache::resume(RequestId id) {
    check_backend();
    auto& request = requests_.at(id);
    if (request.pending) {
        wait_resume(id);
        return;
    }
    std::vector<Block*> missing;
    for (auto& block : request.blocks) {
        if (block.residency == Residency::Host) missing.push_back(&block);
    }
    make_room(missing.size(), &request);
    move(Direction::Restore, missing);
    request.active = true;
    touch(request);
}

void Cache::resume_swap(RequestId id, std::size_t chunk_slots) {
    check_backend();
    if (!chunk_slots) throw std::invalid_argument("swap chunk must contain at least one slot");
    auto& request = requests_.at(id);
    if (gpu_free() || request.pending) {
        resume(id);
        return;
    }
    std::vector<Block*> incoming;
    for (auto& slot : request.blocks) {
        if (slot.residency == Residency::Host) incoming.push_back(&slot);
    }
    if (incoming.empty()) {
        resume(id);
        return;
    }
    if (incoming.size() > backend_->shape().gpu_slots) throw CapacityError("GPU pool is too small");
    auto victims = select_victims(incoming.size(), &request);
    std::vector<Transfer> offload, restore;
    offload.reserve(victims.size());
    restore.reserve(victims.size());
    for (std::size_t i = 0; i < victims.size(); ++i) {
        const auto gpu = *victims[i]->gpu_slot;
        offload.push_back({victims[i]->id, gpu, host_free_[host_free_.size() - 1 - i]});
        restore.push_back({incoming[i]->id, gpu, *incoming[i]->host_slot});
    }
    const auto start = std::chrono::steady_clock::now();
    try {
        backend_->copy_exchange(offload, restore, chunk_slots, true);
    } catch (...) {
        failed_ = true;
        throw;
    }
    // The cache is single-threaded. Publish the exchange only after both
    // streams drain, and keep these GPU slots off the free list throughout.
    host_free_.resize(host_free_.size() - victims.size());
    for (std::size_t i = 0; i < victims.size(); ++i) {
        victims[i]->gpu_slot.reset();
        victims[i]->host_slot = offload[i].host_slot;
        victims[i]->residency = Residency::Host;
        host_free_.push_back(restore[i].host_slot);
        incoming[i]->host_slot.reset();
        incoming[i]->gpu_slot = restore[i].gpu_slot;
        incoming[i]->residency = Residency::Gpu;
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto batches = 1 + (victims.size() - 1) / chunk_slots;
    for (auto* stats : {&offloads_, &restores_}) {
        stats->pages += victims.size();
        stats->batches += batches;
        stats->seconds += elapsed;  // Shared wall span for this exchange.
    }
    request.active = true;
    touch(request);
}

void Cache::begin_resume(RequestId id, std::size_t lookahead) {
    check_backend();
    auto& request = requests_.at(id);
    if (!layout_.packed || !backend_->supports_layer_restore()) {
        throw std::logic_error("layer resume requires a packed cache and a layer-copy backend");
    }
    if (request.pending) throw std::logic_error("request is already restoring");
    auto pending = std::make_unique<PendingResume>();
    pending->lookahead = std::min(lookahead, layout_.layers - 1);
    for (std::size_t i = 0; i < request.blocks.size(); ++i) {
        if (request.blocks[i].residency == Residency::Host) pending->slots.push_back(i);
    }
    if (pending->slots.empty()) {
        request.active = true;
        touch(request);
        return;
    }

    pending->plan.reserve(pending->slots.size());
    pending->layers.reserve(layout_.layers);
    make_room(pending->slots.size(), &request);
    for (const auto i : pending->slots) {
        auto& slot = request.blocks[i];
        slot.gpu_slot = take(gpu_free_);
        slot.residency = Residency::Restoring;
        pending->plan.push_back({slot.id, *slot.gpu_slot, *slot.host_slot});
    }
    pending->started = std::chrono::steady_clock::now();
    request.pending = std::move(pending);
    request.active = true;
    submit_through(*request.pending, request.pending->lookahead);
    touch(request);
}

void Cache::submit_through(PendingResume& pending, std::size_t layer) {
    const auto bytes = layout_.page_bytes();
    try {
        while (pending.layers.size() <= layer) {
            pending.layers.push_back(backend_->submit_layer_restore(
                pending.plan, pending.layers.size() * bytes, bytes));
        }
    } catch (...) {
        failed_ = true;
        throw;
    }
}

void Cache::commit_resume(Request& request) {
    const auto& pending = *request.pending;
    for (const auto i : pending.slots) {
        auto& slot = request.blocks[i];
        host_free_.push_back(*slot.host_slot);
        slot.host_slot.reset();
        slot.residency = Residency::Gpu;
    }
    restores_.seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - pending.started).count();
    restores_.pages += pending.slots.size();
    restores_.batches += pending.layers.size();
    request.pending.reset();
}

bool Cache::poll_resume(RequestId id) {
    check_backend();
    auto& request = requests_.at(id);
    if (!request.pending) return true;
    const auto& fences = request.pending->layers;
    if (fences.size() != layout_.layers) return false;
    try {
        if (!fences.back()->ready()) return false;
    } catch (...) {
        failed_ = true;
        throw;
    }
    commit_resume(request);
    return true;
}

void Cache::wait_resume(RequestId id) {
    check_backend();
    auto& request = requests_.at(id);
    if (!request.pending) return;
    submit_through(*request.pending, layout_.layers - 1);
    try {
        request.pending->layers.back()->wait();
    } catch (...) {
        failed_ = true;
        throw;
    }
    commit_resume(request);
}

void Cache::finish(RequestId id) {
    check_backend();
    const auto& request = requests_.at(id);
    if (pinned(request)) throw std::logic_error("cannot finish a pinned request");
    wait_resume(id);
    for (const auto& block : request.blocks) {
        if (block.gpu_slot) gpu_free_.push_back(*block.gpu_slot);
        if (block.host_slot) host_free_.push_back(*block.host_slot);
    }
    requests_.erase(id);
}

void Cache::ensure_gpu_free(std::size_t slots) {
    check_backend();
    make_room(slots, nullptr);
}

void Cache::make_room(std::size_t slots, const Request* excluded) {
    if (slots <= gpu_free()) return;
    if (slots > backend_->shape().gpu_slots) throw CapacityError("GPU pool is too small");
    move(Direction::Offload, select_victims(slots - gpu_free(), excluded));
}

std::vector<Block*> Cache::select_victims(std::size_t deficit, const Request* excluded) {
    if (deficit > host_free()) throw CapacityError("host pool is too small to offload");

    std::vector<Request*> candidates;
    for (auto& entry : requests_) {
        auto& request = entry.second;
        if (&request != excluded && !request.active && !request.pending && !pinned(request)) {
            candidates.push_back(&request);
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Request* a, const Request* b) {
        return a->last_access < b->last_access;
    });

    std::vector<Block*> victims;
    victims.reserve(deficit);
    for (auto* request : candidates) {
        for (auto& block : request->blocks) {
            if (block.residency != Residency::Gpu) continue;
            victims.push_back(&block);
            if (victims.size() == deficit) {
                return victims;
            }
        }
    }
    throw CapacityError("insufficient evictable GPU blocks");
}

void Cache::move(Direction direction, const std::vector<Block*>& blocks) {
    if (blocks.empty()) return;

    const bool offload = direction == Direction::Offload;
    std::vector<Transfer> plan;
    plan.reserve(blocks.size());
    for (auto* block : blocks) {
        if (offload) {
            block->host_slot = take(host_free_);
            block->residency = Residency::Offloading;
        } else {
            block->gpu_slot = take(gpu_free_);
            block->residency = Residency::Restoring;
        }
        plan.push_back({block->id, *block->gpu_slot, *block->host_slot});
    }

    const auto start = std::chrono::steady_clock::now();
    try {
        backend_->copy(direction, plan);
    } catch (...) {
        failed_ = true;
        throw;
    }
    auto& stats = offload ? offloads_ : restores_;
    stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    stats.pages += plan.size();
    ++stats.batches;

    // The backend has completed all writes. Release source slots only now.
    for (auto* block : blocks) {
        if (offload) {
            gpu_free_.push_back(*block->gpu_slot);
            block->gpu_slot.reset();
            block->residency = Residency::Host;
        } else {
            host_free_.push_back(*block->host_slot);
            block->host_slot.reset();
            block->residency = Residency::Gpu;
        }
    }
}

Block Cache::block(RequestId id, std::size_t index) const {
    check_backend();
    const auto& request = requests_.at(id);
    return layer_view(request.blocks.at(index / layout_.layers_per_slot()), index,
                      request.layer_pins.at(index));
}

std::size_t Cache::block_count(RequestId id) const {
    check_backend();
    return requests_.at(id).layer_pins.size();
}

bool Cache::active(RequestId id) const {
    check_backend();
    return requests_.at(id).active;
}

std::vector<std::byte> Cache::read(RequestId id, std::size_t index) {
    check_backend();
    auto& request = requests_.at(id);
    const auto& slot = request.blocks.at(index / layout_.layers_per_slot());
    require_readable(request, slot);
    if (slot.pins) throw std::logic_error("wait for GPU users before reading a pinned slot");
    const auto block = layer_view(slot, index, 0);
    std::vector<std::byte> bytes(layout_.page_bytes());
    try {
        backend_->download_range(*block.gpu_slot, block.slot_offset, bytes.size(), bytes.data());
    } catch (...) {
        failed_ = true;
        throw;
    }
    touch(request);
    return bytes;
}

void* Cache::pin(RequestId id, std::size_t index) {
    check_backend();
    auto& request = requests_.at(id);
    auto& slot = request.blocks.at(index / layout_.layers_per_slot());
    require_readable(request, slot);
    return pin_address(request, slot, index);
}

void* Cache::pin_layer(RequestId id, std::size_t index, void* consumer_stream) {
    check_backend();
    auto& request = requests_.at(id);
    auto& slot = request.blocks.at(index / layout_.layers_per_slot());
    if (!request.pending || slot.residency != Residency::Restoring) {
        require_readable(request, slot);
        return pin_address(request, slot, index);
    }
    const auto layer = index % layout_.layers;
    order_layer(*request.pending, layer, consumer_stream);
    return pin_address(request, slot, index);
}

void Cache::order_layer(PendingResume& pending, std::size_t layer, void* consumer_stream) {
    submit_through(pending, layer);
    try {
        pending.layers[layer]->wait_on(consumer_stream);
    } catch (...) {
        failed_ = true;
        throw;
    }
    submit_through(pending, layer + std::min(pending.lookahead, layout_.layers - 1 - layer));
}

std::vector<void*> Cache::pin_layer_pages(RequestId id, std::size_t layer, void* consumer_stream) {
    check_backend();
    auto& request = requests_.at(id);
    if (!request.active) throw std::logic_error("layer access requires an active request");
    if (layer >= layout_.layers) throw std::out_of_range("layer index out of range");
    const auto groups = request.layer_pins.size() / layout_.layers;
    const auto layers_per_slot = layout_.layers_per_slot();
    const auto page_bytes = layout_.page_bytes();
    std::vector<void*> addresses;
    addresses.reserve(groups);
    for (std::size_t group = 0; group < groups; ++group) {
        const auto index = group * layout_.layers + layer;
        const auto& slot = request.blocks[index / layers_per_slot];
        if (!(request.pending && slot.residency == Residency::Restoring)) require_readable(request, slot);
        if (slot.pins == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("block pin count exhausted");
        }
        const auto offset = (index % layers_per_slot) * page_bytes;
        addresses.push_back(static_cast<std::byte*>(backend_->gpu_address(*slot.gpu_slot)) + offset);
    }
    if (request.pending) order_layer(*request.pending, layer, consumer_stream);
    for (std::size_t group = 0; group < groups; ++group) {
        const auto index = group * layout_.layers + layer;
        ++request.blocks[index / layers_per_slot].pins;
        ++request.layer_pins[index];
    }
    touch(request);
    return addresses;
}

void* Cache::pin_address(Request& request, Block& slot, std::size_t index) {
    if (slot.pins == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("block pin count exhausted");
    }
    const auto block = layer_view(slot, index, 0);
    auto* address = static_cast<std::byte*>(backend_->gpu_address(*block.gpu_slot)) + block.slot_offset;
    ++slot.pins;
    ++request.layer_pins.at(index);
    touch(request);
    return address;
}

void Cache::unpin(RequestId id, std::size_t index) {
    check_backend();
    auto& request = requests_.at(id);
    auto& pins = request.layer_pins.at(index);
    if (!pins) throw std::logic_error("block has no pin to release");
    --pins;
    --request.blocks.at(index / layout_.layers_per_slot()).pins;
}

}  // namespace kv
