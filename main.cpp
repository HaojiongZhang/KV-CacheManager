#include "paged_kv.hpp"
#ifdef KV_WITH_CUDA
#include "cuda_contention.hpp"
#include <cuda_runtime_api.h>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>

namespace {

struct Options {
#ifdef KV_WITH_CUDA
    bool gpu = true;
#else
    bool gpu = false;
#endif
    bool per_page = false;
    bool gpu_copy = false;
    bool test = false;
    bool packed_cache = false;
    bool async_resume = false;
    bool trace_timing = false;
    std::size_t pages = 1;
    std::size_t tokens = 16;
    std::size_t layers = 2;
    std::size_t transfer_groups = 0;
    std::string_view transfer_layout;
    std::size_t layout_pages = 36;
    std::size_t compute_tokens = 0;
};

void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

template <typename Error, typename Operation>
void expect_error(Operation operation, const char* reason) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(reason);
}

std::size_t positive_number(std::string_view input) {
    std::size_t result = 0;
    const auto parsed = std::from_chars(input.begin(), input.end(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != input.end() || !result) {
        throw std::invalid_argument("expected a positive integer");
    }
    return result;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--cpu") options.gpu = false;
        else if (arg == "--gpu") options.gpu = true;
        else if (arg == "--per-page") options.per_page = true;
        else if (arg == "--gpu-copy") options.gpu_copy = true;
        else if (arg == "--test") options.test = true;
        else if (arg == "--packed-cache") options.packed_cache = true;
        else if (arg == "--async-resume") options.async_resume = true;
        else if (arg == "--trace-timing") options.trace_timing = true;
        else if (arg == "--layout" && i + 1 < argc) {
            options.transfer_layout = argv[++i];
            if (options.transfer_layout != "contiguous" && options.transfer_layout != "adjacent" &&
                options.transfer_layout != "scattered" && options.transfer_layout != "layer-pages" &&
                options.transfer_layout != "packed") {
                throw std::invalid_argument(
                    "--layout must be contiguous, adjacent, scattered, layer-pages, or packed");
            }
        }
        else if ((arg == "--pages" || arg == "--tokens-per-page" || arg == "--layers" ||
                  arg == "--transfer-groups" || arg == "--layout-pages" || arg == "--compute-tokens") &&
                 i + 1 < argc) {
            const auto value = positive_number(argv[++i]);
            if (arg == "--pages") options.pages = value;
            else if (arg == "--tokens-per-page") options.tokens = value;
            else if (arg == "--layers") options.layers = value;
            else if (arg == "--transfer-groups") options.transfer_groups = value;
            else if (arg == "--layout-pages") options.layout_pages = value;
            else options.compute_tokens = value;
        } else {
            throw std::invalid_argument("unknown or incomplete argument " + std::string(arg));
        }
    }
    if (options.gpu_copy && options.per_page) {
        throw std::invalid_argument("choose either --gpu-copy or --per-page");
    }
    if (options.gpu_copy && !options.gpu) {
        throw std::invalid_argument("--gpu-copy requires the CUDA backend");
    }
    if (options.async_resume && (!options.packed_cache || options.gpu_copy || options.test ||
                                 !options.transfer_layout.empty())) {
        throw std::invalid_argument("--async-resume requires a normal --packed-cache trace using CPU or CUDA DMA");
    }
    if (options.compute_tokens && (!options.gpu || options.transfer_layout.empty() || options.test)) {
        throw std::invalid_argument("--compute-tokens requires a CUDA --layout run");
    }
    return options;
}

std::unique_ptr<kv::Backend> make_backend(const Options& options, kv::PoolShape shape) {
    if (!options.gpu) return kv::make_cpu_backend(shape);
#ifdef KV_WITH_CUDA
    return kv::make_cuda_backend(shape, !options.per_page, options.gpu_copy);
#else
    throw std::invalid_argument("GPU support requires make cuda");
#endif
}

using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct TraceTimings {
    Milliseconds initialization{};
    Milliseconds upload{};
    Milliseconds readback{};
    Milliseconds verification{};
    std::size_t upload_calls = 0;
    std::size_t readback_calls = 0;
};

class TimedBackend final : public kv::Backend {
public:
    TimedBackend(std::unique_ptr<kv::Backend> backend, TraceTimings& timings)
        : Backend(backend->shape()), backend_(std::move(backend)), timings_(timings) {}

    const char* name() const override { return backend_->name(); }
    bool supports_layer_restore() const override { return backend_->supports_layer_restore(); }

    std::unique_ptr<kv::RestoreFence> submit_layer_restore(const std::vector<kv::Transfer>& plan,
                                                            std::size_t offset, std::size_t bytes) override {
        return backend_->submit_layer_restore(plan, offset, bytes);
    }

    void copy(kv::Direction direction, const std::vector<kv::Transfer>& plan) override {
        backend_->copy(direction, plan);
    }

    void upload(kv::Slot slot, const std::byte* page) override {
        const auto start = Clock::now();
        backend_->upload(slot, page);
        timings_.upload += Clock::now() - start;
        ++timings_.upload_calls;
    }

    void download(kv::Slot slot, std::byte* page) override {
        download_range(slot, 0, shape_.page_bytes, page);
    }

    void download_range(kv::Slot slot, std::size_t offset, std::size_t bytes, std::byte* page) override {
        const auto start = Clock::now();
        backend_->download_range(slot, offset, bytes, page);
        timings_.readback += Clock::now() - start;
        ++timings_.readback_calls;
    }

    void* gpu_address(kv::Slot slot) override { return backend_->gpu_address(slot); }

private:
    std::unique_ptr<kv::Backend> backend_;
    TraceTimings& timings_;
};

std::byte sample(kv::BlockId id, std::size_t offset) {
    // Mix the full ID and offset so swapped blocks and stale slots differ.
    std::uint64_t word = id * 0x9e3779b97f4a7c15ULL + offset;
    word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ULL;
    word = (word ^ (word >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<std::byte>((word ^ (word >> 31)) & 0xff);
}

void initialize(const kv::Block& block, std::byte* page, std::size_t bytes) {
    for (std::size_t offset = 0; offset < bytes; ++offset) {
        page[offset] = sample(block.id, offset);
    }
}

void verify(kv::Cache& cache, kv::RequestId request, std::size_t index, kv::BlockId expected,
            Milliseconds* verification = nullptr) {
    require(cache.block(request, index).id == expected, "logical block ID changed");
    const auto contents = cache.read(request, index);
    const auto start = verification ? Clock::now() : Clock::time_point{};
    for (std::size_t offset = 0; offset < contents.size(); ++offset) {
        if (contents[offset] != sample(expected, offset)) {
            throw std::runtime_error("wrong KV bytes for block " + std::to_string(expected) +
                                     " at offset " + std::to_string(offset));
        }
    }
    if (verification) *verification += Clock::now() - start;
}

void print_stats(const char* direction, kv::TransferStats stats, std::size_t page_bytes) {
    const auto bytes = static_cast<double>(stats.pages) * page_bytes;
    std::cout << direction << "  " << stats.pages << " pages  " << stats.batches
              << " logical batches  " << stats.seconds * 1e3 << " ms";
    if (stats.seconds > 0) {
        std::cout << "  " << bytes / (1024 * 1024 * stats.seconds) << " MiB/s";
    }
    std::cout << '\n';
}

void print_trace_timings(const TraceTimings& timings, double elapsed, double transfer_ms) {
    const auto measured = timings.initialization + timings.upload + timings.readback + timings.verification;
    std::cout << "CPU initialization  " << timings.initialization.count() << " ms\n"
              << "Backend uploads  " << timings.upload.count() << " ms  " << timings.upload_calls << " calls\n"
              << "Backend readbacks  " << timings.readback.count() << " ms  " << timings.readback_calls << " calls\n"
              << "CPU byte verification  " << timings.verification.count() << " ms\n"
              << "Other trace work  " << elapsed - measured.count() - transfer_ms << " ms\n";
}

void run_layout_sweep(const Options& options) {
    const auto pages = options.layout_pages;
    constexpr std::size_t stride = 4;
    constexpr std::size_t warmups = 5;
    constexpr std::size_t samples = 30;
    kv::Layout layout;
    layout.tokens_per_page = options.tokens;
    const auto page_bytes = layout.page_bytes();
    const bool contiguous = options.transfer_layout == "contiguous";
    const bool packed = options.transfer_layout == "packed";
    const bool layer_pages = options.transfer_layout == "layer-pages";
    if ((packed || layer_pages) && pages % options.layers != 0) {
        throw std::invalid_argument("--layout-pages must be a multiple of --layers for this layout");
    }
    const auto pages_per_copy = contiguous ? pages : (packed ? options.layers : std::size_t{1});
    const auto copies = pages / pages_per_copy;
    if (page_bytes > std::numeric_limits<std::size_t>::max() / pages / stride) {
        throw std::overflow_error("layout sweep size overflow");
    }
    const auto copy_bytes = page_bytes * pages_per_copy;
    const kv::PoolShape shape{copy_bytes, copies * stride, copies};
    auto backend = make_backend(options, shape);

    std::vector<kv::Transfer> plan;
    plan.reserve(copies);
    std::vector<std::byte> buffer(copy_bytes);
    const bool scatter_groups = packed || layer_pages || options.transfer_layout == "scattered";
    const auto group_stride = scatter_groups ? stride : 1;
    const auto copies_per_group = layer_pages ? options.layers : std::size_t{1};
    for (std::size_t i = 0; i < copies; ++i) {
        // Both model layouts put each token group at the same byte offset.
        const auto group = i / copies_per_group;
        const auto copy_in_group = i % copies_per_group;
        const auto gpu_slot = group * group_stride * copies_per_group + copy_in_group;
        plan.push_back({i, gpu_slot, i});
    }
    const auto write_payload = [&](std::byte mask) {
        for (const auto& entry : plan) {
            for (std::size_t offset = 0; offset < buffer.size(); ++offset) {
                buffer[offset] = sample(0, entry.block * copy_bytes + offset) ^ mask;
            }
            backend->upload(entry.gpu_slot, buffer.data());
        }
    };
    const auto verify_payload = [&] {
        for (const auto& entry : plan) {
            backend->download(entry.gpu_slot, buffer.data());
            for (std::size_t offset = 0; offset < buffer.size(); ++offset) {
                require(buffer[offset] == sample(0, entry.block * copy_bytes + offset),
                        "layout sweep restored incorrect bytes");
            }
        }
    };
    write_payload(std::byte{0});

#ifdef KV_WITH_CUDA
    if (options.compute_tokens) {
        kv::Layout resident_layout;
        resident_layout.tokens_per_page = 1;
        resident_layout.layers = options.layers;
        resident_layout.packed = true;
        const auto bytes_per_token = resident_layout.slot_bytes();
        if (options.compute_tokens > std::numeric_limits<std::size_t>::max() / bytes_per_token) {
            throw std::overflow_error("resident KV size overflow");
        }
        const auto resident_bytes = options.compute_tokens * bytes_per_token;
        const auto restored_tokens = (pages / options.layers) * options.tokens;
        std::cout << "Contention layout " << options.transfer_layout << " | " << copies << " copies of "
                  << copy_bytes << " bytes | HtoD payload " << pages * page_bytes << " bytes\n"
                  << "Resident tokens " << options.compute_tokens << " | Resident bytes " << resident_bytes
                  << " | Restore tokens " << restored_tokens << " | Layers " << options.layers;
        if (pages % options.layers) std::cout << " | Additional layer pages " << pages % options.layers;
        std::cout << '\n' << "Device transfer pool " << shape.gpu_bytes() << " bytes | Host transfer pool "
                  << shape.host_bytes() << " bytes\n";
        backend->reference_copy(kv::Direction::Offload, plan);
        kv::run_cuda_contention(*backend, plan, resident_bytes,
                                [&] { write_payload(std::byte{0xff}); }, verify_payload);
        return;
    }
#endif

    for (std::size_t i = 0; i < warmups; ++i) {
        backend->copy(kv::Direction::Offload, plan);
        backend->copy(kv::Direction::Restore, plan);
    }

    const auto time_copy = [&](kv::Direction direction) {
        const auto start = std::chrono::steady_clock::now();
        backend->copy(direction, plan);
        return std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count();
    };
    std::array<double, samples> offload{};
    std::array<double, samples> restore{};
    std::array<double, samples> offload_submit{};
    std::array<double, samples> restore_submit{};
    const bool submit_timing = backend->last_copy_submission_us().has_value();
    for (std::size_t i = 0; i < samples; ++i) {
        offload[i] = time_copy(kv::Direction::Offload);
        offload_submit[i] = backend->last_copy_submission_us().value_or(0);
        restore[i] = time_copy(kv::Direction::Restore);
        restore_submit[i] = backend->last_copy_submission_us().value_or(0);
    }

    // Verify each direction against the reference path so inverse mapping errors
    // cannot cancel each other out. Poison GPU data before each restore.
    write_payload(std::byte{0xff});
    backend->reference_copy(kv::Direction::Offload, plan);
    write_payload(std::byte{0});
    backend->copy(kv::Direction::Offload, plan);
    write_payload(std::byte{0xff});
    backend->reference_copy(kv::Direction::Restore, plan);
    verify_payload();
    backend->reference_copy(kv::Direction::Offload, plan);
    write_payload(std::byte{0xff});
    backend->copy(kv::Direction::Restore, plan);
    verify_payload();

    std::cout << std::fixed << std::setprecision(3) << "Layout " << options.transfer_layout
              << " | " << backend->name() << " | " << copies << " copies of " << copy_bytes
              << " bytes | " << pages * page_bytes << " bytes each way\n";
    std::cout << "Device pool " << shape.gpu_bytes() << " bytes | Host pool "
              << shape.host_bytes() << " bytes | " << warmups << " warmups | data verified\n";
    if (packed || layer_pages) {
        std::cout << "Token groups " << pages / options.layers << " | Layers " << options.layers
                  << " | Tokens per group " << options.tokens << " | Tokens per direction "
                  << (pages / options.layers) * options.tokens << '\n';
    } else {
        std::cout << "Token coverage per direction  " << (pages / options.layers) * options.tokens
                  << " tokens across " << options.layers << " layers";
        if (pages % options.layers) {
            std::cout << " plus " << pages % options.layers << " layer pages";
        }
        std::cout << '\n';
    }
    std::cout << "sample,offload_us,restore_us";
    if (submit_timing) std::cout << ",offload_submit_us,restore_submit_us";
    std::cout << '\n';
    for (std::size_t i = 0; i < samples; ++i) {
        std::cout << i + 1 << ',' << offload[i] << ',' << restore[i];
        if (submit_timing) std::cout << ',' << offload_submit[i] << ',' << restore_submit[i];
        std::cout << '\n';
    }
    const auto print_summary = [](const char* name, auto times) {
        std::sort(times.begin(), times.end());
        const auto middle = times.size() / 2;
        const auto p95_index = (95 * times.size() + 99) / 100 - 1;
        std::cout << name << " median " << (times[middle - 1] + times[middle]) / 2
                  << " us | p95 " << times[p95_index] << " us\n";
    };
    print_summary("Offload", offload);
    print_summary("Restore", restore);
    if (submit_timing) {
        print_summary("Offload submission", offload_submit);
        print_summary("Restore submission", restore_submit);
    }
}

void run_trace(const Options& options) {
    const auto units = options.pages;
    if (units > std::numeric_limits<std::size_t>::max() / 6 / options.layers) {
        throw std::overflow_error("trace size overflow");
    }
    const auto request_groups = 3 * units;
    const auto transfer_groups = options.transfer_groups ? options.transfer_groups : request_groups;
    if (transfer_groups > request_groups) {
        throw std::invalid_argument("--transfer-groups cannot exceed three times --pages");
    }
    const auto transfer_blocks = transfer_groups * options.layers;
    kv::Layout layout;
    layout.layers = options.layers;
    layout.tokens_per_page = options.tokens;
    layout.packed = options.packed_cache;
    const auto slots_per_group = layout.layers / layout.layers_per_slot();
    const auto initial_request_slots = units * slots_per_group;
    const auto transfer_slots = transfer_groups * slots_per_group;
    const kv::PoolShape shape{layout.slot_bytes(), 6 * initial_request_slots,
                              3 * initial_request_slots};
    TraceTimings timings;
    auto backend = make_backend(options, shape);
    kv::Cache::Initializer initialize_page = initialize;
    if (options.trace_timing) {
        backend = std::make_unique<TimedBackend>(std::move(backend), timings);
        initialize_page = [&](const kv::Block& block, std::byte* page, std::size_t bytes) {
            const auto start = Clock::now();
            initialize(block, page, bytes);
            timings.initialization += Clock::now() - start;
        };
    }
    auto* backend_info = backend.get();
    kv::Cache cache(layout, std::move(backend));
    const auto start = std::chrono::steady_clock::now();

    for (kv::RequestId request : {1, 2, 3}) {
        cache.start(request);
        cache.append(request, units, initialize_page);
    }
    cache.finish(2);
    cache.append(1, 2 * units, initialize_page);
    std::vector<kv::BlockId> before;
    for (std::size_t i = 0; i < cache.block_count(1); ++i) {
        const auto block = cache.block(1, i);
        require(block.layer == i % layout.layers, "incorrect layer ordering");
        before.push_back(block.id);
    }
    const auto first_fresh_block = 2 * units * layout.layers;
    require(*cache.block(1, first_fresh_block).gpu_slot >
            *cache.block(1, first_fresh_block - 1).gpu_slot + 1, "trace did not fragment request 1");

    cache.pause(1);
    const auto gpu_slots_after_offload = 2 * initial_request_slots + transfer_slots;
    const auto host_slots_after_offload = shape.host_slots - transfer_slots;
    cache.ensure_gpu_free(gpu_slots_after_offload);
    require(cache.gpu_free() == gpu_slots_after_offload &&
            cache.host_free() == host_slots_after_offload,
            "incorrect offload counts");
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto block = cache.block(1, i);
        if (i < transfer_blocks) {
            require(block.residency == kv::Residency::Host && block.host_slot && !block.gpu_slot,
                    "offload did not commit host residency");
        } else {
            require(block.residency == kv::Residency::Gpu && block.gpu_slot && !block.host_slot,
                    "offload moved an unexpected block");
        }
    }

    cache.start(4);
    // Leave fewer free GPU slots than the restore needs, even for a one-group transfer.
    const auto remaining_gpu_groups = std::min(units, transfer_groups - 1);
    cache.append(4, 2 * units + transfer_groups - remaining_gpu_groups, initialize_page);
    const auto restore = [&] {
        if (options.async_resume) cache.begin_resume(1);
        else cache.resume(1);
    };
    expect_error<kv::CapacityError>(restore, "restore ignored capacity");
    require(!cache.active(1) && cache.host_free() == host_slots_after_offload,
            "failed restore changed ownership");
    cache.finish(4);

    restore();
    if (options.async_resume) {
        // Exercise the same layer-access API a consumer would use. The trace
        // dispatches no model kernel, so it can release each pin immediately.
        for (std::size_t layer = 0; layer < layout.layers; ++layer) {
            cache.pin_layer(1, layer, nullptr);
            cache.unpin(1, layer);
        }
        cache.wait_resume(1);
    }
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto block = cache.block(1, i);
        require(block.residency == kv::Residency::Gpu && block.gpu_slot && !block.host_slot,
                "restore did not commit GPU residency");
        verify(cache, 1, i, before[i], options.trace_timing ? &timings.verification : nullptr);
    }
    cache.finish(1);
    cache.finish(3);
    require(cache.gpu_free() == shape.gpu_slots && cache.host_free() == shape.host_slots,
            "trace leaked slots");

    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    if (layout.packed) {
        std::cout << "Packed cache | Layers " << layout.layers << " | Device slots " << shape.gpu_slots
                  << " | Host slots " << shape.host_slots << " | Restored layer pages "
                  << transfer_blocks << '\n';
    }
    if (options.async_resume) {
        std::cout << "Layer resume | restore timing spans submission through cache commit\n";
    }
    std::cout << std::fixed << std::setprecision(3) << backend_info->name() << "  "
              << shape.page_bytes << " bytes/page  verified " << transfer_slots
              << " restored pages\n";
    print_stats("Offload", cache.offloads(), shape.page_bytes);
    print_stats("Restore", cache.restores(), shape.page_bytes);
    std::cout << "Trace with verification  " << elapsed << " ms\n";
    std::cout << "Tokens in restored request  " << request_groups * options.tokens
              << " | Tokens per transfer direction  " << transfer_groups * options.tokens
              << " | Tokens per group  " << options.tokens << '\n';
    if (options.trace_timing) {
        print_trace_timings(timings, elapsed, (cache.offloads().seconds + cache.restores().seconds) * 1e3);
    }
}

void test_lru_and_pins(const Options& options) {
    const kv::Layout layout{2, 2, 8, 2, 1};
    kv::Cache cache(layout, make_backend(options, {layout.page_bytes(), 4, 2}));
    for (kv::RequestId request : {1, 2}) {
        cache.start(request);
        cache.append(request, 2, initialize);
    }
    require(cache.gpu_free() == 0, "GPU pool should be full");
    expect_error<kv::CapacityError>([&] { cache.ensure_gpu_free(1); },
                                   "active requests were evicted");

    const auto first = cache.block(1, 0).id;
    const auto second = cache.block(1, 1).id;
    cache.pin(2, 0);
    cache.pin(2, 0);
    cache.pause(2);
    cache.unpin(2, 0);
    require(cache.block(2, 0).pins == 1, "nested pin accounting failed");
    expect_error<std::logic_error>([&] { cache.finish(2); }, "finish released pinned storage");
    expect_error<kv::CapacityError>([&] { cache.ensure_gpu_free(1); }, "pinned request evicted");
    require(cache.host_free() == 2, "failed eviction reserved host slots");
    cache.unpin(2, 0);
    cache.pause(1);

    cache.ensure_gpu_free(1);
    require(cache.block(1, 0).residency == kv::Residency::Host &&
            cache.block(1, 1).residency == kv::Residency::Gpu &&
            cache.block(2, 0).residency == kv::Residency::Gpu, "incorrect LRU selection");
    cache.resume(1);
    verify(cache, 1, 0, first);
    verify(cache, 1, 1, second);
    cache.pause(1);
    cache.ensure_gpu_free(2);
    require(cache.block(2, 1).residency == kv::Residency::Host, "LRU failed to refresh");
    expect_error<kv::CapacityError>([&] { cache.ensure_gpu_free(3); }, "host overflow accepted");
    require(cache.gpu_free() == 2 && cache.host_free() == 0, "capacity failure changed slot counts");

    cache.resume(2);
    verify(cache, 2, 0, 2);
    verify(cache, 2, 1, 3);
    cache.pause(2);
    cache.ensure_gpu_free(2);
    require(cache.block(1, 0).residency == kv::Residency::Host &&
            cache.block(1, 1).residency == kv::Residency::Host,
            "second LRU cycle did not offload request 1");
}

void test_slot_reuse(const Options& options) {
    const kv::Layout layout{2, 1, 8, 2, 1};
    kv::Cache cache(layout, make_backend(options, {layout.page_bytes(), 2, 1}));
    cache.start(1);
    int initialized = 0;
    expect_error<std::logic_error>([&] {
        cache.append(1, 2, [&](const kv::Block& block, std::byte* bytes, std::size_t count) {
            if (++initialized == 2) throw std::logic_error("initializer rejected page");
            initialize(block, bytes, count);
        });
    }, "initializer error was lost");
    require(cache.block_count(1) == 0 && cache.gpu_free() == 2, "append leaked slots");
    expect_error<kv::CapacityError>([&] { cache.append(1, 3, initialize); },
                                   "oversized request succeeded");

    for (int repeat = 0; repeat < 8; ++repeat) {
        cache.append(1, 1, initialize);
        const auto block = cache.block(1, 0);
        cache.pause(1);
        cache.ensure_gpu_free(2);
        expect_error<std::logic_error>([&] { cache.read(1, 0); }, "offloaded page was readable");
        cache.resume(1);
        verify(cache, 1, 0, block.id);
        cache.pause(1);
        cache.ensure_gpu_free(2);
        cache.finish(1);
        require(cache.gpu_free() == 2 && cache.host_free() == 1, "finish leaked an offloaded slot");
        cache.start(1);
    }
    cache.finish(1);
}

void test_packed_cache(const Options& options) {
    const kv::Layout layout{2, 2, 8, 2, 2, true};
    kv::Cache cache(layout, make_backend(options, {layout.slot_bytes(), 2, 1}));
    cache.start(1);
    cache.start(2);
    cache.append(1, 1, initialize);
    cache.append(2, 1, initialize);
    const auto first = cache.block(1, 0);
    const auto second = cache.block(1, 1);
    require(first.id != second.id && first.gpu_slot == second.gpu_slot &&
            first.slot_offset == 0 && second.slot_offset == layout.page_bytes(),
            "packed layer views do not share the expected slot");
    const auto first_address = reinterpret_cast<std::uintptr_t>(cache.pin(1, 0));
    const auto second_address = reinterpret_cast<std::uintptr_t>(cache.pin(1, 1));
    require(second_address - first_address == layout.page_bytes(), "packed pin offset is wrong");
    cache.unpin(1, 0);
    require(cache.block(1, 0).pins == 0 && cache.block(1, 1).pins == 1,
            "packed layer pins are not independent");
    expect_error<std::logic_error>([&] { cache.unpin(1, 0); }, "unpin released a sibling layer");
    cache.pause(1);
    expect_error<kv::CapacityError>([&] { cache.ensure_gpu_free(1); }, "evicted a pinned packed slot");
    cache.unpin(1, 1);
    cache.ensure_gpu_free(1);
    require(cache.block(1, 0).residency == kv::Residency::Host &&
            cache.block(1, 0).host_slot == cache.block(1, 1).host_slot && cache.offloads().pages == 1,
            "packed offload did not move both layers in one physical copy");
    cache.resume(1);
    require(cache.restores().pages == 1, "packed restore did not use one physical copy");
    verify(cache, 1, 0, first.id);
    verify(cache, 1, 1, second.id);
    cache.finish(1);
    cache.finish(2);

    cache.start(3);
    std::size_t initialized = 0;
    expect_error<std::runtime_error>([&] {
        cache.append(3, 2, [&](const kv::Block& block, std::byte* bytes, std::size_t size) {
            if (++initialized == 4) throw std::runtime_error("test initializer failure");
            initialize(block, bytes, size);
        });
    }, "packed initializer failure was ignored");
    require(cache.block_count(3) == 0 && cache.gpu_free() == 2 && cache.host_free() == 1,
            "packed initializer failure leaked a physical slot");
    cache.finish(3);
}

void test_subvector_copy(const Options& options) {
    const kv::Layout layout{1, 1, 3, 1, 1};
    kv::Cache cache(layout, make_backend(options, {layout.slot_bytes(), 4, 3}));
    cache.start(1);
    cache.append(1, 3, initialize);
    cache.pause(1);
    cache.ensure_gpu_free(4);
    cache.resume(1);
    for (std::size_t index = 0; index < 3; ++index) verify(cache, 1, index, index);
    cache.finish(1);
}

std::byte read_pinned_byte(const Options& options, const void* address) {
#ifdef KV_WITH_CUDA
    if (options.gpu) {
        std::byte value{};
        const auto status = cudaMemcpy(&value, address, sizeof(value), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return value;
    }
#else
    (void)options;
#endif
    return *static_cast<const std::byte*>(address);
}

void test_async_resume(const Options& options) {
    const kv::Layout layout{2, 2, 8, 2, 4, true};
    kv::Cache cache(layout, make_backend(options, {layout.slot_bytes(), 3, 2}));
    cache.start(1);
    cache.append(1, 2, initialize);
    cache.start(2);
    cache.append(2, 1, initialize);
    cache.pause(1);
    cache.ensure_gpu_free(2);
    cache.start(3);
    cache.append(3, 1, initialize);
    expect_error<kv::CapacityError>([&] { cache.begin_resume(1); }, "async resume admitted a partial request");
    require(!cache.active(1) && cache.gpu_free() == 1 && cache.host_free() == 0 &&
            cache.block(1, 0).residency == kv::Residency::Host, "failed admission changed ownership");
    cache.finish(3);

    cache.begin_resume(1);
    require(cache.active(1) && !cache.poll_resume(1) && cache.gpu_free() == 0 && cache.host_free() == 0,
            "async admission did not reserve all slots");
    expect_error<std::logic_error>([&] { cache.pin(1, 0); }, "legacy pin exposed a partial slot");
    expect_error<std::logic_error>([&] { cache.pause(1); }, "pause accepted an in-flight resume");
    expect_error<kv::CapacityError>([&] { cache.ensure_gpu_free(1); }, "partial slot was evictable");

    // Read layer zero before the cache even submits the final layer. On CUDA,
    // pin_layer orders that read on the default stream through its layer event.
    for (std::size_t group = 0; group < 2; ++group) {
        const auto index = group * layout.layers;
        const auto block = cache.block(1, index);
        require(block.residency == kv::Residency::Restoring, "slot committed before all layers arrived");
        const auto* address = cache.pin_layer(1, index, nullptr);
        require(read_pinned_byte(options, address) == sample(block.id, 0), "async layer delivered wrong bytes");
        expect_error<std::logic_error>([&] { cache.finish(1); }, "finish released a pinned destination");
        cache.unpin(1, index);
    }
    require(!cache.poll_resume(1) && cache.host_free() == 0, "host slots released with layers outstanding");
    cache.wait_resume(1);
    require(cache.poll_resume(1) && cache.host_free() == 2 && cache.restores().pages == 2 &&
            cache.restores().batches == 4, "async resume did not commit both physical slots");
    for (std::size_t i = 0; i < 2 * layout.layers; ++i) verify(cache, 1, i, i);
    cache.finish(1);
    cache.finish(2);
    require(cache.gpu_free() == 3 && cache.host_free() == 2, "async resume leaked slots");
}

void test_full_pool_swap(const Options& options) {
    const kv::Layout layout{2, 2, 8, 2, 2, true};
    constexpr std::size_t groups = 3;
    constexpr std::size_t pages = 2 * groups;
    kv::Cache cache(layout, make_backend(options, {layout.slot_bytes(), groups, 2 * groups}));
    cache.start(1);
    cache.append(1, groups, initialize);
    cache.pause(1);
    cache.start(2);
    cache.append(2, groups, initialize);
    cache.pin(2, 0);
    cache.pause(2);
    expect_error<kv::CapacityError>([&] { cache.resume_swap(1, 2); }, "swap evicted a pinned victim");
    require(cache.block(1, 0).residency == kv::Residency::Host && cache.gpu_free() == 0 &&
            cache.host_free() == groups, "rejected swap changed the pools");
    cache.unpin(2, 0);

    for (kv::RequestId id : {1U, 2U, 1U}) {
        const auto source = cache.restores();
        cache.resume_swap(id, 2);
        require(cache.gpu_free() == 0 && cache.host_free() == groups &&
                cache.restores().pages - source.pages == groups &&
                cache.restores().batches - source.batches == 2, "swap mishandled a short final chunk");
        for (std::size_t i = 0; i < pages; ++i) verify(cache, id, i, (id - 1) * pages + i);
        cache.pause(id);
    }
    cache.finish(1);
    cache.finish(2);
    require(cache.gpu_free() == groups && cache.host_free() == 2 * groups, "swap leaked slots");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Usage: " << argv[0] << " [--cpu | --gpu] [--per-page | --gpu-copy] [--test]"
                      << " [--pages N] [--tokens-per-page N] [--layers N] [--transfer-groups N]"
                      << " [--packed-cache] [--async-resume] [--trace-timing]"
                      << " [--layout contiguous|adjacent|scattered|layer-pages|packed]"
                      << " [--layout-pages N] [--compute-tokens N]\n";
            return 0;
        }
        const auto options = parse(argc, argv);
        if (options.trace_timing && (options.test || !options.transfer_layout.empty())) {
            throw std::invalid_argument("--trace-timing is only available for the normal cache trace");
        }
        if (options.test) {
            test_lru_and_pins(options);
            test_slot_reuse(options);
            test_packed_cache(options);
            test_subvector_copy(options);
            if (!options.gpu_copy) {
                test_async_resume(options);
                test_full_pool_swap(options);
            }
            std::cout << "Cache manager tests passed\n";
        } else if (!options.transfer_layout.empty()) {
            run_layout_sweep(options);
        } else {
            run_trace(options);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
