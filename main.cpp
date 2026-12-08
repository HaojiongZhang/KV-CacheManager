#include "paged_kv.hpp"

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
    bool test = false;
    std::size_t pages = 1;
    std::size_t tokens = 16;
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
        else if (arg == "--test") options.test = true;
        else if ((arg == "--pages" || arg == "--tokens-per-page") && i + 1 < argc) {
            const auto value = positive_number(argv[++i]);
            if (arg == "--pages") options.pages = value;
            else options.tokens = value;
        } else {
            throw std::invalid_argument("unknown or incomplete argument " + std::string(arg));
        }
    }
    return options;
}

std::unique_ptr<kv::Backend> make_backend(const Options& options, kv::PoolShape shape) {
    if (!options.gpu) return kv::make_cpu_backend(shape);
#ifdef KV_WITH_CUDA
    return kv::make_cuda_backend(shape, !options.per_page);
#else
    throw std::invalid_argument("GPU support requires make cuda");
#endif
}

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

void verify(kv::Cache& cache, kv::RequestId request, std::size_t index, kv::BlockId expected) {
    require(cache.block(request, index).id == expected, "logical block ID changed");
    const auto contents = cache.read(request, index);
    for (std::size_t offset = 0; offset < contents.size(); ++offset) {
        if (contents[offset] != sample(expected, offset)) {
            throw std::runtime_error("wrong KV bytes for block " + std::to_string(expected) +
                                     " at offset " + std::to_string(offset));
        }
    }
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

void run_trace(const Options& options) {
    const auto units = options.pages;
    if (units > std::numeric_limits<std::size_t>::max() / 12) {
        throw std::overflow_error("trace size overflow");
    }
    kv::Layout layout;
    layout.layers = 2;
    layout.tokens_per_page = options.tokens;
    const kv::PoolShape shape{layout.page_bytes(), 12 * units, 6 * units};
    auto backend = make_backend(options, shape);
    auto* backend_info = backend.get();
    kv::Cache cache(layout, std::move(backend));
    const auto start = std::chrono::steady_clock::now();

    for (kv::RequestId request : {1, 2, 3}) {
        cache.start(request);
        cache.append(request, units, initialize);
    }
    cache.finish(2);
    cache.append(1, 2 * units, initialize);
    std::vector<kv::BlockId> before;
    for (std::size_t i = 0; i < cache.block_count(1); ++i) {
        const auto block = cache.block(1, i);
        require(block.layer == i % layout.layers, "incorrect layer ordering");
        before.push_back(block.id);
    }
    require(*cache.block(1, 4 * units).gpu_slot >
            *cache.block(1, 4 * units - 1).gpu_slot + 1, "trace did not fragment request 1");

    cache.pause(1);
    cache.ensure_gpu_free(10 * units);
    require(cache.gpu_free() == 10 * units && cache.host_free() == 0, "incorrect offload counts");
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto block = cache.block(1, i);
        require(block.residency == kv::Residency::Host && block.host_slot && !block.gpu_slot,
                "offload did not commit host residency");
    }

    cache.start(4);
    cache.append(4, 4 * units, initialize);
    expect_error<kv::CapacityError>([&] { cache.resume(1); }, "restore ignored capacity");
    require(!cache.active(1) && cache.host_free() == 0, "failed restore changed ownership");
    cache.finish(4);

    cache.resume(1);
    for (std::size_t i = 0; i < before.size(); ++i) {
        const auto block = cache.block(1, i);
        require(block.residency == kv::Residency::Gpu && block.gpu_slot && !block.host_slot,
                "restore did not commit GPU residency");
        verify(cache, 1, i, before[i]);
    }
    cache.finish(1);
    cache.finish(3);
    require(cache.gpu_free() == shape.gpu_slots && cache.host_free() == shape.host_slots,
            "trace leaked slots");

    const auto elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << std::fixed << std::setprecision(3) << backend_info->name() << "  "
              << shape.page_bytes << " bytes/page  verified " << before.size()
              << " restored pages\n";
    print_stats("Offload", cache.offloads(), shape.page_bytes);
    print_stats("Restore", cache.restores(), shape.page_bytes);
    std::cout << "Trace with verification  " << elapsed << " ms\n";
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

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Usage: " << argv[0] << " [--cpu | --gpu] [--per-page] [--test]"
                      << " [--pages N] [--tokens-per-page N]\n";
            return 0;
        }
        const auto options = parse(argc, argv);
        if (options.test) {
            test_lru_and_pins(options);
            test_slot_reuse(options);
            std::cout << "Cache manager tests passed\n";
        } else {
            run_trace(options);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
