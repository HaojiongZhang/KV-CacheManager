#include "cuda_batch_api.hpp"
#include "cuda_page_copy.hpp"
#include "cuda_stage3_compute.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Word = kv::Stage3Word;
constexpr std::size_t mib = 1024 * 1024;
constexpr std::size_t layers = 36;
constexpr std::size_t chunks = 8;
constexpr std::size_t tokens_per_chunk = 256;
constexpr std::size_t groups_per_chunk = 16;
constexpr std::size_t page_bytes = 64 * 1024;
constexpr std::size_t layer_chunk_bytes = groups_per_chunk * page_bytes;
constexpr std::size_t chunk_bytes = layers * layer_chunk_bytes;
constexpr Word initial_query = 0x07070707U;

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

struct Stream {
    cudaStream_t id{};
    Stream() { check(cudaStreamCreateWithFlags(&id, cudaStreamNonBlocking), "create stream"); }
    explicit Stream(int priority) {
        check(cudaStreamCreateWithPriority(&id, cudaStreamNonBlocking, priority), "create priority stream");
    }
    ~Stream() { cudaStreamSynchronize(id); cudaStreamDestroy(id); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    void wait() const { check(cudaStreamSynchronize(id), "synchronize stream"); }
};

struct Event {
    cudaEvent_t id{};
    Event() { check(cudaEventCreate(&id), "create event"); }
    ~Event() { cudaEventDestroy(id); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(const Stream& stream) const { check(cudaEventRecord(id, stream.id), "record event"); }
    void gate(const Stream& stream) const {
        check(cudaStreamWaitEvent(stream.id, id, 0), "wait for dependency");
    }
};

double between(const Event& start, const Event& end) {
    float ms{};
    check(cudaEventElapsedTime(&ms, start.id, end.id), "measure CUDA events");
    return ms;
}

class Allocation {
public:
    explicit Allocation(std::size_t bytes, bool host = false) : host_(host) {
        if (!bytes) return;
        if (host) check(cudaHostAlloc(&data_, bytes, cudaHostAllocMapped), "allocate pinned host buffer");
        else check(cudaMalloc(&data_, bytes), "allocate device buffer");
    }
    ~Allocation() {
        if (!data_) return;
        if (host_) cudaFreeHost(data_);
        else cudaFree(data_);
    }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    unsigned char* data() const { return static_cast<unsigned char*>(data_); }
private:
    void* data_ = nullptr;
    bool host_;
};

enum class Backend { PackedDma, PackedGpu, LayerMajorDma };
enum class Mode { CopyOnly, ComputeOnly, WholeBlocking, Serialized, Pipeline, ActiveOnly };

struct Trial {
    Mode mode;
    bool active_first = false;
};

std::size_t parse_number(std::string_view input) {
    std::size_t result{};
    auto parsed = std::from_chars(input.data(), input.data() + input.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size()) {
        throw std::invalid_argument("expected an unsigned integer");
    }
    return result;
}

Backend parse_backend(std::string_view name) {
    if (name == "packed-dma") return Backend::PackedDma;
    if (name == "packed-gpu") return Backend::PackedGpu;
    if (name == "layer-major-dma") return Backend::LayerMajorDma;
    throw std::invalid_argument("backend must be packed-dma, packed-gpu, or layer-major-dma");
}

const char* name(Mode mode) {
    switch (mode) {
        case Mode::CopyOnly: return "copy-only";
        case Mode::ComputeOnly: return "compute-only";
        case Mode::WholeBlocking: return "whole-blocking";
        case Mode::Serialized: return "serialized";
        case Mode::Pipeline: return "pipeline";
        case Mode::ActiveOnly: return "active-only";
    }
    throw std::logic_error("unknown benchmark mode");
}

struct Step {
    Event buffer_needed, copying, ready, need, start, done;
    unsigned char* gpu = nullptr;
    std::vector<const unsigned char*> host;
#if CUDART_VERSION >= 12080
    kv::BatchDestinations destinations;
    kv::BatchSources sources;
    std::vector<std::size_t> sizes;
    cudaMemcpyAttributes attributes{};
    std::size_t first = 0;
    std::size_t failed = 0;
#endif
    std::size_t descriptor_offset = 0;
};

struct Result {
    double wall_ms = 0;
    double device_ms = 0;
    double first_layer_ms = 0;
    double copy_ms = 0;
    double compute_ms = 0;
    std::vector<double> waits;
    std::vector<double> buffer_waits;
    std::vector<double> active_steps;
    std::vector<double> active_starts;
    double joint_device_ms = 0;
};

class ActiveDecode {
public:
    ActiveDecode(std::size_t bytes, std::size_t steps, bool compare_priority)
        : bytes_(bytes), steps_(steps), kv_(bytes), scratch_(2 * kv::stage3_partials * sizeof(Word)),
          queries_((steps + 1) * sizeof(Word)), starts_(std::make_unique<Event[]>(steps)),
          ends_(std::make_unique<Event[]>(steps)) {
        if (compare_priority) {
            int least = 0, greatest = 0;
            check(cudaDeviceGetStreamPriorityRange(&least, &greatest), "query stream priority range");
            int normal = 0;
            check(cudaStreamGetPriority(stream_.id, &normal), "query default stream priority");
            if (greatest >= normal) throw std::runtime_error("no active-stream priority above default");
            high_stream_ = std::make_unique<Stream>(greatest);
            int actual = 0;
            check(cudaStreamGetPriority(high_stream_->id, &actual), "query active-first stream priority");
            if (actual >= normal) throw std::runtime_error("active-first stream priority was not applied");
            std::cout << "Stream priorities | equal " << normal << " | active-first " << actual
                      << " | resume compute and DMA use default priority\n";
        }
        check(cudaMemsetAsync(kv_.data(), 5, bytes_, stream_.id), "initialize active resident KV");
        reset(false);
    }

    void reset(bool high) {
        const auto& stream = selected_stream(high);
        check(cudaMemsetAsync(queries_.data(), 7, sizeof(Word), stream.id), "seed active query");
        stream.wait();
    }

    void enqueue(const Event& origin, bool high) {
        const auto& stream = selected_stream(high);
        origin.gate(stream);
        auto* query = reinterpret_cast<Word*>(queries_.data());
        for (std::size_t i = 0; i < steps_; ++i) {
            starts_[i].record(stream);
            check(kv::launch_stage3_consumer(kv_.data(), bytes_, nullptr, 0,
                  reinterpret_cast<Word*>(scratch_.data()), query + i, query + i + 1, stream.id),
                  "launch active decode proxy step");
            ends_[i].record(stream);
        }
    }

    void drain() noexcept {
        cudaStreamSynchronize(stream_.id);
        if (high_stream_) cudaStreamSynchronize(high_stream_->id);
    }

    void collect(const Event& origin, Result& result, bool high) const {
        selected_stream(high).wait();
        result.joint_device_ms = std::max(result.device_ms, between(origin, ends_[steps_ - 1]));
        std::vector<Word> observed(steps_ + 1);
        check(cudaMemcpy(observed.data(), queries_.data(), observed.size() * sizeof(Word),
                         cudaMemcpyDeviceToHost), "read active decode checksums");
        Word expected = initial_query;
        constexpr Word value = 0x05050505U;
        for (std::size_t i = 0; i < steps_; ++i) {
            const Word sum = (value * (expected | 1U) + (value >> 16)) * static_cast<Word>(bytes_ / sizeof(Word));
            expected = (expected ^ sum) * 1664525U + 1013904223U;
            if (observed[i + 1] != expected) throw std::runtime_error("active decode checksum mismatch");
            result.active_steps.push_back(between(starts_[i], ends_[i]));
            result.active_starts.push_back(between(origin, starts_[i]));
        }
    }

private:
    const Stream& selected_stream(bool high) const { return high ? *high_stream_ : stream_; }

    std::size_t bytes_, steps_;
    Allocation kv_, scratch_, queries_;
    std::unique_ptr<Event[]> starts_, ends_;
    Stream stream_;
    std::unique_ptr<Stream> high_stream_;
};

class Benchmark {
public:
    Benchmark(bool mechanics, Backend backend, std::size_t weight_bytes, std::size_t depth,
              std::size_t active_bytes, std::size_t active_steps, bool compare_priority)
        : mechanics_(mechanics), backend_(backend), steps_(mechanics ? chunks : layers),
          step_bytes_(mechanics ? chunk_bytes : chunks * layer_chunk_bytes),
          entry_bytes_(mechanics ? layers * page_bytes :
              (backend == Backend::LayerMajorDma ? layer_chunk_bytes : page_bytes)),
          entries_(step_bytes_ / entry_bytes_), weight_bytes_(weight_bytes), depth_(depth),
          host_(chunks * chunk_bytes, true), weights_(weight_bytes),
          scratch_(2 * kv::stage3_partials * sizeof(Word)), queries_((steps_ + 1) * sizeof(Word)),
          descriptor_bytes_(backend == Backend::PackedGpu ? steps_ * entries_ * sizeof(kv::CopySlots) : 0),
          host_descriptors_(descriptor_bytes_, true), device_descriptors_(descriptor_bytes_) {
        if (backend_ == Backend::PackedGpu) {
            check(cudaHostGetDevicePointer(&mapped_host_, host_.data(), 0), "map host KV for gather/scatter");
        } else {
#if CUDART_VERSION >= 12080
            int driver = 0;
            check(cudaDriverGetVersion(&driver), "query CUDA driver");
            if (driver < 12080) throw std::runtime_error("Stage 3 batched DMA requires a CUDA 12.8+ driver");
#else
            throw std::runtime_error("Stage 3 batched DMA requires CUDA toolkit 12.8+");
#endif
        }
        for (std::size_t s = 0; s < steps_; ++s) {
            for (std::size_t i = 0; i < entries_; ++i) {
                for (std::size_t offset = 0; offset < entry_bytes_; offset += page_bytes) {
                    std::memset(host_.data() + host_offset(s, i) + offset,
                                pattern(s, (i * entry_bytes_ + offset) / page_bytes), page_bytes);
                }
            }
        }
        if (weight_bytes_) {
            check(cudaMemsetAsync(weights_.data(), 3, weight_bytes_, compute_.id), "initialize proxy weights");
            compute_.wait();
        }
        if (active_steps) active_ = std::make_unique<ActiveDecode>(active_bytes, active_steps, compare_priority);
    }

    void verify_staged_copies() {
        Allocation staging(step_bytes_);
        Step step;
        std::vector<unsigned char> actual(step_bytes_);
        for (std::size_t s = 0; s < steps_; ++s) {
            prepare(step, s, staging.data());
            check(cudaMemsetAsync(staging.data(), 0, step_bytes_, copy_.id), "poison restore buffer");
            submit(step);
            copy_.wait();
            check(cudaMemcpy(actual.data(), staging.data(), actual.size(), cudaMemcpyDeviceToHost),
                  "read staged bytes");
            for (std::size_t i = 0; i < entries_; ++i) {
                if (std::memcmp(actual.data() + i * entry_bytes_, step.host[i], entry_bytes_) != 0) {
                    throw std::runtime_error("restore bytes differ from host KV");
                }
            }
        }
    }

    void verify_negative_control() {
        Allocation staging(step_bytes_);
        seed_query();
        check(cudaMemsetAsync(staging.data(), 0xa5, step_bytes_, compute_.id), "seed stale KV");
        // There is no producer in flight. Read a stale buffer deterministically.
        consume(staging.data(), 0);
        compute_.wait();
        Word observed{};
        check(cudaMemcpy(&observed, queries_.data() + sizeof(Word), sizeof(Word), cudaMemcpyDeviceToHost),
              "read negative-control checksum");
        if (observed == expected_query(initial_query, 0)) {
            throw std::runtime_error("stale-buffer negative control was not detected");
        }
    }

    std::size_t buffer_bytes(Mode mode) const {
        if (mode == Mode::ActiveOnly) return 0;
        return step_bytes_ * ((mode == Mode::WholeBlocking || mode == Mode::ComputeOnly) ? steps_ : depth_);
    }

    std::vector<std::vector<Result>> measure(const std::vector<Trial>& modes, std::size_t repetitions) {
        const bool needs_whole = std::any_of(modes.begin(), modes.end(), [](Trial trial) {
            return trial.mode == Mode::ComputeOnly || trial.mode == Mode::WholeBlocking;
        });
        Allocation staging(depth_ * step_bytes_);
        Allocation whole(needs_whole ? steps_ * step_bytes_ : 0);
        auto staged_plan = std::make_unique<Step[]>(steps_);
        auto whole_plan = needs_whole ? std::make_unique<Step[]>(steps_) : nullptr;
        for (std::size_t s = 0; s < steps_; ++s) {
            prepare(staged_plan[s], s, staging.data() + (s % depth_) * step_bytes_);
            if (whole_plan) prepare(whole_plan[s], s, whole.data() + s * step_bytes_);
        }
        std::vector<std::vector<Result>> results(modes.size());
        try {
            if (whole_plan) {
                for (std::size_t s = 0; s < steps_; ++s) submit(whole_plan[s]);
                copy_.wait();
            }
            for (std::size_t i = 0; i < repetitions + 3; ++i) {
                for (std::size_t offset = 0; offset < modes.size(); ++offset) {
                    const auto j = (i + offset) % modes.size();
                    const auto mode = modes[j].mode;
                    auto* selected = (mode == Mode::WholeBlocking || mode == Mode::ComputeOnly)
                        ? whole_plan.get() : staged_plan.get();
                    auto result = run(modes[j], selected);
                    if (i >= 3) results[j].push_back(std::move(result));
                }
            }
        } catch (...) {
            cudaStreamSynchronize(copy_.id);
            cudaStreamSynchronize(compute_.id);
            if (active_) active_->drain();
            throw;
        }
        return results;
    }

private:
    static unsigned char pattern(std::size_t step, std::size_t page) {
        return static_cast<unsigned char>(17 + step + page % 79);
    }

    std::size_t host_offset(std::size_t step, std::size_t entry) const {
        if (mechanics_) return step * chunk_bytes + entry * entry_bytes_;
        if (backend_ == Backend::LayerMajorDma) {
            return entry * chunk_bytes + step * layer_chunk_bytes;
        }
        return (entry * layers + step) * page_bytes;
    }

    void prepare(Step& step, std::size_t index, unsigned char* destination) {
        step.gpu = destination;
        step.host.clear();
        step.descriptor_offset = index * entries_ * sizeof(kv::CopySlots);
#if CUDART_VERSION >= 12080
        step.destinations.clear();
        step.sources.clear();
        step.sizes.clear();
        step.attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
#endif
        for (std::size_t i = 0; i < entries_; ++i) {
            const auto offset = host_offset(index, i);
            auto* source = host_.data() + offset;
            step.host.push_back(source);
            if (backend_ == Backend::PackedGpu) {
                const kv::CopySlots descriptor{i, offset / entry_bytes_};
                std::memcpy(host_descriptors_.data() + step.descriptor_offset + i * sizeof(descriptor),
                            &descriptor, sizeof(descriptor));
            }
#if CUDART_VERSION >= 12080
            else {
                step.destinations.push_back(destination + i * entry_bytes_);
                step.sources.push_back(source);
                step.sizes.push_back(entry_bytes_);
            }
#endif
        }
    }

    void submit(Step& step) {
        if (backend_ == Backend::PackedGpu) {
            auto* descriptors = device_descriptors_.data() + step.descriptor_offset;
            check(cudaMemcpyAsync(descriptors, host_descriptors_.data() + step.descriptor_offset,
                                  entries_ * sizeof(kv::CopySlots), cudaMemcpyHostToDevice, copy_.id),
                  "submit GPU copy descriptors");
            check(kv::launch_page_copy(step.gpu, mapped_host_,
                      reinterpret_cast<const kv::CopySlots*>(descriptors), entries_, entry_bytes_, false, copy_.id),
                  "launch GPU scatter");
            return;
        }
#if CUDART_VERSION >= 12080
        check(kv::submit_batch(step.destinations, step.sources, step.sizes, step.attributes,
                               step.first, step.failed, copy_.id), "submit batched DMA restore");
#endif
    }

    void seed_query() {
        check(cudaMemsetAsync(queries_.data(), 7, sizeof(Word), compute_.id), "seed first query");
    }

    void consume(const unsigned char* gpu, std::size_t step) {
        auto* query = reinterpret_cast<Word*>(queries_.data()) + step;
        check(kv::launch_stage3_consumer(gpu, step_bytes_, weights_.data(), weight_bytes_,
              reinterpret_cast<Word*>(scratch_.data()), query, query + 1, compute_.id),
              "launch chained KV and weight consumer");
    }

    Word expected_query(Word query, std::size_t step) const {
        const auto reduce = [&](unsigned char value, std::size_t bytes) {
            const Word word = Word(value) * 0x01010101U;
            return (word * (query | 1U) + (word >> 16)) * static_cast<Word>(bytes / sizeof(Word));
        };
        Word sum = reduce(3, weight_bytes_);
        for (std::size_t i = 0; i < step_bytes_ / page_bytes; ++i) {
            sum += reduce(pattern(step, i), page_bytes);
        }
        return (query ^ sum) * 1664525U + 1013904223U;
    }

    void verify_queries() {
        std::vector<Word> observed(steps_ + 1);
        check(cudaMemcpy(observed.data(), queries_.data(), observed.size() * sizeof(Word),
                         cudaMemcpyDeviceToHost), "read consumer queries");
        Word expected = initial_query;
        for (std::size_t s = 0; s < steps_; ++s) {
            expected = expected_query(expected, s);
            if (observed[s + 1] != expected) {
                throw std::runtime_error("consumer checksum mismatch at step " + std::to_string(s));
            }
        }
    }

    void enqueue_copy(Step& step) {
        step.copying.record(copy_);
        submit(step);
        step.ready.record(copy_);
    }

    Result run(Trial trial, Step* plan) {
        const auto mode = trial.mode;
        const bool copies = mode != Mode::ComputeOnly && mode != Mode::ActiveOnly;
        const bool computes = mode != Mode::CopyOnly && mode != Mode::ActiveOnly;
        if (computes) {
            seed_query();
            compute_.wait();
        }
        if (active_) active_->reset(trial.active_first);
        const auto begin = Clock::now();
        origin_.record(compute_);
        if (copies) origin_.gate(copy_);
        if (active_) active_->enqueue(origin_, trial.active_first);

        if (mode == Mode::WholeBlocking) {
            for (std::size_t s = 0; s < steps_; ++s) enqueue_copy(plan[s]);
            copy_.wait();
        }
        for (std::size_t s = 0; s < steps_; ++s) {
            auto& step = plan[s];
            if (copies && mode != Mode::WholeBlocking) {
                if (mode == Mode::Serialized && s) plan[s - 1].done.gate(copy_);
                if (mode == Mode::Pipeline && s >= depth_) {
                    step.buffer_needed.record(copy_);
                    plan[s - depth_].done.gate(copy_);
                }
                enqueue_copy(step);
            }
            if (computes) {
                step.need.record(compute_);
                if (copies) step.ready.gate(compute_);
                step.start.record(compute_);
                consume(step.gpu, s);
                step.done.record(compute_);
            }
        }

        if (computes) compute_.wait();
        else if (copies) copy_.wait();
        Result result;
        if (copies || computes) {
            result.wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
            result.device_ms = between(origin_, computes ? plan[steps_ - 1].done : plan[steps_ - 1].ready);
        }
        for (std::size_t s = 0; s < steps_; ++s) {
            if (copies) result.copy_ms += between(plan[s].copying, plan[s].ready);
            if (mode == Mode::Pipeline && s >= depth_) {
                result.buffer_waits.push_back(between(plan[s].buffer_needed, plan[s].copying));
            }
            if (computes) {
                result.compute_ms += between(plan[s].start, plan[s].done);
                result.waits.push_back(between(plan[s].need, plan[s].start));
            }
        }
        if (active_) active_->collect(origin_, result, trial.active_first);
        if (computes) result.first_layer_ms = between(origin_, plan[0].start);
        if (computes) verify_queries();
        return result;
    }

    bool mechanics_;
    Backend backend_;
    std::size_t steps_, step_bytes_, entry_bytes_, entries_, weight_bytes_, depth_;
    Allocation host_, weights_, scratch_, queries_;
    std::size_t descriptor_bytes_;
    Allocation host_descriptors_, device_descriptors_;
    void* mapped_host_ = nullptr;
    Stream copy_, compute_;
    Event origin_;
    std::unique_ptr<ActiveDecode> active_;
};

double percentile(std::vector<double> values, std::size_t percent) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    return values[(percent * values.size() + 99) / 100 - 1];
}

void calibration_probe(const char* phase) {
    constexpr std::size_t tokens = 8192;
    constexpr std::size_t bytes = tokens * (chunk_bytes / tokens_per_chunk);
    ActiveDecode probe(bytes, 5, false);
    Stream origin_stream;
    Event origin;
    for (const bool measured : {false, true}) {
        probe.reset(false);
        origin.record(origin_stream);
        probe.enqueue(origin, false);
        Result result;
        probe.collect(origin, result, false);
        if (measured) {
            std::cout << "Calibration " << phase << " | resident tokens " << tokens << " | bytes " << bytes
                      << " | median scan " << percentile(result.active_steps, 50) << " ms | scans_ms";
            for (const auto scan : result.active_steps) std::cout << ',' << scan;
            std::cout << '\n';
        }
    }
}

struct Summary {
    double device, copy, compute, active_p95, active_p99, joint;
};

std::string trial_name(Trial trial) {
    return std::string(name(trial.mode)) + (trial.active_first ? "-active-first" : "");
}

Summary report(Trial trial, const std::vector<Result>& results) {
    const auto label = trial_name(trial);
    std::vector<double> wall, device, first, copy, compute, steady_wait, buffer_waits, active_steps, overlapping_steps, joint;
    std::vector<double> active_gaps, overlapping_gaps;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        wall.push_back(r.wall_ms);
        device.push_back(r.device_ms);
        first.push_back(r.first_layer_ms);
        copy.push_back(r.copy_ms);
        compute.push_back(r.compute_ms);
        std::cout << label << ',' << i + 1 << ',' << r.wall_ms << ',' << r.device_ms
                  << ',' << r.first_layer_ms << ',' << r.copy_ms << ',' << r.compute_ms << '\n';
        for (std::size_t s = 0; s < r.waits.size(); ++s) {
            std::cout << "wait," << label << ',' << i + 1 << ',' << s << ',' << r.waits[s] << '\n';
            if (s) steady_wait.push_back(r.waits[s]);
        }
        for (std::size_t s = 0; s < r.buffer_waits.size(); ++s) {
            std::cout << "buffer-wait," << label << ',' << i + 1 << ',' << s << ',' << r.buffer_waits[s] << '\n';
            buffer_waits.push_back(r.buffer_waits[s]);
        }
        if (!r.active_steps.empty()) {
            joint.push_back(r.joint_device_ms);
            std::cout << "joint," << label << ',' << i + 1 << ',' << r.joint_device_ms << '\n';
        }
        for (std::size_t s = 0; s < r.active_steps.size(); ++s) {
            const bool overlaps = r.active_starts[s] < r.device_ms;
            std::cout << "active-step," << label << ',' << i + 1 << ',' << s << ','
                      << r.active_starts[s] << ',' << r.active_steps[s] << ',' << overlaps << '\n';
            active_steps.push_back(r.active_steps[s]);
            if (overlaps) overlapping_steps.push_back(r.active_steps[s]);
            if (s != 0) {
                const auto gap = r.active_starts[s] + r.active_steps[s] -
                    (r.active_starts[s - 1] + r.active_steps[s - 1]);
                active_gaps.push_back(gap);
                if (overlaps) overlapping_gaps.push_back(gap);
            }
        }
    }
    const Summary summary{percentile(device, 50), percentile(copy, 50), percentile(compute, 50),
                          percentile(active_steps, 95), percentile(active_steps, 99), percentile(joint, 50)};
    if (trial.mode != Mode::ActiveOnly) std::cout << "summary " << label << " | median wall " << percentile(wall, 50)
              << " ms | median device " << summary.device << " ms | p95 device "
              << percentile(device, 95) << " ms | median time to first consumer "
              << percentile(first, 50) << " ms | median summed copy " << summary.copy
              << " ms | median summed compute " << summary.compute << " ms | steady wait p50 "
              << percentile(steady_wait, 50) << " ms | steady wait p95 " << percentile(steady_wait, 95)
              << " ms | steady wait samples " << steady_wait.size() << '\n';
    if (!buffer_waits.empty()) {
        std::cout << "buffer reuse " << label << " | p50 " << percentile(buffer_waits, 50)
                  << " ms | p95 " << percentile(buffer_waits, 95) << " ms | samples " << buffer_waits.size() << '\n';
    }
    if (!active_steps.empty()) {
        std::cout << "active summary " << label << " | p50 step " << percentile(active_steps, 50)
                  << " ms | p95 step " << summary.active_p95 << " ms | overlapping step p95 ";
        if (overlapping_steps.empty()) std::cout << "unavailable";
        else std::cout << percentile(overlapping_steps, 95) << " ms";
        std::cout << " | overlapping steps " << overlapping_steps.size() << " / " << active_steps.size()
                  << " | median joint time " << summary.joint << " ms\n";
        const auto tails = [&](const char* metric, const char* window, const std::vector<double>& times) {
            if (times.empty()) return;
            std::cout << "active tail " << label << " | " << metric << " | " << window
                      << " | p95 " << percentile(times, 95) << " ms | p99 " << percentile(times, 99)
                      << " ms | max " << *std::max_element(times.begin(), times.end())
                      << " ms | samples " << times.size() << '\n';
        };
        tails("step", "all", active_steps);
        tails("step", "overlap", overlapping_steps);
        tails("completion gap", "all", active_gaps);
        tails("completion gap", "overlap", overlapping_gaps);
    }
    return summary;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool mechanics = argc == 2 && std::string_view(argv[1]) == "mechanics";
        const bool compare_priority = argc == 9 && std::string_view(argv[8]) == "--compare-priority";
        const bool decode = (argc == 6 || argc == 8 || compare_priority) && std::string_view(argv[1]) == "layers";
        if (!mechanics && !decode) {
            std::cerr << "Usage: paged-kv-stage3 mechanics | layers BACKEND WEIGHT_MIB DEPTH REPEATS"
                         " [ACTIVE_CONTEXT_TOKENS ACTIVE_STEPS [--compare-priority]]\n";
            return 2;
        }
        const auto backend = mechanics ? Backend::PackedDma : parse_backend(argv[2]);
        const auto weight_mib = mechanics ? 0 : parse_number(argv[3]);
        const auto depth = mechanics ? 2 : parse_number(argv[4]);
        const auto repetitions = mechanics ? 1 : parse_number(argv[5]);
        const auto active_tokens = argc >= 8 ? parse_number(argv[6]) : 0;
        const auto active_steps = argc >= 8 ? parse_number(argv[7]) : 0;
        constexpr auto bytes_per_token = chunk_bytes / tokens_per_chunk;
        if ((depth != 2 && depth != 3) || !repetitions || repetitions > 10000 ||
            weight_mib > std::numeric_limits<std::size_t>::max() / mib) {
            throw std::invalid_argument("invalid depth, repetition count, or weight size");
        }
        if (argc >= 8 && (!active_tokens || !active_steps || active_steps > 4096 ||
                          active_tokens > std::numeric_limits<std::size_t>::max() / bytes_per_token)) {
            throw std::invalid_argument("invalid active context or decode step count");
        }
        std::cout << "Stage 3 " << (mechanics ? "mechanics" : "layer pipeline") << " | backend "
                  << (mechanics ? "packed-dma" : argv[2]) << " | restored tokens 2048 | layers 36"
                  << " | HtoD bytes 301989888 | tokens per resident chunk 256 | steps "
                  << (mechanics ? chunks : layers) << " | weight MiB per layer " << weight_mib
                  << " | depth " << depth << " | repetitions " << repetitions << '\n';
        if (active_steps) {
            std::cout << "Shared GPU | active resident tokens " << active_tokens << " | active steps "
                      << active_steps << " | resident KV bytes " << active_tokens * bytes_per_token << '\n';
        }
        int device = 0;
        char bus_id[32]{};
        check(cudaGetDevice(&device), "query benchmark CUDA device");
        check(cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), device), "query benchmark device PCI bus ID");
        std::cout << "CUDA device " << device << " | PCI bus ID " << bus_id << '\n';
        std::cout << std::fixed << std::setprecision(6);
        if (!mechanics) calibration_probe("before");
        auto bench = std::make_unique<Benchmark>(mechanics, backend, weight_mib * mib, depth,
            active_tokens * bytes_per_token, active_steps, compare_priority);
        bench->verify_staged_copies();
        bench->verify_negative_control();
        if (mechanics) {
            bench->measure({{Mode::Serialized}, {Mode::Pipeline}}, 1);
            std::cout << "Mechanics verified: both schedules match every query; stale input rejected.\n";
            return 0;
        }
        std::cout << std::fixed << std::setprecision(6)
                  << "mode,sample,wall_ms,device_ms,first_consumer_ms,summed_copy_ms,summed_compute_ms\n";
        std::vector<Trial> modes = active_steps
            ? std::vector<Trial>{{Mode::ActiveOnly}, {Mode::Serialized}, {Mode::Pipeline}}
            : std::vector<Trial>{{Mode::CopyOnly}, {Mode::ComputeOnly}, {Mode::WholeBlocking},
                                 {Mode::Serialized}, {Mode::Pipeline}};
        if (compare_priority) {
            modes.insert(modes.end(), {{Mode::ActiveOnly, true}, {Mode::Serialized, true}, {Mode::Pipeline, true}});
        }
        const auto results = bench->measure(modes, repetitions);
        std::vector<Summary> summaries;
        for (std::size_t i = 0; i < modes.size(); ++i) {
            std::cout << "mode " << trial_name(modes[i]) << " | device KV buffer bytes "
                      << bench->buffer_bytes(modes[i].mode) << '\n';
            summaries.push_back(report(modes[i], results[i]));
        }
        if (active_steps) {
            const auto& background = summaries[0];
            const auto& serialized = summaries[1];
            const auto& pipeline = summaries[2];
            std::cout << "shared comparison | resume gain pct " << 100 * (1 - pipeline.device / serialized.device)
                      << " | active p95 slowdown pct vs active-only serialized "
                      << 100 * (serialized.active_p95 / background.active_p95 - 1)
                      << " | pipelined " << 100 * (pipeline.active_p95 / background.active_p95 - 1)
                      << '\n';
            if (compare_priority) {
                const auto& high_background = summaries[3];
                for (std::size_t i : {std::size_t{1}, std::size_t{2}}) {
                    const auto& equal = summaries[i];
                    const auto& high = summaries[i + 3];
                    std::cout << "priority comparison " << name(modes[i].mode)
                              << " | resume change pct " << 100 * (high.device / equal.device - 1)
                              << " | active p95 change pct " << 100 * (high.active_p95 / equal.active_p95 - 1)
                              << " | active p99 change pct " << 100 * (high.active_p99 / equal.active_p99 - 1)
                              << " | joint time change pct " << 100 * (high.joint / equal.joint - 1)
                              << " | active-first p99 slowdown vs active-first only pct "
                              << 100 * (high.active_p99 / high_background.active_p99 - 1) << '\n';
                }
            }
            bench.reset();
            calibration_probe("after");
            std::cout << "Shared run verified: restored KV, resumed queries, and active decode checksums.\n";
            return 0;
        }
        const auto& copy = summaries[0];
        const auto& compute = summaries[1];
        const auto& serialized = summaries[3];
        const auto& pipeline = summaries[4];
        const double c = copy.copy / layers;
        const double k = compute.compute / layers;
        const double ideal = c + k + (layers - 1) * std::max(c, k);
        std::cout << "model | measured compute/copy ratio " << k / c << " | finite ideal " << ideal
                  << " ms | pipeline compute slowdown pct " << 100 * (pipeline.compute / compute.compute - 1)
                  << " | overlap efficiency ";
        if (serialized.device > ideal && pipeline.device >= ideal * 0.98) {
            std::cout << (serialized.device - pipeline.device) / (serialized.device - ideal);
        }
        else std::cout << "unavailable";
        std::cout << '\n';
        bench.reset();
        calibration_probe("after");
        std::cout << "Stage 3 verified: restored bytes, every chained query, and stale-input negative control.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
