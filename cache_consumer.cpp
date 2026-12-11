#include "cuda_stage3_compute.hpp"
#include "paged_kv.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Word = kv::Stage3Word;
using Clock = std::chrono::steady_clock;
constexpr std::size_t layers = 36;
constexpr std::size_t group_tokens = 16;
constexpr std::size_t mib = 1024 * 1024;
constexpr kv::RequestId request = 1;
constexpr unsigned seed_byte = 7;
constexpr unsigned weight_byte = 3;
constexpr std::size_t resume_after_steps = 8;
constexpr auto resume_window = std::chrono::milliseconds(80);
constexpr auto resume_tail = std::chrono::milliseconds(40);
constexpr std::size_t bytes_per_token = 2 * 8 * 128 * 2 * layers;
constexpr std::size_t first_band_step = 50;
constexpr double slow_service_ms = 10.0;

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

class Event {
public:
    Event() { check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void record(cudaStream_t stream) { check(cudaEventRecord(event_, stream), "cudaEventRecord"); }
    void wait() const { check(cudaEventSynchronize(event_), "cudaEventSynchronize"); }
    double since(const Event& start) const {
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start.event_, event_), "cudaEventElapsedTime");
        return ms;
    }

private:
    cudaEvent_t event_{};
};

class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~Stream() {
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    operator cudaStream_t() const { return stream_; }

private:
    cudaStream_t stream_{};
};

class Buffer {
public:
    explicit Buffer(std::size_t bytes, bool pinned = false) : pinned_(pinned) {
        if (bytes) {
            check(pinned ? cudaMallocHost(&data_, bytes) : cudaMalloc(&data_, bytes),
                  pinned ? "cudaMallocHost" : "cudaMalloc");
        }
    }
    ~Buffer() {
        if (!data_) return;
        if (pinned_) cudaFreeHost(data_);
        else cudaFree(data_);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* data() const { return data_; }

private:
    void* data_ = nullptr;
    bool pinned_;
};

enum class Mode { Whole, Serial, Pipeline, WholeChunked, Chunked, Paced };
constexpr std::array modes{Mode::Whole, Mode::Serial, Mode::Pipeline};
constexpr std::array names{"whole-blocking", "layer-serialized", "layer-pipeline"};

struct Sample {
    double wall_ms;
    double device_ms;
    double first_ms;
    std::size_t batches;
};

unsigned page_byte(std::size_t group, std::size_t layer) {
    return 1 + static_cast<unsigned>((group * layers + layer) % 131);
}

Word repeated_byte(unsigned byte) {
    return Word{0x01010101} * byte;
}

Word transformed(Word word, Word query) {
    return word * (query | 1U) + (word >> 16);
}

class Benchmark {
public:
    Benchmark(std::size_t restore_groups, std::size_t request_groups, std::size_t weight_bytes)
        : restore_groups_(restore_groups), groups_(request_groups), weight_bytes_(weight_bytes),
          layout_{group_tokens, 8, 128, 2, layers, true}, page_bytes_(layout_.page_bytes()),
          cache_(layout_, kv::make_cuda_backend({layout_.slot_bytes(), groups_, restore_groups_})),
          host_table_(layers * table_bytes(), true), device_table_(layers * table_bytes()),
          weights_(weight_bytes_), scratch_(2 * kv::stage3_partials * sizeof(Word)),
          queries_((layers + 1) * sizeof(Word)) {
        if (weight_bytes_) {
            check(cudaMemsetAsync(weights_.data(), weight_byte, weight_bytes_, stream_), "initialize weights");
        }
        cache_.start(request);
        cache_.append(request, groups_, [](const kv::Block& block, std::byte* page, std::size_t bytes) {
            std::memset(page, page_byte(block.id / layers, block.layer), bytes);
        });
    }

    void prepare() {
        cache_.pause(request);
        cache_.ensure_gpu_free(restore_groups_);
        // Overwrite the freed device slots so an omitted restore cannot pass
        // by reading the previous trial's data.
        constexpr kv::RequestId poison = request + 1;
        cache_.start(poison);
        cache_.append(poison, restore_groups_, [](const kv::Block&, std::byte* page, std::size_t bytes) {
            std::memset(page, 0xEF, bytes);
        });
        cache_.finish(poison);
        before_ = cache_.restores();
        check(cudaMemsetAsync(queries_.data(), seed_byte, sizeof(Word), stream_), "initialize query");
        start_.record(stream_);
        start_.wait();
    }

    Sample consume(Mode mode, std::size_t chunk_bytes = 0, const std::function<void()>& give_way = {}) {
        const auto wall_start = Clock::now();
        start_.record(stream_);
        const bool whole = mode == Mode::Whole || mode == Mode::WholeChunked;
        if (whole) cache_.resume(request);
        else cache_.begin_resume(request, mode == Mode::Serial ? 0 : 1);

        auto* queries = static_cast<Word*>(queries_.data());
        auto* host_table = static_cast<const void**>(host_table_.data());
        auto* device_table = static_cast<const void**>(device_table_.data());
        for (std::size_t layer = 0; layer < layers; ++layer) {
            // Match host admission across chunked blocking and prefetch.
            // The legacy whole-blocking baseline still queues all layers.
            if (mode != Mode::Whole && layer) done_.wait();
            const auto pages = cache_.pin_layer_pages(request, layer, stream_);
            auto* host_pages = host_table + layer * groups_;
            auto* device_pages = device_table + layer * groups_;
            std::copy(pages.begin(), pages.end(), host_pages);
            check(cudaMemcpyAsync(device_pages, host_pages, table_bytes(), cudaMemcpyHostToDevice, stream_),
                  "upload layer page addresses");
            if (mode == Mode::Paced) give_way();
            if (!layer) first_.record(stream_);
            auto* partials = static_cast<Word*>(scratch_.data());
            if (mode == Mode::WholeChunked || mode == Mode::Chunked || mode == Mode::Paced) {
                const auto yield = [&] {
                    if (mode == Mode::Paced) {
                        chunk_done_.record(stream_);
                        chunk_done_.wait();
                        give_way();
                    }
                };
                check(kv::launch_cache_layer_pages(device_pages, groups_, page_bytes_, partials,
                                                   queries + layer, stream_), "scan layer KV");
                for (std::size_t at = 0; at < weight_bytes_;) {
                    yield();
                    const auto bytes = std::min(chunk_bytes, weight_bytes_ - at);
                    check(kv::launch_cache_weight_chunk(static_cast<const std::byte*>(weights_.data()) + at,
                                                       bytes, partials, queries + layer, at != 0, stream_),
                          "scan weight chunk");
                    at += bytes;
                }
                yield();
                check(kv::finish_cache_layer(partials, queries + layer, queries + layer + 1, stream_),
                      "finish chunked cache consumer");
            } else {
                check(kv::launch_cache_layer_consumer(device_pages, groups_, page_bytes_, weights_.data(),
                            weight_bytes_, partials, queries + layer, queries + layer + 1, stream_),
                      "launch cache consumer");
            }
            if (mode != Mode::Whole || layer + 1 == layers) done_.record(stream_);
        }
        done_.wait();
        cache_.wait_resume(request);
        const auto wall_ms = milliseconds(Clock::now() - wall_start);
        const auto after = cache_.restores();
        const auto batches = after.batches - before_.batches;
        if (after.pages - before_.pages != restore_groups_ ||
            batches != (whole ? 1U : layers) || cache_.host_free() != restore_groups_) {
            throw std::logic_error("unexpected restore counts or a leaked host slot");
        }
        return {wall_ms, done_.since(start_), first_.since(start_), batches};
    }

    void verify_consumption() {
        for (std::size_t i = 0; i < layers * groups_; ++i) cache_.unpin(request, i);
        verify(static_cast<const Word*>(queries_.data()));
    }

    void finish_control() { cache_.resume(request); }

    Sample run(Mode mode) {
        prepare();
        const auto sample = consume(mode);
        verify_consumption();
        return sample;
    }

    std::size_t restore_bytes() const { return restore_groups_ * layout_.slot_bytes(); }

private:
    std::size_t table_bytes() const { return groups_ * sizeof(void*); }

    void verify(const Word* queries) const {
        std::array<Word, layers + 1> actual{};
        check(cudaMemcpy(actual.data(), queries, sizeof(actual), cudaMemcpyDeviceToHost), "read query chain");
        auto expected = repeated_byte(seed_byte);
        for (std::size_t layer = 0; layer < layers; ++layer) {
            Word sum = transformed(repeated_byte(weight_byte), expected) *
                       static_cast<Word>(weight_bytes_ / sizeof(Word));
            for (std::size_t group = 0; group < groups_; ++group) {
                sum += transformed(repeated_byte(page_byte(group, layer)), expected) *
                       static_cast<Word>(page_bytes_ / sizeof(Word)) * static_cast<Word>(group + 1);
            }
            expected = ((expected ^ sum) * 1664525U) + 1013904223U;
            if (actual[layer + 1] != expected) {
                throw std::runtime_error("query verification failed at layer " + std::to_string(layer));
            }
        }
    }

    std::size_t restore_groups_;
    std::size_t groups_;
    std::size_t weight_bytes_;
    kv::Layout layout_;
    std::size_t page_bytes_;
    kv::Cache cache_;
    Buffer host_table_;
    Buffer device_table_;
    Buffer weights_;
    Buffer scratch_;
    Buffer queries_;
    Event start_;
    Event first_;
    Event done_;
    Event chunk_done_;
    kv::TransferStats before_{};
    Stream stream_;  // Drain the consumer before releasing its allocations or the cache.
};

std::size_t number(const char* argument) {
    const std::string_view input(argument);
    std::size_t value = 0;
    const auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    if (result.ec != std::errc{} || result.ptr != input.data() + input.size()) {
        throw std::invalid_argument("expected an unsigned integer");
    }
    return value;
}

double percentile(std::vector<double> values, double p) {
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(std::ceil(p * values.size())) - 1];
}

double percentile(const std::vector<Sample>& samples, double Sample::*metric, double p) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) values.push_back(sample.*metric);
    return percentile(std::move(values), p);
}

struct ActiveStep {
    double arrival_ms;
    double submitted_ms;
    double started_ms;
    double completed_ms;
    double service_ms;
};

class ActiveAdmission {
public:
    void submitted(std::size_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        submitted_ = count;
        ready_.notify_one();
    }

    void finished() {
        std::lock_guard<std::mutex> lock(mutex_);
        finished_ = true;
        ready_.notify_one();
    }

    void wait_until_submitted(std::size_t due) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return submitted_ >= due || finished_; });
    }

private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::size_t submitted_ = 0;
    bool finished_ = false;
};

class ActiveDecode {
public:
    ActiveDecode(std::size_t bytes, std::size_t capacity)
        : bytes_(bytes), kv_(bytes), scratch_(2 * kv::stage3_partials * sizeof(Word)),
          queries_((capacity + 1) * sizeof(Word)), starts_(std::make_unique<Event[]>(capacity)),
          ends_(std::make_unique<Event[]>(capacity)) {
        check(cudaGetDevice(&device_), "get active device");
        check(cudaMemsetAsync(kv_.data(), 5, bytes_, stream_), "initialize resident active KV");
    }

    void reset() {
        check(cudaMemsetAsync(queries_.data(), seed_byte, sizeof(Word), stream_), "seed active query");
        check(cudaStreamSynchronize(stream_), "drain active initialization");
        const auto before = Clock::now();
        origin_.record(stream_);
        origin_.wait();
        const auto after = Clock::now();
        anchor_ = before + (after - before) / 2;
        anchor_uncertainty_ms_ = milliseconds(after - before) / 2;
    }

    std::vector<ActiveStep> run(std::size_t count, Clock::time_point epoch, Clock::duration period,
                                ActiveAdmission* admission = nullptr) {
        check(cudaSetDevice(device_), "select active device");
        std::vector<ActiveStep> steps;
        steps.reserve(count);
        auto* query = static_cast<Word*>(queries_.data());
        for (std::size_t i = 0; i < count; ++i) {
            const auto arrival = epoch + static_cast<Clock::duration::rep>(i) * period;
            if (period != Clock::duration::zero()) std::this_thread::sleep_until(arrival);
            steps.push_back({milliseconds(arrival - epoch), milliseconds(Clock::now() - epoch), 0, 0, 0});
            starts_[i].record(stream_);
            check(kv::launch_stage3_consumer(kv_.data(), bytes_, nullptr, 0,
                      static_cast<Word*>(scratch_.data()), query + i, query + i + 1, stream_),
                  "launch active decode proxy");
            ends_[i].record(stream_);
            if (admission) admission->submitted(i + 1);
        }
        ends_[count - 1].wait();
        const auto anchor_ms = milliseconds(anchor_ - epoch);
        for (std::size_t i = 0; i < count; ++i) {
            steps[i].started_ms = anchor_ms + starts_[i].since(origin_);
            steps[i].completed_ms = anchor_ms + ends_[i].since(origin_);
            steps[i].service_ms = ends_[i].since(starts_[i]);
        }
        return steps;
    }

    void verify(std::size_t count) const {
        std::vector<Word> observed(count + 1);
        check(cudaMemcpy(observed.data(), queries_.data(), observed.size() * sizeof(Word),
                         cudaMemcpyDeviceToHost), "read active query chain");
        auto expected = repeated_byte(seed_byte);
        for (std::size_t i = 0; i < count; ++i) {
            const auto sum = transformed(repeated_byte(5), expected) * static_cast<Word>(bytes_ / sizeof(Word));
            expected = ((expected ^ sum) * 1664525U) + 1013904223U;
            if (observed[i + 1] != expected) throw std::runtime_error("active query verification failed");
        }
    }

    double anchor_uncertainty_ms() const { return anchor_uncertainty_ms_; }

private:
    std::size_t bytes_;
    int device_ = 0;
    Buffer kv_;
    Buffer scratch_;
    Buffer queries_;
    std::unique_ptr<Event[]> starts_;
    std::unique_ptr<Event[]> ends_;
    Event origin_;
    Clock::time_point anchor_{};
    double anchor_uncertainty_ms_ = 0;
    Stream stream_;
};

struct SharedTrial {
    Sample resume{};
    std::vector<ActiveStep> active;
    double resume_started_ms = 0;
    double resume_completed_ms = 0;
    double anchor_uncertainty_ms = 0;
    std::int64_t epoch_unix_ms = 0;
};

template <typename Resume>
SharedTrial run_with_active(ActiveDecode& active, std::size_t steps, Clock::duration period,
                            bool has_resume, bool paced, Resume resume) {
    active.reset();
    constexpr auto lead = std::chrono::milliseconds(10);
    const auto epoch = Clock::now() + lead;
    const auto epoch_unix = std::chrono::system_clock::now() + lead;
    ActiveAdmission admission;
    auto work = std::async(std::launch::async, [&] {
        try {
            auto results = active.run(steps, epoch, period, paced ? &admission : nullptr);
            if (paced) admission.finished();
            return results;
        } catch (...) {
            if (paced) admission.finished();
            throw;
        }
    });
    SharedTrial trial;
    trial.epoch_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        epoch_unix.time_since_epoch()).count();
    if (has_resume) {
        std::this_thread::sleep_until(epoch + resume_after_steps * period);
        trial.resume_started_ms = milliseconds(Clock::now() - epoch);
        const auto give_way = [&] {
            const auto elapsed = Clock::now() - epoch;
            if (elapsed < Clock::duration::zero()) return;
            const auto due = std::min(steps, static_cast<std::size_t>(elapsed / period) + 1);
            admission.wait_until_submitted(due);
        };
        trial.resume = resume(give_way);
        trial.resume_completed_ms = milliseconds(Clock::now() - epoch);
    }
    trial.active = work.get();
    trial.anchor_uncertainty_ms = active.anchor_uncertainty_ms();
    active.verify(steps);
    return trial;
}

SharedTrial run_shared(Benchmark& bench, ActiveDecode& active, std::optional<Mode> mode,
                       std::size_t steps, Clock::duration period, std::size_t chunk_bytes) {
    bench.prepare();
    auto trial = run_with_active(active, steps, period, mode.has_value(), mode == Mode::Paced,
        [&](const auto& give_way) { return bench.consume(*mode, chunk_bytes, give_way); });
    if (mode) bench.verify_consumption();
    else bench.finish_control();
    return trial;
}

enum class ServiceBand { Fast, Slow, Mixed };
constexpr std::array band_names{"fast", "slow", "mixed"};

ServiceBand service_band(const std::vector<ActiveStep>& samples, std::size_t first) {
    const auto begin = samples.begin() + first;
    const auto slow = std::count_if(begin, samples.end(), [](const ActiveStep& step) {
        return step.service_ms >= slow_service_ms;
    });
    const auto count = samples.end() - begin;
    if (10 * slow <= count) return ServiceBand::Fast;
    if (10 * slow >= 9 * count) return ServiceBand::Slow;
    return ServiceBand::Mixed;
}

struct Calibration {
    double median_ms;
    ServiceBand band;
};

Calibration calibrate(ActiveDecode& active) {
    constexpr std::size_t count = 40;
    active.reset();
    const auto scan = active.run(count, Clock::now(), Clock::duration::zero());
    active.verify(count);
    std::vector<double> service;
    for (std::size_t i = 8; i < scan.size(); ++i) service.push_back(scan[i].service_ms);
    return {percentile(std::move(service), .5), service_band(scan, 8)};
}

struct SharedSummary {
    std::vector<Sample> resumes;
    std::vector<double> response;
    std::vector<double> window_response;
    std::vector<double> window_service;
    std::vector<double> window_start_delay;
    std::vector<double> resume_window_response;
    std::vector<double> resume_window_start_delay;
    std::vector<double> active_completion_rate;
    std::vector<double> joint_completion_rate;
};

void print_tails(const char* label, const std::vector<double>& samples) {
    if (samples.empty()) throw std::runtime_error("no active latency samples in analysis window");
    std::cout << " | " << label << " p50/p95/p99 ms "
              << percentile(samples, .50) << '/' << percentile(samples, .95) << '/' << percentile(samples, .99)
              << " (n=" << samples.size() << ')';
}

void report_shared_trial(const SharedTrial& trial, SharedSummary& summary, const char* name,
                         std::size_t repeat, Clock::duration period, bool has_resume,
                         double common_end_ms, bool print_rows = true, bool resume_runs_compute = true) {
    const auto last = trial.active.back().completed_ms;
    const auto active_rate = 1000.0 * trial.active.size() / last;
    const auto joint_rate = 1000.0 * (trial.active.size() + (has_resume && resume_runs_compute)) /
                            std::max(last, trial.resume_completed_ms);
    summary.active_completion_rate.push_back(active_rate);
    summary.joint_completion_rate.push_back(joint_rate);
    if (has_resume) summary.resumes.push_back(trial.resume);
    if (print_rows) {
        std::cout << "shared-trial," << name << ',' << repeat << ',' << trial.resume_started_ms << ','
                  << trial.resume_completed_ms << ',' << trial.resume.wall_ms << ',' << trial.resume.device_ms
                  << ',' << trial.resume.first_ms << ',' << trial.resume.batches << ',' << last << ','
                  << active_rate << ',' << joint_rate << ',' << trial.anchor_uncertainty_ms << '\n';
    }
    const auto window_start = milliseconds(resume_after_steps * period);
    const auto window_end = window_start + milliseconds(resume_window);
    for (std::size_t s = 0; s < trial.active.size(); ++s) {
        const auto& step = trial.active[s];
        const auto response = step.completed_ms - step.arrival_ms;
        const bool in_window = step.arrival_ms >= window_start && step.arrival_ms < window_end;
        summary.response.push_back(response);
        if (in_window) {
            summary.window_response.push_back(response);
            summary.window_service.push_back(step.service_ms);
            summary.window_start_delay.push_back(step.started_ms - step.submitted_ms);
        }
        if (step.arrival_ms >= window_start && step.arrival_ms < common_end_ms) {
            summary.resume_window_response.push_back(response);
            summary.resume_window_start_delay.push_back(step.started_ms - step.submitted_ms);
        }
        if (print_rows) {
            std::cout << "active-step," << name << ',' << repeat << ',' << s + 1 << ',' << step.arrival_ms
                      << ',' << step.submitted_ms << ',' << step.started_ms << ',' << step.completed_ms
                      << ',' << response << ',' << step.service_ms << ',' << in_window << '\n';
        }
    }
}

void print_shared_summary(const SharedSummary& summary, const char* prefix, const char* name, bool report_start_delay, bool show_first_consumer = true) {
    std::cout << prefix << ' ' << name;
    if (!summary.resumes.empty()) {
        std::cout << " | resume wall p50/p95 ms " << percentile(summary.resumes, &Sample::wall_ms, .50)
                  << '/' << percentile(summary.resumes, &Sample::wall_ms, .95);
        if (show_first_consumer) {
            std::cout << " | first consumer p50 ms " << percentile(summary.resumes, &Sample::first_ms, .50);
        }
    }
    print_tails("active response", summary.response);
    print_tails("window response", summary.window_response);
    print_tails("window service", summary.window_service);
    if (report_start_delay) print_tails("window submit-to-start", summary.window_start_delay);
    if (!summary.resume_window_response.empty()) {
        print_tails("resume-plus-tail response", summary.resume_window_response);
        print_tails("resume-plus-tail submit-to-start", summary.resume_window_start_delay);
    }
    std::cout << " | active completion rate p50 " << percentile(summary.active_completion_rate, .5)
              << " steps/s | joint completion rate p50 " << percentile(summary.joint_completion_rate, .5)
              << " steps/s\n";
}

void shared_benchmark(Benchmark& bench, std::size_t active_tokens, std::size_t steps,
                      std::size_t rate, bool fixed, std::size_t repeats, std::size_t chunk_bytes) {
    ActiveDecode active(active_tokens * bytes_per_token, std::max(steps, std::size_t{40}));
    const auto baseline = calibrate(active);
    const auto period = fixed
        ? std::chrono::duration_cast<Clock::duration>(std::chrono::microseconds(rate))
        : std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double, std::milli>(baseline.median_ms * 100 / rate));
    if (period <= Clock::duration::zero() || (steps - resume_after_steps) * period < resume_window) {
        throw std::invalid_argument("increase active steps to cover the 80 ms analysis window at the calibrated rate");
    }
    std::cout << "Active resident tokens " << active_tokens << " | active steps per trial " << steps
              << (fixed ? " | fixed period us " : " | target load pct ") << rate
              << " | calibrated service p50 " << baseline.median_ms
              << " ms | step period " << milliseconds(period) << " ms | offered steps/s "
              << 1000 / milliseconds(period) << " | resume scheduled at " << milliseconds(resume_after_steps * period)
              << " ms | matched arrival window " << milliseconds(resume_window) << " ms\n";
    std::vector<std::optional<Mode>> shared_modes{std::nullopt, Mode::Whole, Mode::Pipeline};
    std::vector<const char*> shared_names{"active-only", "whole-blocking", "layer-pipeline"};
    if (chunk_bytes) {
        shared_modes.insert(shared_modes.end(), {Mode::WholeChunked, Mode::Chunked, Mode::Paced});
        shared_names.insert(shared_names.end(), {"whole-chunked", "layer-chunked", "layer-paced"});
        std::cout << "Weight chunk bytes " << chunk_bytes
                  << " | layer restore lookahead 1 | common resume tail " << milliseconds(resume_tail) << " ms\n";
    }
    const auto mode_count = shared_modes.size();
    std::vector<SharedSummary> shared(mode_count);
    std::array<std::vector<SharedSummary>, 2> matched{
        std::vector<SharedSummary>(mode_count), std::vector<SharedSummary>(mode_count)};
    std::array<std::size_t, band_names.size()> matched_counts{};
    std::vector<std::array<std::size_t, band_names.size()>> mode_band_counts(mode_count);
    std::vector<double> chunked_resume_savings;
    std::array<std::vector<double>, 2> matched_chunked_resume_savings;
    std::size_t truncated_windows = 0;
    for (const auto mode : shared_modes) run_shared(bench, active, mode, steps, period, chunk_bytes);
    std::cout << "record,mode,repeat,resume_started_ms,resume_completed_ms,resume_wall_ms,resume_device_ms,first_consumer_ms,restore_batches,last_active_ms,active_steps_per_s,joint_steps_per_s,anchor_uncertainty_ms\n"
              << "record,mode,repeat,step,arrival_ms,submitted_ms,started_ms,completed_ms,response_ms,service_ms,in_resume_window\n";
    if (fixed) {
        std::cout << "record,repeat,before_p50_ms,after_p50_ms,before_band,after_band,matched_band\n"
                  << "record,mode,repeat,epoch_unix_ms,service_band\n";
    }
    if (chunk_bytes) {
        std::cout << "record,repeat,resume_start_ms,requested_end_ms,observed_end_ms,active_arrivals,truncated\n"
                  << "record,repeat,matched_band,whole_chunked_ms,layer_chunked_ms,prefetch_saved_ms\n";
    }
    for (std::size_t r = 0; r < repeats; ++r) {
        const auto before = fixed ? calibrate(active) : baseline;
        std::vector<SharedTrial> trials(mode_count);
        std::vector<ServiceBand> bands(mode_count);
        for (std::size_t offset = 0; offset < shared_modes.size(); ++offset) {
            const auto i = (r + offset) % shared_modes.size();
            trials[i] = run_shared(bench, active, shared_modes[i], steps, period, chunk_bytes);
            if (fixed) {
                bands[i] = service_band(trials[i].active, first_band_step - 1);
                ++mode_band_counts[i][static_cast<std::size_t>(bands[i])];
            }
        }
        const auto after = fixed ? calibrate(active) : baseline;
        auto band = ServiceBand::Mixed;
        if (fixed) {
            if (before.band == after.band &&
                std::all_of(bands.begin(), bands.end(), [&](ServiceBand b) { return b == before.band; })) {
                band = before.band;
            }
            ++matched_counts[static_cast<std::size_t>(band)];
            std::cout << "repeat-calibration," << r + 1 << ',' << before.median_ms << ',' << after.median_ms << ','
                      << band_names[static_cast<std::size_t>(before.band)] << ','
                      << band_names[static_cast<std::size_t>(after.band)] << ','
                      << band_names[static_cast<std::size_t>(band)] << '\n';
        }
        double common_end_ms = 0;
        if (chunk_bytes) {
            const auto last_resume = std::max_element(trials.begin(), trials.end(),
                [](const SharedTrial& a, const SharedTrial& b) {
                    return a.resume_completed_ms < b.resume_completed_ms;
                });
            const auto begin_ms = milliseconds(resume_after_steps * period);
            const auto requested_end_ms = last_resume->resume_completed_ms + milliseconds(resume_tail);
            const auto limit_ms = milliseconds(static_cast<Clock::duration::rep>(steps) * period);
            const bool truncated = requested_end_ms > limit_ms;
            truncated_windows += truncated;
            // Keep short trials in the 80 ms and all-step summaries. A
            // truncated arrival schedule cannot cover the common tail.
            if (!truncated) common_end_ms = requested_end_ms;
            const auto arrivals = std::count_if(trials.front().active.begin(), trials.front().active.end(),
                [&](const ActiveStep& step) {
                    return step.arrival_ms >= begin_ms && step.arrival_ms < common_end_ms;
                });
            std::cout << "resume-window," << r + 1 << ',' << begin_ms << ',' << requested_end_ms << ','
                      << std::min(requested_end_ms, limit_ms) << ',' << arrivals << ',' << truncated << '\n';
            const auto sample_for = [&](Mode mode) {
                const auto i = std::find(shared_modes.begin(), shared_modes.end(), mode) - shared_modes.begin();
                return trials.at(i).resume.wall_ms;
            };
            const auto whole_ms = sample_for(Mode::WholeChunked);
            const auto layer_ms = sample_for(Mode::Chunked);
            const auto saved = whole_ms - layer_ms;
            chunked_resume_savings.push_back(saved);
            if (band != ServiceBand::Mixed) {
                matched_chunked_resume_savings[static_cast<std::size_t>(band)].push_back(saved);
            }
            std::cout << "paired-chunked-resume," << r + 1 << ',' << band_names[static_cast<std::size_t>(band)]
                      << ',' << whole_ms << ',' << layer_ms << ',' << saved << '\n';
        }
        for (std::size_t offset = 0; offset < shared_modes.size(); ++offset) {
            const auto i = (r + offset) % shared_modes.size();
            const auto& trial = trials[i];
            const bool has_resume = shared_modes[i].has_value();
            if (fixed) {
                std::cout << "trial-service-band," << shared_names[i] << ',' << r + 1 << ','
                          << trial.epoch_unix_ms << ',' << band_names[static_cast<std::size_t>(bands[i])] << '\n';
                if (band != ServiceBand::Mixed) {
                    report_shared_trial(trial, matched[static_cast<std::size_t>(band)][i], shared_names[i],
                                        r + 1, period, has_resume, common_end_ms, false);
                }
            }
            report_shared_trial(trial, shared[i], shared_names[i], r + 1, period, has_resume, common_end_ms);
        }
    }
    for (std::size_t i = 0; i < shared.size(); ++i) {
        print_shared_summary(shared[i], "shared summary", shared_names[i], chunk_bytes != 0);
    }
    if (fixed) {
        for (std::size_t mode = 0; mode < mode_count; ++mode) {
            const auto& counts = mode_band_counts[mode];
            std::cout << "Mode bands " << shared_names[mode] << " | fast " << counts[0]
                      << " | slow " << counts[1] << " | mixed " << counts[2]
                      << " | total " << repeats << '\n';
        }
        for (std::size_t i = 0; i < band_names.size(); ++i) {
            std::cout << "Repeat band " << band_names[i] << " | repeats " << matched_counts[i] << '\n';
            if (i < matched.size() && matched_counts[i]) {
                const auto label = std::string("matched ") + band_names[i] + " summary";
                for (std::size_t mode = 0; mode < shared.size(); ++mode) {
                    print_shared_summary(matched[i][mode], label.c_str(), shared_names[mode], chunk_bytes != 0);
                }
            }
        }
    }
    if (chunk_bytes) {
        const auto report_savings = [](const char* cohort, const std::vector<double>& values) {
            if (values.empty()) return;
            const auto wins = std::count_if(values.begin(), values.end(), [](double saved) { return saved > 0; });
            std::cout << "Paired chunked resume " << cohort << " | median prefetch saving "
                      << percentile(values, .50) << " ms | prefetch faster " << wins << '/' << values.size() << '\n';
        };
        report_savings("all", chunked_resume_savings);
        for (std::size_t i = 0; i < matched_chunked_resume_savings.size(); ++i) {
            report_savings(band_names[i], matched_chunked_resume_savings[i]);
        }
        std::cout << "Resume-plus-tail windows omitted for insufficient arrivals " << truncated_windows
                  << '/' << repeats << '\n';
    }
    const auto final = calibrate(active);
    std::cout << "Calibration active service p50 before/after " << baseline.median_ms << '/' << final.median_ms << " ms\n"
              << "Verified all active query chains and restored layer outputs.\n";
}

template <typename Work>
double elapsed_ms(Work&& work) {
    const auto begin = Clock::now();
    work();
    return milliseconds(Clock::now() - begin);
}

void require_page(const std::vector<std::byte>& page, unsigned value) {
    if (!std::all_of(page.begin(), page.end(), [value](std::byte b) { return b == std::byte(value); })) {
        throw std::runtime_error("swap payload verification failed");
    }
}

void copy_ceiling(const kv::Layout& layout, std::size_t groups, std::size_t repeats) {
    auto backend = kv::make_cuda_backend({layout.slot_bytes(), 2 * groups, 2 * groups});
    std::vector<kv::Transfer> offload, restore;
    std::vector<std::byte> page(layout.slot_bytes(), std::byte{0xA1});
    for (std::size_t i = 0; i < groups; ++i) {
        backend->upload(i + groups, page.data());
        restore.push_back({i, i + groups, i + groups});
        offload.push_back({i, i, i});
    }
    backend->copy(kv::Direction::Offload, restore);
    std::fill(page.begin(), page.end(), std::byte{0xB2});
    for (std::size_t i = 0; i < groups; ++i) backend->upload(i, page.data());
    constexpr std::array labels{"d2h-only", "h2d-only", "duplex-serial", "duplex-concurrent"};
    std::array<std::vector<double>, labels.size()> times;
    const auto run = [&](std::size_t mode) {
        return elapsed_ms([&] {
            if (mode == 3) backend->copy_exchange(offload, restore, groups, false);
            else {
                if (mode != 1) backend->copy(kv::Direction::Offload, offload);
                if (mode != 0) backend->copy(kv::Direction::Restore, restore);
            }
        });
    };
    for (std::size_t i = 0; i < labels.size(); ++i) run(i);
    for (std::size_t r = 0; r < repeats; ++r) {
        for (std::size_t at = 0; at < labels.size(); ++at) {
            const auto mode = (r + at) % labels.size();
            const auto ms = run(mode);
            times[mode].push_back(ms);
            std::cout << "swap," << labels[mode] << ',' << r + 1 << ',' << ms << '\n';
        }
    }
    // Validate a fresh exchange. Poison the restore destination and offload
    // host slots so an omitted copy cannot pass using previous trial data.
    std::fill(page.begin(), page.end(), std::byte{0xEF});
    for (std::size_t i = 0; i < 2 * groups; ++i) backend->upload(i, page.data());
    backend->copy(kv::Direction::Offload, offload);
    std::fill(page.begin(), page.end(), std::byte{0xB2});
    for (std::size_t i = 0; i < groups; ++i) backend->upload(i, page.data());
    backend->copy_exchange(offload, restore, groups, false);
    for (const auto& entry : restore) {
        backend->download(entry.gpu_slot, page.data());
        require_page(page, 0xA1);
    }
    std::fill(page.begin(), page.end(), std::byte{0xEF});
    for (std::size_t i = 0; i < groups; ++i) backend->upload(i, page.data());
    backend->copy(kv::Direction::Restore, offload);
    for (const auto& entry : offload) {
        backend->download(entry.gpu_slot, page.data());
        require_page(page, 0xB2);
    }
    for (std::size_t i = 0; i < labels.size(); ++i) {
        std::cout << "swap summary " << labels[i] << " | p50/p95 ms "
                  << percentile(times[i], .50) << '/' << percentile(times[i], .95) << '\n';
    }
}

struct ActiveSwapLoad {
    std::size_t tokens;
    std::size_t steps;
    Clock::duration period;
};

template <typename Swap, typename Verify>
void shared_swap_benchmark(const ActiveSwapLoad& load, std::size_t repeats, Swap swap, Verify verify) {
    constexpr std::array names{"active-only", "cache-evict-then-restore", "cache-pipelined-swap"};
    ActiveDecode active(load.tokens * bytes_per_token, load.steps);
    std::cout << "Swap active resident tokens " << load.tokens << " | active steps " << load.steps
              << " | period ms " << milliseconds(load.period)
              << " | offered steps/s " << 1000 / milliseconds(load.period)
              << " | resume wall is time to KV-ready | no incoming decode in timed swap\n";
    const auto run = [&](std::size_t mode) {
        auto trial = run_with_active(active, load.steps, load.period, mode != 0, false,
                                    [&](const auto&) { return swap(mode == 2); });
        if (mode) verify();
        return trial;
    };
    for (std::size_t i = 0; i < names.size(); ++i) run(i);
    std::cout << "record,mode,repeat,resume_started_ms,resume_completed_ms,resume_wall_ms,resume_device_ms,first_consumer_ms,restore_batches,last_active_ms,active_steps_per_s,joint_steps_per_s,anchor_uncertainty_ms\n"
              << "record,mode,repeat,step,arrival_ms,submitted_ms,started_ms,completed_ms,response_ms,service_ms,in_resume_window\n"
              << "record,repeat,before_p50_ms,after_p50_ms,before_band,after_band,matched_band\n"
              << "record,mode,repeat,epoch_unix_ms,service_band\n"
              << "record,repeat,resume_start_ms,requested_end_ms,observed_end_ms,active_arrivals,truncated\n";
    std::array<SharedSummary, names.size()> all;
    std::array<decltype(all), 2> matched;
    std::array<std::size_t, band_names.size()> band_counts{};
    std::array<std::array<std::size_t, band_names.size()>, names.size()> mode_bands{};
    std::size_t truncated = 0;
    for (std::size_t r = 0; r < repeats; ++r) {
        const auto before = calibrate(active);
        std::array<SharedTrial, names.size()> trials;
        std::array<ServiceBand, names.size()> bands{};
        for (std::size_t at = 0; at < names.size(); ++at) {
            const auto i = (r + at) % names.size();
            trials[i] = run(i);
            bands[i] = service_band(trials[i].active, first_band_step - 1);
            ++mode_bands[i][static_cast<std::size_t>(bands[i])];
        }
        const auto after = calibrate(active);
        const auto band = before.band == after.band &&
            std::all_of(bands.begin(), bands.end(), [&](auto b) { return b == before.band; })
            ? before.band : ServiceBand::Mixed;
        const auto b = static_cast<std::size_t>(band);
        ++band_counts[b];
        std::cout << "repeat-calibration," << r+1 << ',' << before.median_ms << ',' << after.median_ms << ','
                  << band_names[static_cast<std::size_t>(before.band)] << ','
                  << band_names[static_cast<std::size_t>(after.band)] << ',' << band_names[b] << '\n';
        const auto begin_ms = milliseconds(resume_after_steps * load.period);
        const auto end_ms = std::max(trials[1].resume_completed_ms, trials[2].resume_completed_ms) +
                            milliseconds(resume_tail);
        const auto limit_ms = milliseconds(static_cast<Clock::duration::rep>(load.steps) * load.period);
        const bool short_run = end_ms > limit_ms;
        truncated += short_run;
        const auto common_end = short_run ? 0 : end_ms;
        const auto arrivals = std::count_if(trials.front().active.begin(), trials.front().active.end(),
            [&](const ActiveStep& step) { return step.arrival_ms >= begin_ms && step.arrival_ms < common_end; });
        std::cout << "resume-window," << r+1 << ',' << begin_ms << ',' << end_ms << ','
                  << std::min(end_ms, limit_ms) << ',' << arrivals << ',' << short_run << '\n';
        for (std::size_t at = 0; at < names.size(); ++at) {
            const auto i = (r + at) % names.size();
            std::cout << "trial-service-band," << names[i] << ',' << r+1 << ',' << trials[i].epoch_unix_ms
                      << ',' << band_names[static_cast<std::size_t>(bands[i])] << '\n';
            report_shared_trial(trials[i], all[i], names[i], r+1, load.period, i != 0, common_end, true, false);
            if (b < matched.size()) {
                report_shared_trial(trials[i], matched[b][i], names[i], r+1, load.period, i != 0, common_end, false, false);
            }
        }
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        print_shared_summary(all[i], "swap-active summary", names[i], true, false);
        const auto& counts = mode_bands[i];
        std::cout << "Mode bands " << names[i] << " | fast " << counts[0] << " | slow " << counts[1]
                  << " | mixed " << counts[2] << " | total " << repeats << '\n';
    }
    for (std::size_t b = 0; b < band_counts.size(); ++b) {
        std::cout << "Repeat band " << band_names[b] << " | repeats " << band_counts[b] << '\n';
        if (b >= matched.size() || !band_counts[b]) continue;
        const auto label = std::string("matched ") + band_names[b] + " swap-active summary";
        for (std::size_t i = 0; i < names.size(); ++i) {
            print_shared_summary(matched[b][i], label.c_str(), names[i], true, false);
        }
    }
    std::cout << "Resume-plus-tail windows omitted for insufficient arrivals " << truncated << '/' << repeats << '\n'
              << "Verified active query chains and both request payloads after swaps.\n";
}

void swap_benchmark(std::size_t tokens, std::size_t chunk, std::size_t repeats,
                    std::optional<ActiveSwapLoad> load = std::nullopt) {
    const auto groups = tokens / group_tokens;
    if (!tokens || tokens % group_tokens || !chunk || chunk > groups || !repeats) {
        throw std::invalid_argument("swap requires token multiples of 16, a valid chunk in packed slots, and repeats");
    }
    if (tokens > std::numeric_limits<std::size_t>::max() / (4 * bytes_per_token)) {
        throw std::invalid_argument("swap token count is too large");
    }
    int device = 0, engines = 0;
    check(cudaGetDevice(&device), "get swap device");
    check(cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, device), "get copy engine count");
    const kv::Layout layout{group_tokens, 8, 128, 2, layers, true};
    std::cout << "Swap | incoming tokens " << tokens << " | victim tokens " << tokens
              << " | bytes each direction " << groups * layout.slot_bytes() << " | packed slots " << groups
              << " | exchange chunk slots " << chunk << " | CUDA async engines " << engines << '\n'
              << std::fixed << std::setprecision(6);
    if (!load) {
        std::cout << "record,mode,repeat,wall_ms\n";
        copy_ceiling(layout, groups, repeats);
    }

    kv::Cache cache(layout, kv::make_cuda_backend({layout.slot_bytes(), groups, 2 * groups}));
    const auto slot_value = [](kv::RequestId id, std::size_t group) {
        return static_cast<unsigned>((id * 71 + group) % 251 + 1);
    };
    for (kv::RequestId id : {1U, 2U}) {
        cache.start(id);
        cache.append(id, groups, [&](const kv::Block& block, std::byte* out, std::size_t count) {
            std::memset(out, slot_value(id, block.id / layers - (id - 1) * groups), count);
        });
        cache.pause(id);
    }
    std::vector<std::byte> page(layout.slot_bytes());
    const auto verify = [&](kv::RequestId id) {
        for (std::size_t i = 0; i < groups; ++i) {
            const auto* address = cache.pin(id, i * layers);
            check(cudaMemcpy(page.data(), address, page.size(), cudaMemcpyDeviceToHost), "validate swap slot");
            cache.unpin(id, i * layers);
            require_page(page, slot_value(id, i));
        }
    };
    constexpr kv::RequestId incoming = 1, victim = 2;
    constexpr std::array names{"cache-evict-then-restore", "cache-pipelined-swap"};
    std::array<std::vector<double>, names.size()> times;
    const auto perform = [&](bool pipeline) {
        if (cache.gpu_free() || cache.host_free() != groups) {
            throw std::logic_error("swap requires a full device pool and exactly one victim's host capacity");
        }
        const auto before_off = cache.offloads().pages;
        const auto before = cache.restores();
        const auto ms = elapsed_ms([&] {
            if (pipeline) cache.resume_swap(incoming, chunk);
            else cache.resume(incoming);
        });
        if (cache.offloads().pages - before_off != groups || cache.restores().pages - before.pages != groups ||
            cache.gpu_free() || cache.host_free() != groups) {
            throw std::logic_error("unexpected cache exchange accounting");
        }
        return Sample{ms, 0, 0, cache.restores().batches - before.batches};
    };
    const auto verify_and_reset = [&] {
        verify(incoming);
        cache.pause(incoming);
        cache.resume(victim);  // Untimed reverse exchange validates the victim's host copy.
        verify(victim);
        cache.pause(victim);
    };
    if (load) {
        shared_swap_benchmark(*load, repeats, perform, verify_and_reset);
        return;
    }
    const auto run = [&](bool pipeline) {
        const auto result = perform(pipeline);
        verify_and_reset();
        return result.wall_ms;
    };
    run(false);
    run(true);
    for (std::size_t r = 0; r < repeats; ++r) {
        for (std::size_t at = 0; at < names.size(); ++at) {
            const auto mode = (r + at) % names.size();
            const auto ms = run(mode == 1);
            times[mode].push_back(ms);
            std::cout << "swap," << names[mode] << ',' << r + 1 << ',' << ms << '\n';
        }
    }
    for (std::size_t i = 0; i < names.size(); ++i) {
        std::cout << "swap summary " << names[i] << " | p50/p95 ms "
                  << percentile(times[i], .50) << '/' << percentile(times[i], .95) << '\n';
    }
    std::cout << "Verified both requests after every full-pool swap.\n";
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc > 1 && std::string_view(argv[1]) == "swap-active") {
        if (argc != 8) {
            throw std::invalid_argument("swap-active requires swap tokens, chunk slots, repeats, active tokens, steps, period-us");
        }
        const auto tokens = number(argv[5]);
        const auto steps = number(argv[6]);
        const auto period_us = number(argv[7]);
        if (!tokens || tokens % group_tokens || tokens > std::numeric_limits<std::size_t>::max() / bytes_per_token ||
            steps < first_band_step || steps > 4096 || !period_us || period_us > 1000000 ||
            (steps - resume_after_steps) * std::chrono::microseconds(period_us) < resume_window) {
            throw std::invalid_argument("invalid active load or too few arrivals to cover the 80 ms window");
        }
        swap_benchmark(number(argv[2]), number(argv[3]), number(argv[4]),
                       ActiveSwapLoad{tokens, steps, std::chrono::microseconds(period_us)});
        return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "swap") {
        if (argc != 5) throw std::invalid_argument("swap requires tokens, chunk slots and repeats");
        swap_benchmark(number(argv[2]), number(argv[3]), number(argv[4]));
        return 0;
    }
    const bool paced = argc == 10 && std::string_view(argv[5]) == "--shared-paced";
    const bool fixed = paced || (argc == 9 && std::string_view(argv[5]) == "--shared-fixed");
    const bool shared = fixed || (argc == 9 && std::string_view(argv[5]) == "--shared");
    if (argc > 5 && !shared) throw std::invalid_argument("invalid arguments");
    const auto restore_tokens = argc > 1 ? number(argv[1]) : 128;
    const auto request_tokens = argc > 2 ? number(argv[2]) : 288;
    const auto weight_mib = argc > 3 ? number(argv[3]) : 128;
    const auto repeats = argc > 4 ? number(argv[4]) : 10;
    if (!restore_tokens || restore_tokens > request_tokens || restore_tokens % group_tokens ||
        request_tokens % group_tokens || !repeats ||
        weight_mib > std::numeric_limits<std::size_t>::max() / mib) {
        throw std::invalid_argument("use positive token multiples of 16 with restore <= request, and positive repeats");
    }
    Benchmark bench(restore_tokens / group_tokens, request_tokens / group_tokens, weight_mib * mib);
    std::cout << "Request tokens " << request_tokens << " | restored tokens " << restore_tokens
              << " | layers " << layers << " | restore bytes " << bench.restore_bytes()
              << " | synthetic weight MiB/layer " << weight_mib << " | one warmup per mode\n";
    if (shared) {
        const auto active_tokens = number(argv[6]);
        const auto active_steps = number(argv[7]);
        const auto rate = number(argv[8]);
        const auto chunk_mib = paced ? number(argv[9]) : 0;
        if (!active_tokens || active_tokens % group_tokens ||
            active_tokens > std::numeric_limits<std::size_t>::max() / bytes_per_token ||
            active_steps <= resume_after_steps || active_steps > 4096 || !rate ||
            (paced && (!chunk_mib || chunk_mib >= weight_mib)) ||
            (fixed ? active_steps < first_band_step || rate > 1000000 : rate > 100)) {
            throw std::invalid_argument("use active tokens in multiples of 16 and either 9–4096 steps with load 1–100, "
                                        "or 50–4096 steps with fixed period 1–1000000 us and, for pacing, 0 < chunk MiB < weight MiB");
        }
        std::cout << std::fixed << std::setprecision(6);
        shared_benchmark(bench, active_tokens, active_steps, rate, fixed, repeats, chunk_mib * mib);
        return 0;
    }
    std::cout << "mode,repeat,wall_ms,device_ms,first_consumer_ms,restore_batches\n" << std::fixed
              << std::setprecision(6);
    std::array<std::vector<Sample>, modes.size()> samples;
    for (const auto mode : modes) bench.run(mode);
    for (std::size_t repeat = 0; repeat < repeats; ++repeat) {
        for (std::size_t offset = 0; offset < modes.size(); ++offset) {
            const auto i = (repeat + offset) % modes.size();
            const auto sample = bench.run(modes[i]);
            samples[i].push_back(sample);
            std::cout << names[i] << ',' << repeat + 1 << ',' << sample.wall_ms << ',' << sample.device_ms
                      << ',' << sample.first_ms << ',' << sample.batches << '\n';
        }
    }
    for (std::size_t i = 0; i < modes.size(); ++i) {
        std::cout << names[i] << " | wall p50/p95 " << percentile(samples[i], &Sample::wall_ms, .50)
                  << '/' << percentile(samples[i], &Sample::wall_ms, .95)
                  << " ms | first consumer p50 " << percentile(samples[i], &Sample::first_ms, .50) << " ms\n";
    }
    std::cout << "Verified all 36 chained outputs in every run.\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << "\nUsage: paged-kv-cache-consumer [restore-tokens [request-tokens [weight-MiB [repeats]]]]\n"
              << "Shared mode: supply all four arguments followed by --shared active-tokens active-steps load-percent\n"
              << "Fixed-rate mode: supply all four arguments followed by --shared-fixed active-tokens active-steps period-us\n"
              << "Paced mode: supply all four arguments followed by --shared-paced active-tokens active-steps period-us chunk-MiB\n"
              << "Swap mode: paged-kv-cache-consumer swap tokens chunk-slots repeats\n"
              << "Shared swap: paged-kv-cache-consumer swap-active tokens chunk-slots repeats active-tokens steps period-us\n";
    return 1;
}
