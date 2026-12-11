#pragma once

#include "paged_kv.hpp"

namespace kv {

void run_cuda_contention(Backend& backend, const std::vector<Transfer>& plan,
                         std::size_t resident_bytes, const std::function<void()>& poison_destination,
                         const std::function<void()>& verify_restore);

}  // namespace kv
