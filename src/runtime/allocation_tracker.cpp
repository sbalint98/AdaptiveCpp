/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause

#include "hipSYCL/runtime/allocation_tracker.hpp"

#include <atomic>
#include <memory>

namespace hipsycl::rt {

namespace {

// Trivially destructible raw pointer for lock-free, zero-overhead hot-path
// lookups (never expires during static destruction). Cleared when the last
// owning shared_ptr is destroyed.
std::atomic<allocation_map_t *> g_amap{nullptr};

} // namespace

std::shared_ptr<allocation_map_t> get_allocation_map() {
  static std::shared_ptr<allocation_map_t> amap = [] {
    auto sp = std::shared_ptr<allocation_map_t>(
        new allocation_map_t{}, [](allocation_map_t *p) {
          g_amap.store(nullptr, std::memory_order_release);
          delete p;
        });
    g_amap.store(sp.get(), std::memory_order_release);
    return sp;
  }();
  return amap;
}

bool allocation_tracker::register_allocation(const void *ptr, std::size_t size,
                                             const allocation_info &info) {
  auto *amap = g_amap.load(std::memory_order_acquire);
  if (!amap)
    amap = get_allocation_map().get();

  using value_type = allocation_map_t::value_type;

  value_type v;
  v.allocation_info::operator=(info);
  v.allocation_size = size;
  return amap->insert(reinterpret_cast<uint64_t>(ptr), v);
}

bool allocation_tracker::unregister_allocation(const void *ptr) {
  auto *amap = g_amap.load(std::memory_order_acquire);
  if (!amap)
    return false;
  return amap->erase(reinterpret_cast<uint64_t>(ptr));
}

bool allocation_tracker::query_allocation(const void *ptr, allocation_info &out,
                                          uint64_t &root_address) {
  auto *amap = g_amap.load(std::memory_order_acquire);
  if (!amap)
    return false;
  return amap->get_entry(reinterpret_cast<uint64_t>(ptr), root_address);
}

} // namespace hipsycl::rt
