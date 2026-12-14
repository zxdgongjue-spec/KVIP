// SPDX-License-Identifier: Apache-2.0
// Exercise the patched KVAF scheduler with an ordered, single-consumer event model.
#include "ccu_graph_worker_schedule.h"

#include <algorithm>
#include <cassert>
#include <utility>

namespace {
constexpr unsigned lanes = 7;
struct Stream { unsigned time{}, waits{}; };
struct Event { Stream* source{}; Stream* target{}; unsigned time{}; bool recorded{}, consumed{}; };
unsigned calls{}, fail_at{};

struct Graph {
  Stream root{10}, resolver{5}, worker[lanes]{};
  Event ready[lanes]{}, done[lanes]{};
  std::vector<void*> starts, ends, secondary;

  explicit Graph(bool fan_in) {
    for (unsigned i = 0; i < lanes; ++i) {
      ready[i] = {&resolver, &worker[i]};
      done[i] = {&worker[i], fan_in && i ? &worker[0] : &root};
      starts.push_back(&ready[i]);
      ends.push_back(&done[i]);
      if (i) secondary.push_back(&worker[i]);
    }
  }
};

void Check(bool fan_in, bool profile, unsigned slow, unsigned failure) {
  calls = 0;
  fail_at = failure;
  Graph g(fan_in);
  unsigned stamps[lanes]{};
  auto launch = [&](unsigned i, aclrtStream raw) {
    if (++calls == fail_at) return kvaf::Status::DeviceError("mission");
    auto& lane = g.worker[i];
    assert(raw == &lane && lane.time == g.resolver.time && lane.waits == 1);
    lane.time += i == slow ? 70 : 20;
    if (profile) {
      if (++calls == fail_at) return kvaf::Status::DeviceError("stamp");
      stamps[i] = ++lane.time;
    }
    return kvaf::Status::OK();
  };
  auto status = kvaf::ccu::RecordGraphWorkerReady(g.starts, &g.resolver);
  if (status.ok()) {
    status = kvaf::ccu::SubmitGraphWorkers(lanes, true, &g.root, g.worker, g.secondary,
                                            g.starts, g.ends, launch, fan_in);
  }
  if (failure) {
    assert(!status.ok() && calls == failure);
    return;
  }
  assert(status.ok() && calls == lanes * (5U + profile));
  assert(g.root.time == 75U + profile && g.root.waits == (fan_in ? 1U : lanes));
  for (unsigned i = 0; i < lanes; ++i) {
    assert(g.ready[i].consumed && g.done[i].consumed);
    const unsigned own = (i == slow ? 75U : 25U) + profile;
    if (profile) assert(stamps[i] == own);
    assert(g.done[i].time == (fan_in && !i ? g.root.time : own));
  }
}

void BadResources() {
  calls = fail_at = 0;
  Graph g(true);
  auto reject = [&](void* root, void* zero, bool disjoint = true, unsigned n = lanes) {
    auto launch = [](unsigned, aclrtStream) { ++calls; return kvaf::Status::OK(); };
    auto status = kvaf::ccu::SubmitGraphWorkers(n, disjoint, root, zero, g.secondary,
                                                g.starts, g.ends, launch, true);
    assert(!status.ok() && calls == 0);
  };
  reject(nullptr, g.worker);
  reject(&g.root, nullptr);
  reject(&g.root, &g.root);
  for (auto slot : {&g.secondary.back(), &g.starts.back(), &g.ends.back()}) {
    void* original = *slot;
    *slot = nullptr;
    reject(&g.root, g.worker);
    *slot = original;
  }
  for (void* alias : {&g.root, g.worker, &g.worker[2]}) {
    g.secondary.back() = alias;
    reject(&g.root, g.worker);
  }
  g.secondary.back() = &g.worker[6];
  for (void* alias : {g.starts[6], g.starts[0], g.ends[0]}) {
    g.ends.back() = alias;
    reject(&g.root, g.worker);
  }
  g.ends.pop_back();
  reject(&g.root, g.worker);
  g.starts.pop_back();
  reject(&g.root, g.worker, false);
  reject(&g.root, g.worker, true, 6U);
}
}  // namespace

extern "C" aclError aclrtRecordEvent(aclrtEvent raw, aclrtStream stream) {
  if (++calls == fail_at) return 77;
  auto& e = *static_cast<Event*>(raw);
  assert(e.source == stream && !e.recorded);
  e.recorded = true;
  e.time = e.source->time;
  return ACL_SUCCESS;
}

extern "C" aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent raw) {
  if (++calls == fail_at) return 77;
  auto& e = *static_cast<Event*>(raw);
  assert(e.target == stream && e.recorded && !e.consumed);
  e.consumed = true;
  ++e.target->waits;
  e.target->time = std::max(e.target->time, e.time);
  return ACL_SUCCESS;
}

int main() {
  BadResources();
  for (bool fan_in : {false, true}) {
    for (bool profile : {false, true}) {
      for (unsigned slow = 0; slow < lanes; ++slow) Check(fan_in, profile, slow, 0);
      for (unsigned i = 1; i <= lanes * (5U + profile); ++i) Check(fan_in, profile, 6, i);
    }
  }
}
