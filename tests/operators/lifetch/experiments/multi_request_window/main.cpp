#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <numeric>
#include <stdexcept>
#include <sstream>
#include <string>
#include "context.h"
extern "C" uint32_t aclrtlaunch_lifetch_single_aiv_window(uint32_t, void *, void *);
static void check(int v) {
    if (v)
        throw std::runtime_error("ACL " + std::to_string(v));
}
class CaseBuffers {
  public:
    ~CaseBuffers() {
        for (auto ptr : allocations)
            aclrtFree(ptr);
    }

    template <class T> void *upload(const std::vector<T> &values, bool reset = false) {
        void *ptr = nullptr;
        const size_t bytes = values.size() * sizeof(T);
        check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        allocations.push_back(ptr);
        check(aclrtMemcpy(ptr, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        if (reset) {
            const auto *data = reinterpret_cast<const uint8_t *>(values.data());
            snapshots.push_back({ptr, std::vector<uint8_t>(data, data + bytes)});
        }
        return ptr;
    }

    void restore() const {
        for (const auto &snapshot : snapshots) {
            const auto bytes = snapshot.bytes.size();
            check(
                aclrtMemcpy(snapshot.device, bytes, snapshot.bytes.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
        }
    }

  private:
    struct Snapshot {
        void *device;
        std::vector<uint8_t> bytes;
    };
    std::vector<void *> allocations;
    std::vector<Snapshot> snapshots;
};

template <class T> std::vector<T> download(void *p, size_t n) {
    std::vector<T> v(n);
    check(aclrtMemcpy(v.data(), n * sizeof(T), p, n * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST));
    return v;
}
static void runCase(aclrtStream stream, uint32_t cold, uint32_t rowsPerLane, uint32_t repeats,
                    aclrtEvent start, aclrtEvent stop, bool legacy) {
    constexpr uint32_t h = 131072, k = 2048, r = 16384, epoch = 1;
    const uint32_t batch = legacy ? 16 : 32;
    const uint32_t queries = batch * 4;
    if (cold < 4096 || cold > 32768 || cold % 4096 ||
        (rowsPerLane != 1 && rowsPerLane != 2 && rowsPerLane != 4))
        throw std::runtime_error("expected Cold 4K..32K and requests 1, 2 or 4");
    rotating::Context c{};
    c.shape.batch = batch;
    c.shape.history = h;
    c.shape.resident = r;
    c.shape.indexHeads = 32;
    c.shape.rounds = legacy ? 3 : 2;
    c.shape.aicCount = 32;
    c.shape.splitQ = legacy;
    c.shape.tokenBytes = 656;
    c.shape.serviceAics = legacy && rowsPerLane == 1 ? 10 : batch / (2 * rowsPerLane);
    check(rotating::PrepareShape(&c.shape));
    const uint32_t lanes = c.shape.serviceLanes, cap = legacy ? r + 57344 : h, prior = cap - cold;
    std::vector<uint16_t> score(queries * h, 1), bitmap(queries * h / 8, 0);
    std::vector<uint32_t> ends(queries, h), out(queries * k), progress(queries * 32, cap);
    constexpr uint32_t prefix = 4 * k * 6 + 1024;
    std::vector<uint8_t> state(batch * 512 + batch * prefix + batch * (h + 255) / 256 * 32 + batch * 4096, 0);
    for (uint32_t q = 0; q < queries; ++q) {
        for (uint32_t i = 0; i < k; ++i) {
            score[q * h + i] = 20000 + i;
            uint16_t v = 20000 + i;
            uint32_t id = i;
            memcpy(state.data() + batch * 512 + (q / 4) * prefix + (q % 4) * k * 2 + i * 2, &v, 2);
            memcpy(state.data() + batch * 512 + (q / 4) * prefix + 4 * k * 2 + (q % 4) * k * 4 + i * 4, &id,
                   4);
        }
        if (legacy) {
            for (uint32_t i = prior; i < cap; ++i) {
                if ((i + q % 4) % 128)
                    continue;
                score[q * h + i] = 30000 + (i - prior) % 1000;
                bitmap[q * h / 8 + i / 8] |= uint16_t(1u << ((i % 8) * 2));
            }
        } else {
            for (uint32_t candidate = 0; candidate < 64; ++candidate) {
                const uint32_t i = prior + candidate * (cold / 64) + q % 4;
                score[q * h + i] = 30000 + candidate;
                bitmap[q * h / 8 + i / 8] |= uint16_t(1u << ((i % 8) * 2));
            }
        }
    }
    CaseBuffers buffers;
    void *s = buffers.upload(score), *hits = buffers.upload(bitmap), *outp = buffers.upload(out, true),
         *p = buffers.upload(progress), *ep = buffers.upload(ends);
    for (uint32_t q = 0; q < queries; ++q) {
        uint64_t source = (uint64_t)s + uint64_t(q) * h * 2,
                 cursor = uint64_t(prior) | (uint64_t(prior) << 32), cutoff = 20000;
        memcpy(state.data() + q * 128, &source, 8);
        memcpy(state.data() + q * 128 + 8, &cursor, 8);
        memcpy(state.data() + q * 128 + 16, &cutoff, 8);
    }
    void *ip = buffers.upload(state, true);
    std::vector<rotating::Event> events(c.shape.rounds * lanes);
    for (auto &e : events)
        e.complete = 1;
    c.events = (uint64_t)buffers.upload(events, true);
    c.progress = (uint64_t)p;
    c.hits = (uint64_t)hits;
    c.incremental = (uint64_t)ip;
    c.queryEnds = (uint64_t)ep;
    c.windowLimit = 256;
    c.prefetchLimit = 1024;
    c.prefetchRankStart = 1024;
    c.outputStride = r + 1024;

    c.mapping = (uint64_t)buffers.upload(std::vector<uint32_t>(batch * h, UINT32_MAX), true);
    c.reservedHot = (uint64_t)buffers.upload(std::vector<uint32_t>(batch * r, UINT32_MAX), true);
    c.hotValid = (uint64_t)buffers.upload(std::vector<uint32_t>(batch * r, 1));
    c.changes = (uint64_t)buffers.upload(std::vector<uint32_t>(batch * 10240, UINT32_MAX), true);
    c.changeSlots = (uint64_t)buffers.upload(std::vector<uint32_t>(batch * 10240, UINT32_MAX), true);
    std::vector<uint32_t> lru(2048);
    std::iota(lru.begin(), lru.end(), 5000);
    std::vector<uint32_t> allLru;
    for (uint32_t b = 0; b < batch; ++b)
        allLru.insert(allLru.end(), lru.begin(), lru.end());
    c.lruSlots = (uint64_t)buffers.upload(allLru);
    auto sq = buffers.upload(std::vector<uint32_t>(8192 * 16), true);
    auto doorbell = buffers.upload(std::vector<uint64_t>(16), true);
    std::vector<uint64_t> entity(24);
    entity[7] = (uint64_t)sq;
    entity[8] = (uint64_t)doorbell;
    ((uint32_t *)entity.data())[19] = 8192;
    KvafExecuteBatchGetKernelArgs args{};
    args.channel_entity = (uint64_t)buffers.upload(entity);
    args.queue_state = (uint64_t)buffers.upload(std::vector<uint64_t>(8), true);
    args.output = 0x120000000ULL;
    std::vector<KvafExecuteBatchGetKernelArgs> queues(2 * batch, args);
    std::vector<void *> bells(batch, doorbell), sqs(batch, sq);
    for (uint32_t b = lanes; b < batch; b += lanes) {
        sqs[b] = buffers.upload(std::vector<uint32_t>(8192 * 16), true);
        entity[7] = (uint64_t)sqs[b];
        bells[b] = buffers.upload(std::vector<uint64_t>(16), true);
        entity[8] = (uint64_t)bells[b];
        queues[b * 2].channel_entity = (uint64_t)buffers.upload(entity);
        queues[b * 2].queue_state = (uint64_t)buffers.upload(std::vector<uint64_t>(8), true);
    }
    c.args = (uint64_t)buffers.upload(queues);
    std::vector<uint64_t> addresses(h);
    for (uint32_t i = 0; i < h; ++i)
        addresses[i] = 0x100000000ULL + uint64_t(i) * 656;
    std::vector<rotating::Row> rows(batch);
    auto address = (uint64_t)buffers.upload(addresses);
    for (auto &row : rows) {
        row.addresses = address;
        row.requests = 1;
    }
    c.rows = (uint64_t)buffers.upload(rows, true);
    c.locations = (uint64_t)buffers.upload(out, true);
    void *ctx = buffers.upload(std::vector<rotating::Context>{c});
    for (uint32_t sample = 0; sample < repeats; ++sample) {
        if (sample)
            buffers.restore();
        check(aclrtRecordEvent(start, stream));
        check(aclrtlaunch_lifetch_single_aiv_window(1, stream, ctx));
        check(aclrtRecordEvent(stop, stream));
        check(aclrtSynchronizeStream(stream));
        float milliseconds = 0;
        check(aclrtEventElapsedTime(&milliseconds, start, stop));
        auto got = download<uint8_t>(ip, state.size());
        size_t bad = 0, wrong = 0;
        for (uint32_t b = 0; b < batch; b += lanes)
            for (uint32_t j = 0; j < 4; ++j) {
                uint32_t q = b * 4 + j;
                std::vector<uint16_t> vals(score.begin() + q * h, score.begin() + (q + 1) * h);
                std::nth_element(vals.begin(), vals.end() - k, vals.end());
                auto cutoff = vals[h - k];
                std::vector<uint8_t> seen(h);
                for (uint32_t i = 0; i < k; ++i) {
                    uint32_t id;
                    memcpy(&id,
                           got.data() + batch * 512 + (q / 4) * prefix + 4 * k * 2 + (q % 4) * k * 4 + i * 4,
                           4);
                    if (id >= cap) {
                        ++bad;
                        continue;
                    }
                    if (seen[id]++ || score[q * h + id] < cutoff)
                        ++wrong;
                }
            }
        auto result = download<rotating::Row>((void *)c.rows, batch);
        printf("RESULT epoch=%u lanes=%u rows=%u invalid=%zu wrong=%zu", epoch, lanes, rowsPerLane, bad,
               wrong);
        auto allMapping = download<uint32_t>((void *)c.mapping, batch * h);
        for (uint32_t b = 0; b < batch; b += lanes) {
            auto db = download<uint64_t>(bells[b], 1)[0];
            auto posted = result[b].requests - 1;
            printf(" row%u=%u/%llu", b, posted, (unsigned long long)db);
            if (posted != db || posted != 256) {
                ++bad;
                continue;
            }
            auto entries = download<uint32_t>(sqs[b], posted * 16);
            std::vector<bool> seen(h, false);
            for (uint32_t i = 0; i < posted; ++i) {
                uint64_t remote = uint64_t(entries[i * 16 + 10]) | (uint64_t(entries[i * 16 + 11]) << 32);
                uint64_t local = uint64_t(entries[i * 16 + 14]) | (uint64_t(entries[i * 16 + 15]) << 32);
                if (remote < addresses[0] || (remote - addresses[0]) % 656) {
                    ++bad;
                    continue;
                }
                uint64_t token = (remote - addresses[0]) / 656;
                if (token >= cap || seen[token]) {
                    ++bad;
                    continue;
                }
                seen[token] = true;
                uint32_t slot = allMapping[b * h + token];
                if (slot < r || slot - r >= lru.size()) {
                    ++bad;
                    continue;
                }
                bad += local != args.output + (uint64_t(b) * c.outputStride + lru[slot - r]) * 656;
            }
        }
        printf(" wqe_and_topk_errors=%zu\n", bad + wrong);
        if (!bad && !wrong)
            printf("CSV,%u,%u,%.3f\n", cold, rowsPerLane, milliseconds * 1000.0);
        fflush(stdout);
        if (bad || wrong)
            throw std::runtime_error("TopK or WQE verification failed");
    }
}

static std::vector<uint32_t> parseList(const char *value) {
    std::istringstream input(value);
    std::vector<uint32_t> result;
    uint32_t item;
    while (input >> item)
        result.push_back(item);
    if (result.empty() || !input.eof())
        throw std::runtime_error("invalid benchmark case list");
    return result;
}

int main(int argc, char **argv) {
    try {
        if (argc != 6)
            throw std::runtime_error("expected DEVICE REPEATS COLD_KIB_LIST REQUESTS_LIST FIXTURE");
        const auto device = std::stoi(argv[1]);
        const auto repeats = std::stoi(argv[2]);
        if (repeats < 1)
            throw std::runtime_error("repeats must be positive");
        const auto coldSizes = parseList(argv[3]);
        const auto requestCounts = parseList(argv[4]);
        const std::string fixture = argv[5];
        if (fixture != "current" && fixture != "legacy16")
            throw std::runtime_error("fixture must be current or legacy16");
        const bool legacy = fixture == "legacy16";
        if (legacy && coldSizes != std::vector<uint32_t>{16})
            throw std::runtime_error("legacy16 reproduces only the 16K fixture");
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream{};
        check(aclrtCreateStream(&stream));
        aclrtEvent start{}, stop{};
        check(aclrtCreateEvent(&start));
        check(aclrtCreateEvent(&stop));
        for (const auto cold : coldSizes) {
            for (const auto requests : requestCounts) {
                runCase(stream, cold * 1024, requests, repeats, start, stop, legacy);
                fprintf(stderr, "PASS Cold %uK, %u requests\n", cold, requests);
            }
        }
        check(aclrtDestroyEvent(start));
        check(aclrtDestroyEvent(stop));
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
