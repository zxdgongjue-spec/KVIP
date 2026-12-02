#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <numeric>
#include <stdexcept>
#include "context.h"
extern "C" uint32_t aclrtlaunch_lifetch_single_aiv_window(uint32_t, void *, void *, void *);
static void check(int v) {
    if (v)
        throw std::runtime_error("ACL " + std::to_string(v));
}
template <class T> void *upload(const std::vector<T> &v) {
    void *p = nullptr;
    check(aclrtMalloc(&p, v.size() * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMemcpy(p, v.size() * sizeof(T), v.data(), v.size() * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));
    return p;
}
template <class T> std::vector<T> download(void *p, size_t n) {
    std::vector<T> v(n);
    check(aclrtMemcpy(v.data(), n * sizeof(T), p, n * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST));
    return v;
}
int main(int argc, char **argv) {
    try {
        if (argc != 4)
            throw std::runtime_error("expected DEVICE COLD_TOKENS REQUESTS");
        constexpr uint32_t h = 131072, k = 2048, r = 16384, batch = 32, queries = batch * 4, epoch = 1;
        const uint32_t device = std::stoul(argv[1]), cold = std::stoul(argv[2]),
                       rowsPerLane = std::stoul(argv[3]);
        if (cold < 4096 || cold > 32768 || cold % 4096 ||
            (rowsPerLane != 1 && rowsPerLane != 2 && rowsPerLane != 4))
            throw std::runtime_error("expected Cold 4K..32K and requests 1, 2 or 4");
        rotating::Context c{};
        c.shape.batch = batch;
        c.shape.history = h;
        c.shape.resident = r;
        c.shape.indexHeads = 32;
        c.shape.rounds = 2;
        c.shape.aicCount = 32;
        c.shape.splitQ = 0;
        c.shape.tokenBytes = 656;
        c.shape.serviceAics = batch / (2 * rowsPerLane);
        check(rotating::PrepareShape(&c.shape));
        const uint32_t lanes = c.shape.serviceLanes, cap = h, prior = cap - cold;
        std::vector<uint16_t> score(queries * h, 1), bitmap(queries * h / 8, 0);
        std::vector<uint32_t> ends(queries, h), out(queries * k), progress(queries * 32, cap);
        constexpr uint32_t prefix = 4 * k * 6 + 1024;
        std::vector<uint8_t> state(batch * 512 + batch * prefix + batch * (h + 255) / 256 * 32 + batch * 4096,
                                   0);
        for (uint32_t q = 0; q < queries; ++q) {
            for (uint32_t i = 0; i < k; ++i) {
                score[q * h + i] = 20000 + i;
                uint16_t v = 20000 + i;
                uint32_t id = i;
                memcpy(state.data() + batch * 512 + (q / 4) * prefix + (q % 4) * k * 2 + i * 2, &v, 2);
                memcpy(state.data() + batch * 512 + (q / 4) * prefix + 4 * k * 2 + (q % 4) * k * 4 + i * 4,
                       &id, 4);
            }
            for (uint32_t candidate = 0; candidate < 64; ++candidate) {
                const uint32_t i = prior + candidate * (cold / 64) + q % 4;
                score[q * h + i] = 30000 + candidate;
                bitmap[q * h / 8 + i / 8] |= uint16_t(1u << ((i % 8) * 2));
            }
        }
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        void *s = upload(score), *hits = upload(bitmap), *outp = upload(out), *p = upload(progress),
             *ep = upload(ends);
        for (uint32_t q = 0; q < queries; ++q) {
            uint64_t source = (uint64_t)s + uint64_t(q) * h * 2,
                     cursor = uint64_t(prior) | (uint64_t(prior) << 32), cutoff = 20000;
            memcpy(state.data() + q * 128, &source, 8);
            memcpy(state.data() + q * 128 + 8, &cursor, 8);
            memcpy(state.data() + q * 128 + 16, &cutoff, 8);
        }
        void *ip = upload(state);
        std::vector<rotating::Event> events(c.shape.rounds * lanes);
        for (auto &e : events)
            e.complete = 1;
        c.events = (uint64_t)upload(events);
        c.progress = (uint64_t)p;
        c.hits = (uint64_t)hits;
        c.incremental = (uint64_t)ip;
        c.queryEnds = (uint64_t)ep;
        c.windowLimit = 256;
        c.prefetchLimit = 1024;
        c.prefetchRankStart = 1024;
        c.outputStride = r + 1024;

        c.mapping = (uint64_t)upload(std::vector<uint32_t>(batch * h, UINT32_MAX));
        c.reservedHot = (uint64_t)upload(std::vector<uint32_t>(batch * r, UINT32_MAX));
        c.hotValid = (uint64_t)upload(std::vector<uint32_t>(batch * r, 1));
        c.changes = (uint64_t)upload(std::vector<uint32_t>(batch * 10240, UINT32_MAX));
        c.changeSlots = (uint64_t)upload(std::vector<uint32_t>(batch * 10240, UINT32_MAX));
        std::vector<uint32_t> lru(2048);
        std::iota(lru.begin(), lru.end(), 5000);
        std::vector<uint32_t> allLru;
        for (uint32_t b = 0; b < batch; ++b)
            allLru.insert(allLru.end(), lru.begin(), lru.end());
        c.lruSlots = (uint64_t)upload(allLru);
        auto sq = upload(std::vector<uint32_t>(8192 * 16));
        auto doorbell = upload(std::vector<uint64_t>(16));
        std::vector<uint64_t> entity(24);
        entity[7] = (uint64_t)sq;
        entity[8] = (uint64_t)doorbell;
        ((uint32_t *)entity.data())[19] = 8192;
        KvafExecuteBatchGetKernelArgs args{};
        args.channel_entity = (uint64_t)upload(entity);
        args.queue_state = (uint64_t)upload(std::vector<uint64_t>(8));
        args.output = 0x120000000ULL;
        std::vector<KvafExecuteBatchGetKernelArgs> queues(2 * batch, args);
        std::vector<void *> bells(batch, doorbell), sqs(batch, sq);
        for (uint32_t b = lanes; b < batch; b += lanes) {
            sqs[b] = upload(std::vector<uint32_t>(8192 * 16));
            entity[7] = (uint64_t)sqs[b];
            bells[b] = upload(std::vector<uint64_t>(16));
            entity[8] = (uint64_t)bells[b];
            queues[b * 2].channel_entity = (uint64_t)upload(entity);
            queues[b * 2].queue_state = (uint64_t)upload(std::vector<uint64_t>(8));
        }
        c.args = (uint64_t)upload(queues);
        std::vector<uint64_t> addresses(h);
        for (uint32_t i = 0; i < h; ++i)
            addresses[i] = 0x100000000ULL + uint64_t(i) * 656;
        std::vector<rotating::Row> rows(batch);
        auto address = (uint64_t)upload(addresses);
        for (auto &row : rows) {
            row.addresses = address;
            row.requests = 1;
        }
        c.rows = (uint64_t)upload(rows);
        c.locations = (uint64_t)upload(out);
        void *ctx = upload(std::vector<rotating::Context>{c});
        auto stamp = upload(std::vector<uint64_t>(2));
        check(aclrtlaunch_lifetch_single_aiv_window(1, stream, ctx, stamp));
        check(aclrtSynchronizeStream(stream));
        const auto ticks = download<uint64_t>(stamp, 2);
        if (!ticks[0] || ticks[1] <= ticks[0])
            throw std::runtime_error("invalid device timestamps");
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
            bad += posted != db || posted != 256;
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
            printf("CSV,%u,%u,%llu\n", cold, rowsPerLane, (unsigned long long)(ticks[1] - ticks[0]));
        fflush(stdout);
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return bad || wrong;
    } catch (const std::exception &e) {
        fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
