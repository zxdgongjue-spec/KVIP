// SPDX-License-Identifier: Apache-2.0
#pragma once

// Each AIV is the sole consumer of two separate private CQs, one per request.
struct FineProgress {
    joint_tail::Saved saved[2]{};
    joint_tail::Port port[2]{};
    __gm__ uint64_t* clock[2]{};
    uint32_t refillMask{};

    __aicore__ inline void Prepare(__gm__ terminal_runtime::Binding* r, uint32_t row,
                                  uint32_t q, const RowState& state, uint32_t i) {
        auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
        auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a->context);
        port[i] = joint_tail::Bind(r, ctx, row, q);
        auto& s = saved[i];
        joint_tail::Begin(s, row, q);
        s.owner = ctx->rowOwners ? reinterpret_cast<__gm__ uint32_t*>(ctx->rowOwners)[row] : row;
        s.generation = state.generation;
        s.total = state.total;
        s.scan = state.scan;
        s.topError = state.topError;
        s.packError = state.packError;
        if (r->reserved[8]) {
            clock[i] = reinterpret_cast<__gm__ uint64_t*>(r->times) + terminal_runtime::QueryTraceOffset(row, q);
        }
    }

    __aicore__ inline void Confirm(const RowState& state, uint32_t i) {
        auto& s = saved[i];
        auto& p = port[i];
        const uint32_t batches = state.own ? state.batches.count : 0;
        const uint64_t pushed = state.own ? state.batches.ends[0] : 0;
        const bool consistent = state.safe && p.Depth() >= 2 && !p.queue->poisoned &&
                                p.Producer() == state.head + pushed;
        if (!consistent || !joint_tail::Arm(s, state.head, p.Cursor(), batches, state.batches.ends,
                                            state.own, state.own != 0, 1, p.Key())) {
            s.phase = joint_tail::Phase::Prepared;
            s.stop = true;
            s.error = p.queue->last_error ? p.queue->last_error : p.Invalid();
            s.issued = p.post->pending;
            s.own = state.own;
        } else if (batches > 1) {
            refillMask |= (1U << i);
        }
    }

    __aicore__ inline void Step(uint32_t i) {
        auto& s = saved[i];
        const auto seen = s.seen;
        joint_tail::PollOne(s, port[i]);
        if (clock[i] && s.seen != seen && s.success == s.count) {
            clock[i][23] = GetSystemCycle();
        }
        joint_tail::PostOne(s, port[i]);
        if (s.issued == s.count || s.error || s.stop) {
            refillMask &= ~(1U << i);
        }
    }

    // Called after issuing vector work and before the scalar waits for its result.
    // One probe per eligible CQ. A short list has no further doorbell to release.
    __aicore__ inline void Advance() {
        if (refillMask & 1U) Step(0);
        if (refillMask & 2U) Step(1);
    }

    __aicore__ inline void Finish(__gm__ terminal_runtime::Binding* r, const RowState* states) {
        auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
        auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a->context);
        while (!joint_tail::Settled(saved[0]) || !joint_tail::Settled(saved[1])) {
            if (!joint_tail::Settled(saved[0])) Step(0);
            if (!joint_tail::Settled(saved[1])) Step(1);
        }
        for (uint32_t i = 0; i < 2; ++i) {
            saved[i].first = states[i].first;
            saved[i].n = states[i].n;
            saved[i].indexError = states[i].indexError;
            joint_tail::Retire(r, a, ctx, saved[i], port[i]);
        }
    }
};
